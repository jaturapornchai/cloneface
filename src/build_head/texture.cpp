#include "build_head/texture.h"

#include <Eigen/Cholesky>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <set>
#include <stdexcept>
#include <utility>

#include "build_head/render.h"

namespace cloneface {
namespace {

constexpr int kSmallSize = 512;  // ขนาดที่ใช้เทียบสีข้ามรูป
constexpr int kLastBand = 8;     // ชั้นหยาบสุดที่เกลี่ยแยกย่าน สีที่ต่างกันกว้างกว่านี้คงไว้ตามจริง
constexpr int kSmoothLevel = 3;  // ชั้นที่ใช้อ่านสีรายจุด ไม่ให้รูขุมขนหรือเส้นผมเส้นเดียวกำหนดสี
constexpr GLbitfield kWritten =
    GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_FRAMEBUFFER_BARRIER_BIT;

constexpr float kPatchMeters = 0.04f;  // แผ่นลายผมที่ใช้เติมด้านหลัง
constexpr int kPatchPixels = 512;

const cv::Vec3f kMouth(45, 40, 105);  // BGR ในปาก

constexpr char kDepthVertex[] = R"(#version 450
layout(location = 0) in vec3 position;
layout(location = 1) in float is_skin;
uniform mat4 clip;
out vec2 surface;
void main() { surface = vec2(-position.z, is_skin); gl_Position = clip * vec4(position, 1); })";

constexpr char kDepthFragment[] = R"(#version 450
in vec2 surface;  // ระยะ, 1 = ผิว 0 = ลูกตา ฟัน ลิ้น
out vec2 result;
void main() { result = surface; })";

constexpr char kUnwrapVertex[] = R"(#version 450
layout(location = 0) in vec2 uv;
layout(location = 1) in vec3 a;
layout(location = 2) in vec3 b;
layout(location = 3) in float usable;
out vec2 texture_uv;
out vec3 first;
out vec3 second;
out float allowed;
void main() {
  texture_uv = uv; first = a; second = b; allowed = usable;
  gl_Position = vec4(uv * 2 - 1, 0, 1);
})";

// น้ำหนัก: ผิวที่หันเข้ากล้อง ไม่ถูกบัง และห่างจากขอบที่ผิวใกล้กับไกลซ้อนกัน ซึ่งความคลาดของการ fit ทำให้สีข้ามกัน
constexpr char kPhotoFragment[] = R"(#version 450
in vec3 first;   // ตำแหน่งในพิกัดกล้อง
in vec3 second;  // ทิศที่ผิวหันออก
in float allowed;
layout(binding = 0) uniform sampler2D photo;
layout(binding = 1) uniform sampler2D nearest;
uniform vec3 camera;  // โฟกัส, จุดกลาง x, y
uniform vec3 gain;
layout(location = 0) out vec4 color;
layout(location = 1) out float weight;
const float kEdgeMeters = 0.004;
const float kEyeMeters = 0.001;  // ขอบเปลือกตาที่ชิดลูกตากว่านี้มีสีลูกตาปน
void main() {
  float z = -first.z;
  vec2 size = vec2(textureSize(photo, 0));
  vec2 pixel = vec2(camera.y + camera.x * first.x / z, camera.z - camera.x * first.y / z);
  vec2 at = pixel / size;
  vec3 seen = texture(photo, at).rgb;
  float facing = dot(normalize(second), normalize(-first));
  float slope = sqrt(max(0, 1 - facing * facing)) / max(facing, 0.2);
  float w = smoothstep(0.1, 0.6, facing) * facing;
  if (z - texture(nearest, at).r > 0.003) w = 0;
  float jump = 0.010 + kEdgeMeters * slope;
  float radius = camera.x * kEdgeMeters / z;
  for (int ring = 1; ring <= 2; ++ring) {
    for (int i = 0; i < 16; ++i) {
      float angle = 6.2831853 * i / 16;
      vec2 way = vec2(cos(angle), sin(angle)) / size;
      float other = texture(nearest, at + way * radius * ring * 0.5).r;
      if (abs(other - z) > jump) w *= ring == 1 ? 0.5 : 0.8;
      if (texture(nearest, at + way * max(1.5, radius * kEyeMeters / kEdgeMeters) * ring * 0.5).g < 0.5) w = 0;
    }
  }
  vec2 border = min(at, 1 - at);
  w *= smoothstep(0.0, 0.03, min(border.x, border.y));
  if (allowed < 0.999 || w < 0.01) w = 0;
  color = w > 0 ? vec4(seen * gain, 1) : vec4(0);
  weight = w * w * w * w;  // ให้รูปที่เห็นชัดสุดเป็นหลัก ไม่เฉลี่ยจนเบลอ
})";

// ผิวกางลงผัง uv หรือกางรอบศีรษะ (unwrap = 1) เพื่อเก็บลายผม
constexpr char kFinishVertex[] = R"(#version 450
layout(location = 0) in vec2 uv;
layout(location = 1) in vec3 color;
layout(location = 2) in vec3 tint;
layout(location = 3) in vec2 around;
layout(location = 4) in vec2 allow;
uniform vec4 window;  // จุดกลางและครึ่งความกว้างของแผ่นลายผม ใช้เมื่อ w = 1
out vec2 texture_uv;
out vec3 guess;
out vec3 light;
out vec2 scalp_at;
out vec2 allowed;
void main() {
  texture_uv = uv; guess = color; light = tint; scalp_at = around; allowed = allow;
  gl_Position = window.w > 0 ? vec4((around - window.xy) / window.z, 0, 1) : vec4(uv * 2 - 1, 0, 1);
})";

constexpr char kPatchFragment[] = R"(#version 450
in vec2 texture_uv;
in vec2 allowed;
layout(binding = 0) uniform sampler2D baked;
layout(binding = 1) uniform sampler2D weights;
layout(location = 0) out vec4 color;
layout(location = 1) out float confidence;
void main() {
  if (allowed.x < 0.999 || allowed.y < 0.5) discard;  // ในปากและเบ้าตาอยู่ทิศเดียวกับหนังศีรษะ
  color = vec4(texture(baked, texture_uv).rgb, 1);
  confidence = pow(textureLod(weights, texture_uv, 2).r, 0.25) * allowed.x;
})";

constexpr char kFinishFragment[] = R"(#version 450
in vec2 texture_uv;
in vec3 guess;    // สีประมาณของส่วนที่ไม่มีรูปเห็น
in vec3 light;    // ตัวคูณลดสีของไฟ
in vec2 scalp_at;
in vec2 allowed;  // ใช้รูปได้, เป็นหนังศีรษะที่ควรมีลายผม
layout(binding = 0) uniform sampler2D baked;
layout(binding = 1) uniform sampler2D weights;
layout(binding = 2) uniform sampler2D strands;  // ลายผมหารด้วยสีเฉลี่ยรอบข้าง แล้วหารสอง
uniform vec3 patch_place;  // จุดกลางที่ตัดแผ่นมา, ความกว้าง (เมตร)
layout(location = 0) out vec4 color;
const float kCell = 0.016;
const float kContrast = 0.5;

vec2 random(vec2 cell) {
  return fract(sin(vec2(dot(cell, vec2(127.1, 311.7)), dot(cell, vec2(269.5, 183.3)))) * 43758.5453) * 2 - 1;
}

// ปูแผ่นลายผมแบบสุ่มตำแหน่งซ้อนกัน ไม่ให้เห็นลายซ้ำ และหมุนให้เส้นผมแผ่ออกจากกระหม่อมเหมือนตรงที่ตัดมา
vec3 hair() {
  vec2 grid = scalp_at / kCell;
  vec3 sum = vec3(0);
  float power = 0;
  for (int i = 0; i < 4; ++i) {
    vec2 cell = floor(grid) + vec2(i & 1, i >> 1);
    vec2 near = 1 - smoothstep(0.0, 1.0, abs(grid - cell));
    float w = near.x * near.y;
    vec2 middle = cell * kCell + vec2(1e-5);
    float turn = atan(patch_place.y, patch_place.x) - atan(middle.y, middle.x);
    vec2 offset = mat2(cos(turn), sin(turn), -sin(turn), cos(turn)) * (scalp_at - middle) + random(cell) * 0.004;
    sum += w * (textureLod(strands, offset / patch_place.z + 0.5, 0).rgb * 2 - 1);
    power += w * w;
  }
  return max(vec3(0), 1 + kContrast * sum / sqrt(power));
}

void main() {
  float confidence = pow(textureLod(weights, texture_uv, 4).r, 0.25) * allowed.x;
  vec3 hidden = guess * mix(vec3(1), hair(), allowed.y);
  vec3 seen = textureLod(baked, texture_uv, 0).rgb * light;
  color = vec4(mix(hidden, seen, smoothstep(0.05, 0.5, confidence)), 1);
})";

#define COMPUTE_HEADER                                          \
  "#version 450\n"                                              \
  "layout(local_size_x = 8, local_size_y = 8) in;\n"            \
  "layout(binding = 0) uniform sampler2D source;\n"             \
  "layout(binding = 1) uniform sampler2D weights;\n"            \
  "layout(rgba16f, binding = 0) uniform image2D target;\n"      \
  "layout(location = 0) uniform int level;\n"                   \
  "layout(location = 1) uniform int last;\n"

// ย่อครึ่งหนึ่งด้วยน้ำหนัก 1-3-3-1
constexpr char kDown[] = COMPUTE_HEADER R"(
void main() {
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  vec2 at = (vec2(p) + 0.5) / vec2(imageSize(target));
  vec2 offset = 0.375 / vec2(imageSize(target));
  imageStore(target, p, 0.25 * (textureLod(source, at + offset, level - 1) +
                                textureLod(source, at - offset, level - 1) +
                                textureLod(source, at + vec2(offset.x, -offset.y), level - 1) +
                                textureLod(source, at + vec2(-offset.x, offset.y), level - 1)));
})";

// เติมช่องว่างของชั้นนี้จากชั้นที่หยาบกว่า (สีคูณ alpha ไว้แล้ว)
constexpr char kFill[] = COMPUTE_HEADER R"(
void main() {
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  vec2 at = (vec2(p) + 0.5) / vec2(imageSize(target));
  vec4 c = imageLoad(target, p);
  if (level == last) c = c.a > 0 ? c / c.a : vec4(0, 0, 0, 1);
  else c += (1 - c.a) * textureLod(source, at, level + 1);
  imageStore(target, p, vec4(c.rgb, 1));
})";

// ใส่ส่วนแบ่งของรูปนี้ลงใน alpha
constexpr char kShare[] = COMPUTE_HEADER R"(
layout(binding = 2) uniform sampler2D total;
void main() {
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  float sum = texelFetch(total, p, 0).r;
  imageStore(target, p, vec4(imageLoad(target, p).rgb, sum > 0 ? texelFetch(weights, p, 0).r / sum : 0));
})";

// สะสมรายละเอียดของย่านนี้ตามส่วนแบ่งที่เบลอเท่ากับย่านนั้น
constexpr char kAccumulate[] = COMPUTE_HEADER R"(
void main() {
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  vec2 at = (vec2(p) + 0.5) / vec2(imageSize(target));
  vec4 c = texelFetch(source, p, level);
  vec3 detail = level == last ? c.rgb : c.rgb - textureLod(source, at, level + 1).rgb;
  imageStore(target, p, imageLoad(target, p) + vec4(detail * c.a, c.a));
})";

constexpr char kCollapse[] = COMPUTE_HEADER R"(
void main() {
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  vec2 at = (vec2(p) + 0.5) / vec2(imageSize(target));
  vec4 c = imageLoad(target, p);
  vec4 detail = c.a > 0.001 ? vec4(c.rgb / c.a, 1) : vec4(0);
  if (level < last) detail = vec4(detail.rgb + textureLod(source, at, level + 1).rgb, 1);
  imageStore(target, p, detail);  // ชั้นหยาบสุดเก็บ alpha 0 ตรงที่ไม่มีรูปเห็น ให้ขั้นต่อไปเติม
})";

class Baker {
 public:
  Baker(const Gpu& gpu, const GnmModel& model, const Eigen::VectorXf& identity, const std::vector<PhotoView>& views)
      : gpu_(gpu), model_(model), views_(views), rest_(rest_pose(model, identity)), skin_(select_part(model, "skin")),
        is_skin_(static_cast<std::size_t>(model.vertex_count()), 0.0f),
        mouth_(static_cast<std::size_t>(model.vertex_count()), false) {
    for (const int v : skin_.vertices) is_skin_[static_cast<std::size_t>(v)] = 1;
    usable_ = is_skin_;
    // ในปากกับหลังลูกตาไม่เคยอยู่ในรูปจริง ส่วนที่ฉายไปโดนคือริมฝีปากหรือลูกตา
    for (const char* group : {"mouth_sock", "eye_sockets"}) {
      for (const int v : model.group(group)) usable_[static_cast<std::size_t>(v)] = 0;
    }
    for (const int v : model.group("mouth_sock")) mouth_[static_cast<std::size_t>(v)] = true;
    glDisable(GL_CULL_FACE);
    glDisable(GL_BLEND);
  }

  SkinTexture run(int size) {
    const std::vector<cv::Vec3f> gains = match_colors();
    const cv::Size full(size, size);
    const int levels = 1 + cvRound(std::log2(size));
    const GpuTexture total(GL_R32F, full, levels);
    const GpuTexture color(GL_RGBA16F, full, levels);
    const GpuTexture blended(GL_RGBA16F, full, levels);
    const float zero[4] = {};
    for (int level = 0; level < levels; ++level) glClearTexImage(blended.id(), level, GL_RGBA, GL_FLOAT, zero);
    {
      const GpuTexture weight(GL_R32F, full, 1);
      const GpuTarget target({&color, &weight});
      const GpuTarget sum({&color, &total});
      sum.bind();
      glClearColor(0, 0, 0, 0);
      glClear(GL_COLOR_BUFFER_BIT);
      glEnablei(GL_BLEND, 1);
      glBlendFunci(1, GL_ONE, GL_ONE);
      for (const PhotoView& view : views_) project(view, {1, 1, 1}, sum);
      glDisablei(GL_BLEND, 1);
      for (std::size_t i = 0; i < views_.size(); ++i) {
        target.bind();
        glClearColor(0, 0, 0, 0);
        glClear(GL_COLOR_BUFFER_BIT);
        project(views_[i], gains[i], target);
        fill_holes(color, 0);
        weight.bind(1);
        total.bind(2);
        dispatch(share_, color, color, 0, kLastBand);
        build_levels(color, 0);
        for (int level = 0; level <= kLastBand; ++level) dispatch(accumulate_, color, blended, level, kLastBand);
      }
    }
    dispatch(collapse_, blended, blended, kLastBand, kLastBand);
    fill_holes(blended, kLastBand);
    for (int level = kLastBand - 1; level >= 0; --level) dispatch(collapse_, blended, blended, level, kLastBand);
    build_levels(blended, 0);
    glGenerateTextureMipmap(total.id());
    gpu_.check("เกลี่ยสีผิว");
    return {finish(blended, total, color), gains};
  }

 private:
  // วาดผิวกางลงผัง uv พร้อมสีจากรูปและน้ำหนัก
  void project(const PhotoView& view, const cv::Vec3f& gain, const GpuTarget& target) {
    const GpuTexture photo(view.image);
    glTextureParameterf(photo.id(), GL_TEXTURE_MAX_ANISOTROPY, 8);
    const GpuTexture nearest(GL_RG32F, view.image.size(), 1);
    glTextureParameteri(nearest.id(), GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTextureParameteri(nearest.id(), GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    {
      const GpuTarget depth({&nearest});
      depth.bind();
      glClearColor(1000, 1, 0, 0);
      glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
      const std::vector<std::uint32_t> triangles(model_.triangles().begin(), model_.triangles().end());
      std::vector<float> data;
      for (Eigen::Index v = 0; v < view.vertices.rows(); ++v) {
        const auto position = view.vertices.row(v);
        data.insert(data.end(), {position.x(), position.y(), position.z(), is_skin_[static_cast<std::size_t>(v)]});
      }
      const GpuMesh head(data, {3, 1}, triangles.data(), triangles.size());
      const Eigen::Matrix4f clip = clip_matrix(view.camera, view.image.size());
      depth_.use();
      glUniformMatrix4fv(depth_.at("clip"), 1, GL_FALSE, clip.data());
      glEnable(GL_DEPTH_TEST);
      head.draw();
      glDisable(GL_DEPTH_TEST);
    }

    const Points normals = vertex_normals(view.vertices, model_.triangles());
    const GpuMesh mesh = unwrapped(view.vertices, normals);
    target.bind();
    photo_.use();
    photo.bind(0);
    nearest.bind(1);
    glUniform3f(photo_.at("camera"), static_cast<float>(view.camera.focal), static_cast<float>(view.camera.center.x),
                static_cast<float>(view.camera.center.y));
    glUniform3f(photo_.at("gain"), gain[2], gain[1], gain[0]);
    mesh.draw();
    glMemoryBarrier(kWritten);
    gpu_.check("ฉายรูปลงผิว");
  }

  GpuMesh unwrapped(const Points& a, const Points& b) const {
    std::vector<float> data;
    data.reserve(skin_.vertices.size() * 9);
    for (std::size_t i = 0; i < skin_.vertices.size(); ++i) {
      const int v = skin_.vertices[i];
      data.insert(data.end(), {skin_.uvs[i].x(), skin_.uvs[i].y(), a(v, 0), a(v, 1), a(v, 2), b(v, 0), b(v, 1),
                               b(v, 2), usable_[static_cast<std::size_t>(v)]});
    }
    return {data, {2, 3, 3, 1}, skin_.triangles.data(), skin_.triangles.size()};
  }

  void dispatch(const GpuProgram& program, const GpuTexture& source, const GpuTexture& target, int level,
                int last) const {
    program.use();
    source.bind(0);
    glBindImageTexture(0, target.id(), level, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA16F);
    glUniform1i(0, level);
    glUniform1i(1, last);
    const cv::Size size = target.size(level);
    glDispatchCompute(static_cast<GLuint>(size.width + 7) / 8, static_cast<GLuint>(size.height + 7) / 8, 1);
    glMemoryBarrier(kWritten);
  }

  void build_levels(const GpuTexture& texture, int from) const {
    const int last = texture.levels() - 1;
    for (int level = from + 1; level <= last; ++level) dispatch(down_, texture, texture, level, last);
  }

  // เติมส่วนที่ alpha เป็น 0 ในชั้น from ด้วยสีรอบข้าง
  void fill_holes(const GpuTexture& texture, int from) const {
    build_levels(texture, from);
    const int last = texture.levels() - 1;
    for (int level = last; level >= from; --level) dispatch(fill_, texture, texture, level, last);
  }

  Eigen::Index most_frontal() const {
    const std::vector<int> face = model_.group("hockey_mask");
    std::vector<float> facing;
    for (const PhotoView& view : views_) {
      const Points normals = vertex_normals(view.vertices, model_.triangles());
      float sum = 0;
      for (const int v : face) sum -= normals.row(v).dot(view.vertices.row(v).normalized());
      facing.push_back(sum);
    }
    return std::max_element(facing.begin(), facing.end()) - facing.begin();
  }

  // แสงและสมดุลสีของกล้องต่างกันในแต่ละรูป หาตัวคูณที่ทำให้ผิวจุดเดียวกันได้สีเดียวกัน โดยยึดรูปที่ใบหน้าหันเข้ากล้องที่สุด
  std::vector<cv::Vec3f> match_colors() {
    const cv::Size small(kSmallSize, kSmallSize);
    std::vector<cv::Mat3f> colors;
    std::vector<cv::Mat1f> weights;
    for (const PhotoView& view : views_) {
      const GpuTexture color(GL_RGBA16F, small, 1);
      const GpuTexture weight(GL_R32F, small, 1);
      const GpuTarget target({&color, &weight});
      target.bind();
      glClearColor(0, 0, 0, 0);
      glClear(GL_COLOR_BUFFER_BIT);
      project(view, {1, 1, 1}, target);
      colors.emplace_back(color.read(CV_32FC3));
      weights.emplace_back(weight.read(CV_32FC1));
    }
    const auto count = static_cast<Eigen::Index>(views_.size());
    const Eigen::Index anchor = most_frontal();
    if (cv::countNonZero(weights[static_cast<std::size_t>(anchor)]) == 0) {
      throw std::runtime_error("ไม่มีรูปไหนเห็นผิวหน้า");
    }

    std::vector<cv::Vec3f> gains(views_.size());
    for (int channel = 0; channel < 3; ++channel) {
      Eigen::MatrixXd left = 1e-3 * Eigen::MatrixXd::Identity(count, count);
      Eigen::VectorXd right = Eigen::VectorXd::Zero(count);
      left(anchor, anchor) = 1e9;
      for (Eigen::Index i = 0; i < count; ++i) {
        for (Eigen::Index j = i + 1; j < count; ++j) {
          std::vector<double> ratios;
          for (int p = 0; p < kSmallSize * kSmallSize; ++p) {
            const float shared = std::min(weights[i](p), weights[j](p));
            const float a = colors[i](p)[channel], b = colors[j](p)[channel];
            if (shared > 0.004f && a > 0.05f && b > 0.05f && a < 0.97f && b < 0.97f) ratios.push_back(std::log(b / a));
          }
          if (ratios.size() < 200) continue;
          std::nth_element(ratios.begin(), ratios.begin() + ratios.size() / 2, ratios.end());
          const double ratio = ratios[ratios.size() / 2];  // log gain_i - log gain_j
          const double strength = static_cast<double>(ratios.size()) / (kSmallSize * kSmallSize);
          left(i, i) += strength;
          left(j, j) += strength;
          left(i, j) -= strength;
          left(j, i) -= strength;
          right[i] += strength * ratio;
          right[j] -= strength * ratio;
        }
      }
      const Eigen::VectorXd logs = left.ldlt().solve(right);
      for (Eigen::Index i = 0; i < count; ++i) {
        gains[static_cast<std::size_t>(i)][channel] = static_cast<float>(std::clamp(std::exp(logs[i]), 0.5, 2.0));
      }
    }
    return gains;
  }

  static Points rest_pose(const GnmModel& model, const Eigen::VectorXf& identity) {
    GnmParameters parameters = model.neutral();
    parameters.identity = identity;
    return model.vertices(parameters);
  }

  // สีและความมั่นใจของแต่ละจุดจากภาพที่เกลี่ยแล้ว
  struct Seen {
    Eigen::MatrixX3d colors;     // BGR 0-1
    Eigen::VectorXd confidence;  // 0 = ไม่มีรูปเห็น
  };

  Seen at_vertices(const GpuTexture& blended, const GpuTexture& weights) const {
    const cv::Mat3f colors = blended.read(CV_32FC3, kSmoothLevel);
    const cv::Mat1f confidence = weights.read(CV_32FC1, kSmoothLevel);
    Seen seen{Eigen::MatrixX3d::Zero(model_.vertex_count(), 3), Eigen::VectorXd::Zero(model_.vertex_count())};
    for (std::size_t i = 0; i < skin_.vertices.size(); ++i) {
      const int v = skin_.vertices[i];
      const cv::Point at(std::min(cvFloor(skin_.uvs[i].x() * colors.cols), colors.cols - 1),
                         std::min(cvFloor(skin_.uvs[i].y() * colors.rows), colors.rows - 1));
      for (int k = 0; k < 3; ++k) seen.colors(v, k) = colors(at)[k];
      seen.confidence[v] = std::min(1.0, std::pow(confidence(at), 0.25)) * usable_[static_cast<std::size_t>(v)];
    }
    return seen;
  }

  // ค่าที่เรียบที่สุดบนผิว 3D ที่ยังใกล้ค่าที่กำหนดตาม strength จึงไม่เกิดรอยที่ขอบผัง uv
  Eigen::MatrixX3d spread(const Eigen::MatrixX3d& values, const Eigen::VectorXd& strength) const {
    const Eigen::Index count = model_.vertex_count();
    std::vector<Eigen::Triplet<double>> entries;
    for (int v = 0; v < count; ++v) entries.emplace_back(v, v, strength[v] + 1e-9);
    std::set<std::pair<int, int>> edges;
    for (std::size_t t = 0; t < skin_.triangles.size(); t += 3) {
      for (std::size_t k = 0; k < 3; ++k) {
        const int a = skin_.vertices[skin_.triangles[t + k]];
        const int b = skin_.vertices[skin_.triangles[t + (k + 1) % 3]];
        if (!edges.insert(std::minmax(a, b)).second) continue;
        entries.emplace_back(a, a, 1);
        entries.emplace_back(b, b, 1);
        entries.emplace_back(a, b, -1);
        entries.emplace_back(b, a, -1);
      }
    }
    Eigen::SparseMatrix<double> left(count, count);
    left.setFromTriplets(entries.begin(), entries.end());
    const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver(left);
    if (solver.info() != Eigen::Success) throw std::runtime_error("คำนวณสีผิวส่วนที่มองไม่เห็นไม่สำเร็จ");
    return solver.solve(strength.asDiagonal() * values);
  }

  // ไฟคนละสีส่องสองข้างของหน้าทำให้ซีกหนึ่งม่วงอีกซีกส้ม ผิวจริงสองข้างใกล้เคียงกัน
  // จึงปรับสองข้างเข้าหาค่ากลาง เฉพาะความต่างที่กว้างๆ ไม่แตะไฝ ริ้วรอย หรือเงาเล็กๆ
  Eigen::MatrixX3d balance_light(const Seen& seen) const {
    const Eigen::VectorXd brightness = seen.colors.rowwise().mean();
    std::vector<double> face;
    for (const int v : model_.group("hockey_mask")) {
      if (seen.confidence[v] > 0.3) face.push_back(brightness[v]);
    }
    if (face.empty()) return Eigen::MatrixX3d::Ones(seen.colors.rows(), 3);
    std::nth_element(face.begin(), face.begin() + face.size() / 2, face.end());
    const double dark = 0.55 * face[face.size() / 2];  // มืดกว่านี้คือผม คิ้ว หรือเสื้อ
    Eigen::MatrixX3d correction = Eigen::MatrixX3d::Zero(seen.colors.rows(), 3);
    Eigen::VectorXd strength = Eigen::VectorXd::Zero(seen.colors.rows());
    for (const int v : skin_.vertices) {
      const int other = model_.mirror_vertices()[static_cast<std::size_t>(v)];
      if (std::min(seen.confidence[v], seen.confidence[other]) < 0.3) continue;
      if (std::min(brightness[v], brightness[other]) < dark) continue;
      correction.row(v) = 0.5 * (seen.colors.row(other).array().max(0.02) / seen.colors.row(v).array().max(0.02)).log();
      strength[v] = 0.01;
    }
    return spread(correction, strength).array().exp();
  }

  // สีของผิวทุกจุด โดยส่วนที่ไม่มีรูปเห็นเดาจากส่วนที่เห็นในความสูงเดียวกัน เช่น คอกับเสื้อ
  // เหนือติ่งหูไปด้านหลังเดาเป็นสีผมเฉลี่ย ผลใน scalp คือสัดส่วนที่ควรมีลายผม
  Eigen::MatrixX3d complete_colors(const Seen& seen, Eigen::VectorXf& scalp) const {
    const std::vector<int> ears = model_.group("ears");
    double lobe = 1e9, ear_top = -1e9, ear_depth = 0;
    double brow = -1e9;  // ขอบบนของหน้าผาก สูงกว่านี้เป็นกระหม่อม
    for (const int v : model_.group("forehead_region")) brow = std::max<double>(brow, rest_(v, 1));
    for (const int v : ears) {
      lobe = std::min<double>(lobe, rest_(v, 1));
      ear_top = std::max<double>(ear_top, rest_(v, 1));
      ear_depth += rest_(v, 2) / static_cast<double>(ears.size());
    }
    std::vector<int> visible;
    Eigen::RowVector3d hair = Eigen::RowVector3d::Zero();
    double hair_weight = 1e-9;
    for (Eigen::Index v = 0; v < rest_.rows(); ++v) {
      if (seen.confidence[v] < 0.3) continue;
      if (rest_(v, 2) < ear_depth + 0.03) visible.push_back(static_cast<int>(v));
      if (rest_(v, 1) > ear_top && rest_(v, 2) < ear_depth + 0.03) {
        hair += seen.confidence[v] * seen.colors.row(v);
        hair_weight += seen.confidence[v];
      }
    }
    hair /= hair_weight;

    Eigen::MatrixX3d values = seen.colors;
    Eigen::VectorXd strength = 10 * seen.confidence.array().square();
    scalp = Eigen::VectorXf::Zero(rest_.rows());
    for (Eigen::Index v = 0; v < rest_.rows(); ++v) {
      if (mouth_[static_cast<std::size_t>(v)]) {
        values.row(v) << kMouth[0] / 255.0, kMouth[1] / 255.0, kMouth[2] / 255.0;
        strength[v] = 1;
        continue;
      }
      // ไล่จากต้นคอถึงติ่งหู ไม่ให้แนวผมท้ายทอยเป็นเส้นคม
      const double height = std::clamp((rest_(v, 1) - lobe) / 0.02 + 0.5, 0.0, 1.0);
      const double limit = rest_(v, 1) > ear_top ? ear_depth + 0.03 : ear_depth;
      const double behind = std::clamp((limit - rest_(v, 2)) / 0.02 + 0.5, 0.0, 1.0);
      const double above = std::clamp((rest_(v, 1) - brow) / 0.02, 0.0, 1.0);
      scalp[v] = static_cast<float>(height * std::max(behind, above));
      if (seen.confidence[v] > 0.1 || is_skin_[static_cast<std::size_t>(v)] == 0 || rest_(v, 2) > ear_depth) continue;
      Eigen::RowVector3d nearby = Eigen::RowVector3d::Zero();
      double total = 1e-12;
      for (const int other : visible) {
        const Eigen::RowVector3d gap = (rest_.row(v) - rest_.row(other)).cast<double>();
        const double weight = seen.confidence[other] * std::exp(-0.5 * (std::pow(gap.y() / 0.006, 2) +
                                                                         (gap.x() * gap.x() + gap.z() * gap.z()) / 0.0016));
        nearby += weight * seen.colors.row(other);
        total += weight;
      }
      if (scalp[v] < 0.01 && total < 1e-6) continue;
      values.row(v) = (scalp[v] * hair + (1 - scalp[v]) * nearby / total).eval();
      strength[v] = 0.05;
    }
    return spread(values, strength);
  }

  // กางศีรษะเป็นแผ่นรอบกระหม่อมด้านหลัง ระยะบนแผ่นใกล้ระยะจริงบนผิว (เมตร)
  Eigen::Matrix<float, Eigen::Dynamic, 2> scalp_positions() const {
    const Eigen::RowVector3f center = 0.5f * (rest_.row(model_.group("left_temple_region").at(0)) +
                                              rest_.row(model_.group("right_temple_region").at(0))) -
                                      Eigen::RowVector3f(0, 0, 0.06f);
    const Eigen::RowVector3f pole = Eigen::RowVector3f(0, 0.6f, -0.8f);
    const Eigen::RowVector3f up(0, 0.8f, 0.6f);
    Eigen::Matrix<float, Eigen::Dynamic, 2> result(rest_.rows(), 2);
    for (Eigen::Index v = 0; v < rest_.rows(); ++v) {
      const Eigen::RowVector3f way = (rest_.row(v) - center).normalized();
      const float angle = std::acos(std::clamp(way.dot(pole), -1.0f, 1.0f));
      const Eigen::Vector2f flat(way.x(), way.dot(up));
      result.row(v) = 0.09f * angle * flat.normalized().transpose();
    }
    return result;
  }

  // ตัดแผ่นลายผมจากข้างศีรษะส่วนที่เห็นชัดที่สุด หารด้วยสีเฉลี่ยรอบข้างให้เหลือแต่เส้น
  cv::Mat hair_strands(const GpuMesh& mesh, const Eigen::Matrix<float, Eigen::Dynamic, 2>& flat, const Seen& seen,
                       const Eigen::VectorXf& scalp, Eigen::RowVector2f& place) const {
    int best = -1;
    double best_score = 0;
    for (const int v : skin_.vertices) {
      if (scalp[v] < 0.99f || seen.confidence[v] < 0.4) continue;
      double score = 0, count = 0;
      for (const int other : skin_.vertices) {
        if ((flat.row(other) - flat.row(v)).cwiseAbs().maxCoeff() > kPatchMeters / 2) continue;
        score += scalp[other] * seen.confidence[other];
        ++count;
      }
      score /= count;
      if (score > best_score) best_score = score, best = v;
    }
    const cv::Size size(kPatchPixels, kPatchPixels);
    if (best < 0) return cv::Mat(size, CV_8UC3, cv::Scalar::all(128));
    place = flat.row(best);
    const GpuTexture color(GL_RGBA16F, size, 1), confidence(GL_R32F, size, 1);
    const GpuTarget target({&color, &confidence});
    target.bind();
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    patch_.use();
    glUniform4f(patch_.at("window"), place.x(), place.y(), kPatchMeters / 2, 1);
    mesh.draw();
    glMemoryBarrier(kWritten);
    const cv::Mat3f picture = color.read(CV_32FC3);
    cv::Mat1f known;
    cv::threshold(confidence.read(CV_32FC1), known, 0.2, 1, cv::THRESH_BINARY);
    cv::Mat3f known3, average, detail;
    cv::merge(std::vector<cv::Mat>{known, known, known}, known3);
    const double blur = kPatchPixels * 0.006 / kPatchMeters;
    cv::Mat3f sum, share;
    cv::GaussianBlur(picture.mul(known3), sum, {}, blur);
    cv::GaussianBlur(known3, share, {}, blur);
    cv::divide(sum, cv::max(share, 1e-3), average);
    cv::divide(picture, cv::max(average, 0.02), detail);
    detail = detail.mul(known3) + (cv::Scalar::all(1) - known3);
    cv::Mat result;
    detail.convertTo(result, CV_8UC3, 127.5);
    return result;
  }

  cv::Mat finish(const GpuTexture& blended, const GpuTexture& weights, const GpuTexture& result) const {
    Seen seen = at_vertices(blended, weights);
    const Eigen::MatrixX3d light = balance_light(seen);
    seen.colors.array() *= light.array();
    Eigen::VectorXf scalp;
    const Eigen::MatrixX3d colors = complete_colors(seen, scalp);
    const Eigen::Matrix<float, Eigen::Dynamic, 2> flat = scalp_positions();

    std::vector<float> data;
    for (std::size_t i = 0; i < skin_.vertices.size(); ++i) {
      const int v = skin_.vertices[i];
      const auto value = [&](const Eigen::MatrixX3d& from, int channel) { return static_cast<float>(from(v, channel)); };
      data.insert(data.end(), {skin_.uvs[i].x(), skin_.uvs[i].y(), value(colors, 2), value(colors, 1),
                               value(colors, 0), value(light, 2), value(light, 1), value(light, 0), flat(v, 0),
                               flat(v, 1), usable_[static_cast<std::size_t>(v)], scalp[v]});
    }
    const GpuMesh mesh(data, {2, 3, 3, 2, 2}, skin_.triangles.data(), skin_.triangles.size());
    blended.bind(0);
    weights.bind(1);
    Eigen::RowVector2f place(1, 0);
    const GpuTexture strands(hair_strands(mesh, flat, seen, scalp, place));

    const GpuTarget target({&result});
    target.bind();
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    finish_.use();
    glUniform4f(finish_.at("window"), 0, 0, 0, 0);
    glUniform3f(finish_.at("patch_place"), place.x(), place.y(), kPatchMeters);
    strands.bind(2);
    mesh.draw();
    glMemoryBarrier(kWritten);
    fill_holes(result, 0);  // ขยายสีออกนอกขอบผัง ไม่ให้เห็นเส้นดำตอนย่อ texture
    const cv::Mat image = result.read(CV_8UC3);
    gpu_.check("ทำ texture");
    return image;
  }

  const Gpu& gpu_;
  const GnmModel& model_;
  const std::vector<PhotoView>& views_;
  Points rest_;  // หัวตรงหน้านิ่ง
  MeshPart skin_;
  std::vector<float> is_skin_;
  std::vector<bool> mouth_;
  std::vector<float> usable_;  // เฉพาะผิวที่อยู่ในรูปจริงได้
  GpuProgram depth_{kDepthVertex, kDepthFragment};
  GpuProgram photo_{kUnwrapVertex, kPhotoFragment};
  GpuProgram patch_{kFinishVertex, kPatchFragment};
  GpuProgram finish_{kFinishVertex, kFinishFragment};
  GpuProgram down_{kDown};
  GpuProgram fill_{kFill};
  GpuProgram share_{kShare};
  GpuProgram accumulate_{kAccumulate};
  GpuProgram collapse_{kCollapse};
};

}  // namespace

SkinTexture bake_skin(const Gpu& gpu, const GnmModel& model, const Eigen::VectorXf& identity,
                      const std::vector<PhotoView>& views, int size) {
  if (views.empty()) throw std::invalid_argument("ไม่มีรูปสำหรับทำสีผิว");
  if (size < 512 || (size & (size - 1)) != 0) throw std::invalid_argument("ขนาด texture ต้องเป็นกำลังของ 2 ตั้งแต่ 512");
  return Baker(gpu, model, identity, views).run(size);
}

}  // namespace cloneface
