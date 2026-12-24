#include "live_face/stage.h"

#include <Eigen/Geometry>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "core/kinematics.h"

namespace cloneface {
namespace {

constexpr int kShadowSize = 2048;
constexpr int kMultisamples = 4;
constexpr int kMaxChannels = 80;
constexpr float kFieldOfView = 0.42f;  // แคบเหมือนเลนส์ถ่ายคน หน้าไม่บิด

// ขยับจุดตามสีหน้า ข้อต่อ การเอนตัว และการหายใจ
constexpr char kDeform[] = R"(#version 450
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec2 uv;
layout(location = 3) in vec3 tint;
layout(location = 4) in vec4 weights;
layout(std430, binding = 0) readonly buffer Offsets { float offsets[]; };
uniform mat4 joints[4];
uniform int channel_count, vertex_count;
uniform int channels[80];
uniform float amounts[80];
uniform vec3 sway;
uniform float breath;
void deform(out vec3 p, out vec3 n) {
  p = position;
  n = normal;
  if (vertex_count > 0) for (int i = 0; i < channel_count; ++i) {
    int at = (channels[i] * vertex_count + gl_VertexID) * 6;
    p += amounts[i] * vec3(offsets[at], offsets[at + 1], offsets[at + 2]);
    n += amounts[i] * vec3(offsets[at + 3], offsets[at + 4], offsets[at + 5]);
  }
  float body = 1.0 - dot(weights, vec4(1));
  float chest = body * exp(-pow((position.y + 0.10) / 0.16, 2.0));
  p += normal * chest * breath * 0.0022 * smoothstep(-0.05, 0.10, position.z);
  p.y += breath * 0.0012 * smoothstep(-0.30, 0.05, position.y);
  mat4 pose = mat4(1) * body;
  for (int j = 0; j < 4; ++j) pose += weights[j] * joints[j];
  p = (pose * vec4(p, 1)).xyz;
  n = mat3(pose) * n;
  p += sway * smoothstep(-0.95, 0.0, position.y);
}
)";

constexpr char kActorVertex[] = R"(
uniform mat4 clip, light_clip;
uniform vec3 eye;
uniform int surface;
out vec3 world, rest;
centroid out vec3 world_normal, color_tint;
out vec2 at;
out vec4 light_at;
flat out float eye_side;
void main() {
  vec3 p, n;
  deform(p, n);
  world = p;
  rest = position;
  world_normal = n;
  color_tint = tint;
  at = uv;
  eye_side = weights[2] > 0.5 ? 1.0 : -1.0;
  light_at = light_clip * vec4(p + normalize(n) * 0.0012, 1);
  gl_Position = clip * vec4(p, 1);
  if (surface <= 1 && uv.x > 0.86 && uv.y < 0.10 && weights[2] + weights[3] < 0.01) {
    // ผนังในปากหุบตัวแล้วทะลุริมฝีปากได้ จึงให้อยู่หลังริมฝีปากเสมอ
    vec4 behind = clip * vec4(p + normalize(p - eye) * 0.007, 1);
    gl_Position.z = behind.z / behind.w * gl_Position.w;
  }
}
)";

constexpr char kShadowVertex[] = R"(
uniform mat4 light_clip;
void main() {
  vec3 p, n;
  deform(p, n);
  gl_Position = light_clip * vec4(p, 1);
}
)";

constexpr char kShadowFragment[] = R"(#version 450
void main() {}
)";

constexpr char kLighting[] = R"(#version 450
layout(binding = 1) uniform sampler2DShadow shadow_map;
layout(binding = 2) uniform sampler2D environment;
uniform vec3 key_direction, key_color, rim_direction, rim_color;
uniform float shadow_softness;
const float PI = 3.14159265;
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float shadow_at(vec4 light_at) {
  vec3 q = light_at.xyz * 0.5 + 0.5;
  if (max(max(abs(light_at.x), abs(light_at.y)), abs(light_at.z)) > 0.995) return 1.0;
  float turn = 6.28318 * hash(gl_FragCoord.xy), sum = 0.0;
  for (int i = 0; i < 32; ++i) {
    float r = sqrt((float(i) + 0.5) / 32.0) * shadow_softness, a = float(i) * 2.39996 + turn;
    sum += texture(shadow_map, vec3(q.xy + r * vec2(cos(a), sin(a)), q.z));
  }
  return sum / 32.0;
}
vec3 around(vec3 d, float level) {
  return textureLod(environment, vec2(atan(d.x, d.z) / (2.0 * PI) + 0.5, asin(clamp(d.y, -1.0, 1.0)) / PI + 0.5), level).rgb;
}
vec3 irradiance(vec3 n) {
  vec3 u = normalize(cross(n, abs(n.y) < 0.9 ? vec3(0, 1, 0) : vec3(1, 0, 0))), v = cross(n, u);
  vec3 sum = around(n, 6.0) * 2.0;
  for (int i = 0; i < 6; ++i) { float a = float(i) * 1.0472; sum += around(normalize(n + 1.05 * (cos(a) * u + sin(a) * v)), 6.0); }
  return sum / 8.0;
}
)";

constexpr char kActorFragment[] = R"(
in vec3 world, rest;
// centroid: สามเหลี่ยมบางมากที่ขอบจะไม่ถูกคาดค่าออกไปนอกรูปจนสีล้นเป็นจุดขาว
centroid in vec3 world_normal, color_tint;
in vec2 at;
in vec4 light_at;
flat in float eye_side;
layout(binding = 0) uniform sampler2D image;
uniform vec3 eye, tone, eye_centers[2];
uniform mat4 head_inverse;
uniform int surface;
uniform float mouth_depth;
out vec4 result;

float hash3(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float noise(vec3 x) {
  vec3 i = floor(x), f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash3(i), hash3(i + vec3(1,0,0)), f.x), mix(hash3(i + vec3(0,1,0)), hash3(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(hash3(i + vec3(0,0,1)), hash3(i + vec3(1,0,1)), f.x), mix(hash3(i + vec3(0,1,1)), hash3(i + vec3(1,1,1)), f.x), f.y), f.z);
}
const int SKIN = 1, CLOTH = 2, DENIM = 3, LEATHER = 4, METAL = 5, HAIR = 6, EYE = 7, GLOW = 8, WET = 9;
vec3 face_axis;
float height(vec3 p) {
  vec2 q = face_axis.x > 0.5 ? p.zy : face_axis.y > 0.5 ? p.xz : p.xy;
  if (surface == SKIN) return 0.00005 * noise(p * 1500.0) + 0.00009 * noise(p * 620.0);
  if (surface == CLOTH) {
    float rib = abs(sin(q.x * 1150.0 + 1.3 * sin(q.y * 1700.0)));
    return 0.00022 * rib * (0.7 + 0.3 * sin(q.y * 1700.0)) + 0.0011 * noise(p * 38.0);
  }
  if (surface == DENIM) return 0.00020 * sin((q.x + q.y) * 1900.0) + 0.00010 * noise(p * 900.0) + 0.0018 * noise(p * vec3(24, 60, 24));
  if (surface == LEATHER) return 0.00042 * abs(noise(p * 330.0) - 0.5) + 0.0008 * noise(p * 42.0);
  if (surface == METAL) return 0.000025 * noise(p * vec3(900, 60, 900)) + 0.00035 * noise(p * 30.0);
  return 0.0;
}
float ggx(float nh, float a) { float d = nh * nh * (a * a - 1.0) + 1.0; return a * a / (PI * d * d); }
vec3 specular(vec3 n, vec3 v, vec3 l, float rough, vec3 f0) {
  vec3 h = normalize(v + l);
  float a = rough * rough, nl = max(dot(n, l), 0.0), nv = max(dot(n, v), 0.001), k = (rough + 1.0) * (rough + 1.0) / 8.0;
  float g = 0.25 / ((nl * (1.0 - k) + k) * (nv * (1.0 - k) + k));
  return (f0 + (1.0 - f0) * pow(1.0 - max(dot(v, h), 0.0), 5.0)) * ggx(max(dot(n, h), 0.0), a) * g * nl;
}
vec3 mirror(vec3 n, vec3 v, float rough, vec3 f0) {
  float nv = max(dot(n, v), 0.0);
  vec4 r = rough * vec4(-1, -0.0275, -0.572, 0.022) + vec4(1, 0.0425, 1.04, -0.04);
  float a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
  vec2 ab = vec2(-1.04, 1.04) * a004 + r.zw;
  return around(reflect(-v, n), rough * 7.0) * (f0 * ab.x + ab.y);
}
float strand(vec3 t, vec3 v, vec3 l, float power) {
  float d = dot(t, normalize(v + l));
  return smoothstep(-1.0, 0.0, d) * pow(sqrt(max(1.0 - d * d, 0.0)), power);
}
void main() {
  vec3 v = normalize(eye - world), n = normalize(world_normal);
  vec3 axis = abs(n);
  face_axis = step(max(axis.yzx, axis.zxy), axis);
  if (!gl_FrontFacing && surface != HAIR) n = -n;
  if (surface == HAIR && dot(n, v) < 0.0) n = -n;

  vec2 where = at;
  if (surface == HAIR && at.x > 1.5) {
    // ไรผมค่อยๆ บางลงด้วยจำนวนจุดย่อยของ MSAA จึงไม่แตกเป็นเม็ด
    float dither = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    int covered = int(smoothstep(0.0, 0.95, at.x - 2.0) * 4.0 + dither);
    if (covered == 0) discard;
    gl_SampleMask[0] = (1 << covered) - 1;
  } else {
    gl_SampleMask[0] = 0xF;
  }
  vec3 local = (head_inverse * vec4(world, 1)).xyz;
  vec3 from_eye = local - eye_centers[eye_side > 0.0 ? 0 : 1];
  vec3 albedo = pow(max(texture(image, where).rgb * color_tint.bgr * tone, vec3(0)), vec3(2.2));

  // รายละเอียดเล็กจางลงเมื่อมองไกล ภาพจะได้ไม่ระยิบ
  float footprint = length(fwidth(rest));
  float detail = 1.0 - smoothstep(0.0009, 0.0026, footprint);
  if (surface >= SKIN && surface <= METAL && detail > 0.0) {
    const float e = 0.00012;
    float h = height(rest);
    vec3 slope = (vec3(height(rest + vec3(e, 0, 0)), height(rest + vec3(0, e, 0)), height(rest + vec3(0, 0, e))) - h) / e;
    n = normalize(n - detail * (slope - dot(slope, n) * n));
  }

  if (surface == SKIN) albedo *= 0.80;
  float key = dot(n, key_direction);
  float lit = shadow_at(light_at);
  float ao = 1.0;
  vec3 color;
  if (surface == GLOW) {
    color = albedo * 5.0;
  } else if (surface == HAIR) {
    // ทิศของเส้นผมคือทิศที่ v ของผัง uv เพิ่ม
    vec3 px = dFdx(world), py = dFdy(world);
    float vx = dFdx(at.y), vy = dFdy(at.y);
    vec3 t = px * vy - py * vx;
    t = cross(n, dot(t, t) > 1e-20 ? normalize(t) : vec3(1, 0, 0));
    t = normalize(t + 1e-5);
    float grain = texture(image, where).g - 0.86;
    vec3 t1 = normalize(t + n * (grain * 1.1 - 0.06)), t2 = normalize(t + n * (grain * 1.4 + 0.12));
    float wrap = clamp((key + 0.30) / 1.30, 0.0, 1.0);
    color = albedo * (key_color * wrap * mix(0.25, 1.0, lit) / 1.0 * 0.62 + irradiance(n) * 0.95);
    vec3 shine = vec3(0.075) + 0.25 * albedo;
    float cover = dot(color_tint, vec3(0.3333));
    color += key_color * lit * smoothstep(-0.2, 0.4, key) * cover * (shine * 0.55 * strand(t1, v, key_direction, 110.0) + albedo * 0.85 * strand(t2, v, key_direction, 22.0));
    color += rim_color * smoothstep(-0.1, 0.5, dot(n, rim_direction)) * cover * (shine * 0.7 * strand(t1, v, rim_direction, 50.0) + albedo * 0.35);
    color += mirror(n, v, 0.55, vec3(0.045)) * 0.55 * cover;
  } else {
    float rough = 0.6;
    vec3 f0 = vec3(0.04), diffuse = albedo;
    vec3 wrap = vec3(0);
    float sheen = 0.0;
    if (surface == SKIN) { rough = 0.47; f0 = vec3(0.028); wrap = vec3(0.26, 0.13, 0.09); }
    else if (surface == 0) { rough = 0.60; f0 = vec3(0.022); wrap = vec3(0.26, 0.15, 0.11); }
    else if (surface == CLOTH) { rough = 0.86; sheen = 0.35; }
    else if (surface == DENIM) { rough = 0.80; sheen = 0.18; }
    else if (surface == LEATHER) rough = 0.42;
    else if (surface == METAL) { rough = 0.24 + 0.16 * noise(rest * 55.0); f0 = max(albedo, vec3(0.05)); diffuse = vec3(0); }
    else if (surface == WET) { rough = 0.20; f0 = vec3(0.035); wrap = vec3(0.25, 0.10, 0.08); }
    else if (surface == EYE) {
      // เงาเปลือกตาบนลูกตา และกระจกตาใส
      rough = 0.045;
      f0 = vec3(0.030);
      wrap = vec3(0.30, 0.20, 0.18);
      ao = (1.0 - 0.72 * smoothstep(0.0005, 0.0085, from_eye.y)) * (1.0 - 0.40 * smoothstep(0.004, 0.0095, -from_eye.y)) * (1.0 - 0.45 * smoothstep(0.007, 0.0135, abs(from_eye.x)));
    }
    if (surface == WET) ao = mix(0.10, 1.0, smoothstep(mouth_depth - 0.040, mouth_depth - 0.004, local.z));
    vec3 facing = clamp((vec3(key) + wrap) / (1.0 + wrap), 0.0, 1.0);
    // แสงซึมผ่านผิว ขอบเงาจึงออกแดง
    vec3 soft = surface <= SKIN || surface == WET ? pow(vec3(lit), vec3(0.80, 1.0, 1.06)) : vec3(lit);
    color = diffuse * (key_color * facing * soft + irradiance(n) * ao * 1.05) * mix(1.0, ao, 0.6);
    float rim = max(dot(n, rim_direction), 0.0);
    color += diffuse * rim_color * rim * 0.9 * ao;
    color += (key_color * lit * specular(n, v, key_direction, rough, f0) + rim_color * specular(n, v, rim_direction, rough, f0) * 0.8) * ao;
    if (surface == SKIN) color += key_color * lit * specular(n, v, key_direction, 0.30, f0) * 0.22;
    // ประกายตา ไม่ให้เงาผมหรือเปลือกตาดับจนตาดูไร้ชีวิต
    if (surface == EYE) color += key_color * (0.75 - 0.75 * lit * ao) * specular(n, v, key_direction, 0.13, f0);
    float gap = surface >= CLOTH && surface <= METAL ? smoothstep(0.05, 0.7, dot(color_tint, vec3(0.3333))) : 1.0;
    color += mirror(n, v, rough, f0) * ao * gap;
    color += sheen * albedo * pow(1.0 - max(dot(n, v), 0.0), 3.0) * irradiance(n);
  }
  result = vec4(color, 1);
}
)";

constexpr char kFullscreenVertex[] = R"(#version 450
out vec2 at;
void main() {
  at = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(at * 2.0 - 1.0, 1, 1);
})";

// ฉากหลังเบลอตามระยะซูม เหมือนกล้องชัดตื้น
constexpr char kBackdropFragment[] = R"(#version 450
in vec2 at;
layout(binding = 0) uniform sampler2D image;
uniform float blur;
out vec4 result;
void main() {
  vec2 size = vec2(textureSize(image, 0));
  vec3 sum = textureLod(image, at, 0.0).rgb;
  if (blur > 0.6) {
    float level = max(log2(blur / 3.2), 0.0);
    sum = vec3(0);
    float total = 0.0;
    for (int i = 0; i < 40; ++i) {
      float r = sqrt((float(i) + 0.5) / 40.0), a = float(i) * 2.39996;
      vec3 c = textureLod(image, at + r * blur * vec2(cos(a), sin(a)) / size, level).rgb;
      float w = 1.0 + 0.5 * min(max(c.r, max(c.g, c.b)), 4.0);
      sum += c * w;
      total += w;
    }
    sum /= total;
  }
  result = vec4(sum, 1);
})";

constexpr char kFloorVertex[] = R"(#version 450
uniform mat4 clip, light_clip;
uniform float level;
out vec3 world;
out vec4 light_at;
void main() {
  vec2 q = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 2.0;
  world = vec3(q.x, level + 0.0015, q.y);
  light_at = light_clip * vec4(world, 1);
  gl_Position = clip * vec4(world, 1);
})";

// เงาของตัวละครบนพื้น คูณลงบนฉากที่วาดไว้แล้ว
constexpr char kFloorFragment[] = R"(
in vec3 world;
in vec4 light_at;
out vec4 result;
void main() {
  float fade = smoothstep(1.9, 1.1, length(world.xz));
  float contact = 0.0;
  for (int i = 0; i < 2; ++i) {
    vec2 q = (world.xz - vec2(i == 0 ? 0.085 : -0.085, 0.045)) / vec2(0.085, 0.17);
    contact = max(contact, exp(-dot(q, q) * 0.9));
  }
  float body = exp(-dot(world.xz, world.xz) * 5.0);
  vec3 key = key_color * max(key_direction.y, 0.0), fill = irradiance(vec3(0, 1, 0));
  vec3 light = (key * shadow_at(light_at) + fill * (1.0 - 0.80 * contact) * (1.0 - 0.35 * body)) / (key + fill);
  result = vec4(mix(vec3(1), light, fade), 1);
})";

constexpr char kGlowFragment[] = R"(#version 450
in vec2 at;
layout(binding = 0) uniform sampler2D image;
uniform float exposure;
out vec4 result;
void main() {
  vec3 c = textureLod(image, at, 0.0).rgb * exposure;
  float peak = max(c.r, max(c.g, c.b));
  result = vec4(c * smoothstep(1.25, 3.0, peak), 1);
})";

constexpr char kFinishFragment[] = R"(#version 450
in vec2 at;
layout(binding = 0) uniform sampler2D image;
layout(binding = 1) uniform sampler2D glow;
uniform float exposure;
out vec4 result;
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
void main() {
  vec3 c = texture(image, at).rgb * exposure;
  c += 0.16 * textureLod(glow, at, 1.5).rgb + 0.14 * textureLod(glow, at, 3.0).rgb + 0.12 * textureLod(glow, at, 4.5).rgb;
  // ACES (Stephen Hill)
  c = mat3(0.59719, 0.07600, 0.02840, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566, 0.83777) * c;
  c = (c * (c + 0.0245786) - 0.000090537) / (c * (0.983729 * c + 0.4329510) + 0.238081);
  c = clamp(mat3(1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367, -0.00605, 1.07602) * c, 0.0, 1.0);
  vec2 q = at - 0.5;
  c *= 1.0 - 0.42 * dot(q, q);
  result = vec4(pow(c, vec3(1.0 / 2.2)) + (hash(gl_FragCoord.xy) - 0.5) / 255.0, 1);
})";

Eigen::Matrix4f look_at(const Eigen::Vector3f& eye, const Eigen::Vector3f& back) {
  const Eigen::Vector3f right = Eigen::Vector3f::UnitY().cross(back).normalized();
  Eigen::Matrix3f axes;
  axes << right, back.cross(right), back;
  Eigen::Matrix4f view = Eigen::Matrix4f::Identity();
  view.topLeftCorner<3, 3>() = axes.transpose();
  view.topRightCorner<3, 1>() = -axes.transpose() * eye;
  return view;
}

void set(const GpuProgram& program, const char* name, const Eigen::Matrix4f& value) {
  glUniformMatrix4fv(program.at(name), 1, GL_FALSE, value.data());
}
void set(const GpuProgram& program, const char* name, const Eigen::Vector3f& value) {
  glUniform3fv(program.at(name), 1, value.data());
}
void set(const GpuProgram& program, const char* name, float value) { glUniform1f(program.at(name), value); }

float blend(float a, float b, float t) { return a + (b - a) * t; }

}  // namespace

struct Stage::Actor {
  explicit Actor(const ModelPart& part)
      : mesh(vertex_data(part), {3, 3, 2, 3, 4}, part.triangles.data(), part.triangles.size()),
        texture(part.texture.empty() ? cv::Mat(1, 1, CV_8UC3, cv::Scalar::all(255)) : part.texture),
        surface(part.surface),
        tone(part.tone) {
    glTextureParameteri(texture.id(), GL_TEXTURE_WRAP_S, GL_REPEAT);
    if (part.offsets.empty()) return;
    vertex_count = static_cast<int>(part.positions.rows());
    std::vector<float> data;
    data.reserve(part.offsets.size() * static_cast<std::size_t>(vertex_count) * 6);
    for (std::size_t c = 0; c < part.offsets.size(); ++c) {
      for (Eigen::Index v = 0; v < vertex_count; ++v) {
        for (int k = 0; k < 3; ++k) data.push_back(part.offsets[c](v, k));
        for (int k = 0; k < 3; ++k) data.push_back(part.normal_offsets[c](v, k));
      }
    }
    glCreateBuffers(1, &offsets);
    glNamedBufferStorage(offsets, static_cast<GLsizeiptr>(data.size() * sizeof(float)), data.data(), 0);
  }
  ~Actor() { glDeleteBuffers(1, &offsets); }
  Actor(const Actor&) = delete;
  Actor& operator=(const Actor&) = delete;

  static std::vector<float> vertex_data(const ModelPart& part) {
    std::vector<float> data;
    data.reserve(static_cast<std::size_t>(part.positions.rows()) * 15);
    for (Eigen::Index v = 0; v < part.positions.rows(); ++v) {
      for (int k = 0; k < 3; ++k) data.push_back(part.positions(v, k));
      for (int k = 0; k < 3; ++k) data.push_back(part.normals(v, k));
      data.push_back(part.uvs[static_cast<std::size_t>(v)].x());
      data.push_back(part.uvs[static_cast<std::size_t>(v)].y());
      for (int k = 0; k < 3; ++k) data.push_back(part.tints(v, k));
      for (int k = 0; k < kJointCount; ++k) data.push_back(part.weights(v, k));
    }
    return data;
  }

  GpuMesh mesh;
  GpuTexture texture;
  Surface surface;
  Tone tone;
  GLuint offsets = 0;
  int vertex_count = 0;
};

struct Stage::Canvas {
  explicit Canvas(cv::Size canvas_size)
      : size(canvas_size),
        color(GL_RGBA16F, size, 1),
        glow(GL_RGBA16F, {std::max(1, size.width / 2), std::max(1, size.height / 2)}, 7),
        color_target({&color}),
        glow_target({&glow}) {
    glTextureParameteri(glow.id(), GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glCreateRenderbuffers(2, buffers);
    glNamedRenderbufferStorageMultisample(buffers[0], kMultisamples, GL_RGBA16F, size.width, size.height);
    glNamedRenderbufferStorageMultisample(buffers[1], kMultisamples, GL_DEPTH_COMPONENT32F, size.width, size.height);
    glCreateFramebuffers(1, &multisampled);
    glNamedFramebufferRenderbuffer(multisampled, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, buffers[0]);
    glNamedFramebufferRenderbuffer(multisampled, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, buffers[1]);
    glCreateFramebuffers(1, &resolved);
    glNamedFramebufferTexture(resolved, GL_COLOR_ATTACHMENT0, color.id(), 0);
    if (glCheckNamedFramebufferStatus(multisampled, GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
      throw std::runtime_error("เตรียมพื้นที่วาดบนการ์ดจอไม่ได้");
    }
  }
  ~Canvas() {
    glDeleteFramebuffers(1, &multisampled);
    glDeleteFramebuffers(1, &resolved);
    glDeleteRenderbuffers(2, buffers);
  }
  Canvas(const Canvas&) = delete;
  Canvas& operator=(const Canvas&) = delete;

  cv::Size size;
  GpuTexture color, glow;
  GpuTarget color_target, glow_target;
  GLuint buffers[2] = {};
  GLuint multisampled = 0, resolved = 0;
};

Stage::Stage()
    : actor_(std::make_unique<GpuProgram>((std::string(kDeform) + kActorVertex).c_str(),
                                          (std::string(kLighting) + kActorFragment).c_str())),
      shadow_(std::make_unique<GpuProgram>((std::string(kDeform) + kShadowVertex).c_str(), kShadowFragment)),
      floor_(std::make_unique<GpuProgram>(kFloorVertex, (std::string(kLighting) + kFloorFragment).c_str())),
      backdrop_(std::make_unique<GpuProgram>(kFullscreenVertex, kBackdropFragment)),
      glow_(std::make_unique<GpuProgram>(kFullscreenVertex, kGlowFragment)),
      finish_(std::make_unique<GpuProgram>(kFullscreenVertex, kFinishFragment)),
      shadow_map_(std::make_unique<GpuTexture>(GL_DEPTH_COMPONENT32F, cv::Size(kShadowSize, kShadowSize), 1)) {
  glTextureParameteri(shadow_map_->id(), GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
  glCreateFramebuffers(1, &shadow_target_);
  glNamedFramebufferTexture(shadow_target_, GL_DEPTH_ATTACHMENT, shadow_map_->id(), 0);
  glCreateVertexArrays(1, &empty_array_);
}

Stage::~Stage() {
  glDeleteFramebuffers(1, &shadow_target_);
  glDeleteVertexArrays(1, &empty_array_);
}

void Stage::set_face(const Face& face) {
  if (face.expression_names.size() > kMaxChannels) throw std::runtime_error("ช่องสีหน้ามากเกินไป");
  Actors actors;
  for (const ModelPart& part : face.parts) actors.push_back(std::make_unique<Actor>(part));
  face_ = std::move(actors);
  skin_tone_ = face.skin_tone;
  joints_ = face.joints;
  joint_parents_ = face.joint_parents;
}

void Stage::set_hair(const Hair& hair) {
  Actors actors;
  for (const ModelPart& part : hair.parts) actors.push_back(std::make_unique<Actor>(part));
  hair_ = std::move(actors);
}

void Stage::set_outfit(const Outfit& outfit) {
  Actors actors;
  for (const ModelPart& part : outfit.parts) actors.push_back(std::make_unique<Actor>(part));
  outfit_ = std::move(actors);
}

void Stage::draw_actors(const GpuProgram& program) const {
  const GLint vertex_count = program.at("vertex_count"), surface = program.at("surface"), tone = program.at("tone");
  for (const Actors* actors : {&outfit_, &face_, &hair_}) {
    for (const auto& actor : *actors) {
      glUniform1i(vertex_count, actor->vertex_count);
      if (actor->vertex_count > 0) glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, actor->offsets);
      glUniform1i(surface, static_cast<int>(actor->surface));
      const cv::Vec3f color = actor->tone == Tone::kSkin   ? skin_tone_
                              : actor->tone == Tone::kHair ? hair_color_
                                                           : cv::Vec3f(1, 1, 1);
      glUniform3f(tone, color[2], color[1], color[0]);
      actor->texture.bind(0);
      actor->mesh.draw();
    }
  }
}

void Stage::draw(const ActorPose& pose, const StageView& view, GLuint framebuffer, cv::Size size) {
  if (!canvas_ || canvas_->size != size) {
    canvas_.reset();
    canvas_ = std::make_unique<Canvas>(size);
  }

  // กล้อง
  const float height = blend(0.335f, 1.98f, std::pow(view.zoom, 1.4f));
  const float rise = std::pow(view.zoom, 1.4f);
  const Eigen::Vector3f target(0, blend(0.292f, -0.405f, rise), blend(0.035f, 0.0f, view.zoom));
  const Eigen::Vector3f back(std::sin(view.yaw) * std::cos(view.pitch), std::sin(view.pitch),
                             std::cos(view.yaw) * std::cos(view.pitch));
  const float tangent = std::tan(kFieldOfView / 2);
  Eigen::Vector3f eye = target + back * (height / 2 / tangent);
  eye.y() = std::max(eye.y(), kFloor + 0.08f);
  constexpr float kNear = 0.05f, kFar = 60.0f;
  Eigen::Matrix4f projection = Eigen::Matrix4f::Zero();
  projection(0, 0) = -static_cast<float>(size.height) / static_cast<float>(size.width) / tangent;  // ติดลบ = กระจก
  projection(0, 2) = -view.shift;
  projection(1, 1) = 1 / tangent;
  projection(2, 2) = -(kFar + kNear) / (kFar - kNear);
  projection(2, 3) = -2 * kFar * kNear / (kFar - kNear);
  projection(3, 2) = -1;
  const Eigen::Matrix4f clip = projection * look_at(eye, (eye - target).normalized());

  scene_.render(clip, eye, size);
  const SceneLight& light = scene_.light();

  // แสงหลักมองเห็นส่วนที่อยู่ในภาพพอดี เงาจึงละเอียดเมื่อซูมหน้า
  const float reach = blend(0.30f, 1.30f, rise);
  const Eigen::Vector3f lit(0, blend(0.24f, -0.42f, rise), 0);
  Eigen::Matrix4f light_projection = Eigen::Matrix4f::Identity();
  light_projection.diagonal() = Eigen::Vector4f(1 / reach, 1 / reach, -1 / 2.5f, 1);
  const Eigen::Matrix4f light_clip = light_projection * look_at(lit, light.key_direction);

  const std::vector<JointTransform<float>> transforms = joint_transforms<float>(joints_, pose.rotations, joint_parents_);
  Eigen::Matrix<float, 16, kJointCount> joints;
  for (int j = 0; j < kJointCount; ++j) {
    Eigen::Matrix4f matrix = Eigen::Matrix4f::Identity();
    matrix.topRows<3>() = transforms[static_cast<std::size_t>(j)];
    joints.col(j) = Eigen::Map<const Eigen::Matrix<float, 16, 1>>(matrix.data());
  }
  std::vector<GLint> channels;
  std::vector<float> amounts;
  for (std::size_t c = 0; c < pose.expression.size(); ++c) {
    if (std::abs(pose.expression[c]) < 1e-3f) continue;
    channels.push_back(static_cast<GLint>(c));
    amounts.push_back(pose.expression[c]);
  }
  const auto use = [&](const GpuProgram& program) {
    program.use();
    glUniformMatrix4fv(program.at("joints"), kJointCount, GL_FALSE, joints.data());
    glUniform1i(program.at("channel_count"), static_cast<GLint>(channels.size()));
    if (!channels.empty()) {
      glUniform1iv(program.at("channels"), static_cast<GLsizei>(channels.size()), channels.data());
      glUniform1fv(program.at("amounts"), static_cast<GLsizei>(amounts.size()), amounts.data());
    }
    set(program, "sway", pose.sway);
    set(program, "breath", pose.breath);
    set(program, "light_clip", light_clip);
  };

  glDisable(GL_BLEND);
  glEnable(GL_DEPTH_TEST);
  glDepthFunc(GL_LEQUAL);
  glBindFramebuffer(GL_FRAMEBUFFER, shadow_target_);
  glViewport(0, 0, kShadowSize, kShadowSize);
  glClear(GL_DEPTH_BUFFER_BIT);
  glEnable(GL_POLYGON_OFFSET_FILL);
  glPolygonOffset(2.0f, 3.0f);
  glEnable(GL_DEPTH_CLAMP);
  use(*shadow_);
  draw_actors(*shadow_);
  glDisable(GL_DEPTH_CLAMP);
  glDisable(GL_POLYGON_OFFSET_FILL);

  glBindFramebuffer(GL_FRAMEBUFFER, canvas_->multisampled);
  glViewport(0, 0, size.width, size.height);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  glEnable(GL_MULTISAMPLE);
  glDisable(GL_DEPTH_TEST);
  glBindVertexArray(empty_array_);
  backdrop_->use();
  scene_.background().bind(0);
  set(*backdrop_, "blur", static_cast<float>(size.height) * 0.013f * std::pow(std::max(0.0f, 1 - 1.35f * view.zoom), 1.5f));
  glDrawArrays(GL_TRIANGLES, 0, 3);

  shadow_map_->bind(1);
  scene_.environment().bind(2);
  const auto use_light = [&](const GpuProgram& program) {
    set(program, "clip", clip);
    set(program, "light_clip", light_clip);
    set(program, "key_direction", light.key_direction);
    set(program, "key_color", light.key_color);
    set(program, "rim_direction", light.rim_direction);
    set(program, "rim_color", light.rim_color);
  };
  if (view.zoom > 0.35f) {
    glEnable(GL_BLEND);
    glBlendFunc(GL_ZERO, GL_SRC_COLOR);
    floor_->use();
    use_light(*floor_);
    set(*floor_, "level", kFloor);
    set(*floor_, "shadow_softness", 0.010f);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glDisable(GL_BLEND);
  }

  glEnable(GL_DEPTH_TEST);
  glFrontFace(GL_CW);  // ภาพกระจกสลับทิศของสามเหลี่ยม
  use(*actor_);
  use_light(*actor_);
  set(*actor_, "eye", eye);
  set(*actor_, "shadow_softness", 0.0035f / reach);
  Eigen::Matrix4f head = Eigen::Matrix4f::Identity();
  head.topRows<3>() = transforms[kHead];
  head.topRightCorner<3, 1>() += pose.sway;
  set(*actor_, "head_inverse", Eigen::Matrix4f(head.inverse()));
  const Eigen::Matrix<float, 3, 2> eyes = joints_.rightCols<2>();
  glUniform3fv(actor_->at("eye_centers"), 2, eyes.data());
  set(*actor_, "mouth_depth", joints_(2, kLeftEye) + 0.022f);
  draw_actors(*actor_);
  glFrontFace(GL_CCW);
  glDisable(GL_DEPTH_TEST);

  glBlitNamedFramebuffer(canvas_->multisampled, canvas_->resolved, 0, 0, size.width, size.height, 0, 0, size.width,
                         size.height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
  glBindVertexArray(empty_array_);
  canvas_->glow_target.bind();
  glow_->use();
  canvas_->color.bind(0);
  set(*glow_, "exposure", light.exposure);
  glDrawArrays(GL_TRIANGLES, 0, 3);
  glGenerateTextureMipmap(canvas_->glow.id());

  glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
  glViewport(0, 0, size.width, size.height);
  finish_->use();
  canvas_->color.bind(0);
  canvas_->glow.bind(1);
  set(*finish_, "exposure", light.exposure);
  glDrawArrays(GL_TRIANGLES, 0, 3);
}

}  // namespace cloneface
