#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "build_head/head_mesh.h"
#include "build_head/render.h"
#include "live_face/face.h"
#include "live_face/noise.h"

namespace cloneface {
namespace {

constexpr int kSkinSize = 2048;
constexpr int kEyeSize = 1024;

struct FaceStyle {
  const wchar_t* name;
  // รูปทรง 1 = เท่าโมเดลกลาง
  float eyes, nose, jaw, chin, lips, cranium, brow_ridge, ear_tips;
  // สี BGR 0-1
  cv::Vec3f skin, blush, lips_color, brow_color, iris, iris_edge;
  float iris_size;
  // คิ้วในผัง uv: หนา, เอียง (บวก = หางคิ้วสูง), ความเข้ม
  float brow_width, brow_tilt, brow_strength;
  float lashes;     // ความยาวเป็นเมตร
  float eyeshadow, stubble, freckles;
  bool tusks, marks;
};

const std::array<FaceStyle, 4> kStyles = {{
    {L"นที", 1.20f, 0.92f, 0.95f, 1.0f, 1.0f, 1.03f, 0.0f, 0.0f,
     {0.50f, 0.64f, 0.86f}, {0.36f, 0.40f, 0.80f}, {0.42f, 0.45f, 0.74f}, {0.07f, 0.09f, 0.13f},
     {0.10f, 0.26f, 0.46f}, {0.03f, 0.07f, 0.15f}, 0.150f, 0.0125f, 0.006f, 0.95f, 0.0035f, 0.12f, 0.30f, 0.0f, false, false},
    {L"มะลิ", 1.36f, 0.76f, 0.86f, 0.90f, 1.10f, 1.05f, 0.0f, 0.0f,
     {0.66f, 0.76f, 0.95f}, {0.48f, 0.46f, 0.94f}, {0.40f, 0.34f, 0.84f}, {0.12f, 0.17f, 0.28f},
     {0.30f, 0.56f, 0.30f}, {0.08f, 0.20f, 0.08f}, 0.170f, 0.0075f, 0.004f, 0.80f, 0.0085f, 0.35f, 0.0f, 0.25f, false, false},
    {L"เอลฟ์", 1.30f, 0.82f, 0.83f, 0.95f, 1.0f, 1.02f, 0.0f, 1.0f,
     {0.70f, 0.75f, 0.86f}, {0.72f, 0.58f, 0.88f}, {0.56f, 0.44f, 0.74f}, {0.52f, 0.56f, 0.62f},
     {0.80f, 0.36f, 0.52f}, {0.34f, 0.08f, 0.18f}, 0.165f, 0.0070f, 0.014f, 0.85f, 0.0070f, 0.45f, 0.0f, 0.0f, false, true},
    {L"ยักษ์เขียว", 1.10f, 1.18f, 1.16f, 1.12f, 1.12f, 1.0f, 1.0f, 0.45f,
     {0.30f, 0.60f, 0.44f}, {0.24f, 0.44f, 0.46f}, {0.24f, 0.38f, 0.40f}, {0.05f, 0.08f, 0.07f},
     {0.10f, 0.66f, 0.92f}, {0.02f, 0.22f, 0.50f}, 0.135f, 0.0170f, 0.010f, 1.0f, 0.0f, 0.30f, 0.0f, 0.30f, true, false},
}};

float bump(const Eigen::Vector3f& p, const Eigen::Vector3f& center, float radius) {
  return std::exp(-(p - center).squaredNorm() / (radius * radius));
}

cv::Vec3f mix(const cv::Vec3f& a, const cv::Vec3f& b, float t) { return a + (b - a) * std::clamp(t, 0.0f, 1.0f); }

// บิดพื้นที่ทั้งหัวให้เป็นรูปหน้าตามแบบ ใช้กับตำแหน่งหลังขยับสีหน้าด้วย จึงได้สีหน้าที่เข้ากับรูปหน้าใหม่
class Sculptor {
 public:
  Sculptor(const FaceStyle& style, const Points& joints)
      : style_(style), left_(joints.row(kLeftEye).transpose()), right_(joints.row(kRightEye).transpose()) {}

  Eigen::Vector3f operator()(const Eigen::Vector3f& p) const {
    const float face = smooth(0.17f, 0.21f, p.y());  // คอและไหล่คงเดิม ให้เข้ากับเสื้อทุกตัว
    Eigen::Vector3f moved = Eigen::Vector3f::Zero();
    // ตาขยายเท่ากันทุกทิศในรัศมีเปลือกตา ลูกตาจึงยังกลมและหมุนได้
    for (const Eigen::Vector3f& eye : {left_, right_}) {
      const float near = 1 - smooth(0.0185f, 0.046f, (p - eye).norm());
      moved += near * (style_.eyes - 1) * (p - eye);
      moved.x() += near * 0.0022f * (style_.eyes - 1) / 0.3f * (eye.x() > 0 ? 1 : -1);
      moved.z() -= near * 0.004f * (style_.eyes - 1) / 0.3f;
    }
    const Eigen::Vector3f nose(0, 0.272f, 0.118f);
    moved += bump(p, {0, 0.268f, 0.136f}, 0.026f) * (style_.nose - 1) * (p - nose);
    const float low = face * (1 - smooth(0.215f, 0.285f, p.y()));
    moved.x() += low * (style_.jaw - 1) * p.x();
    moved.y() += (style_.chin - 1) * (p.y() - 0.235f) * face * (1 - smooth(0.19f, 0.235f, p.y())) *
                 smooth(0.04f, 0.09f, p.z());
    const Eigen::Vector3f mouth(0, 0.2325f, 0.122f);
    moved += bump(p, mouth, 0.022f) * (style_.lips - 1) * (p - mouth);
    const Eigen::Vector3f skull(0, 0.32f, 0.02f);
    moved += smooth(0.30f, 0.37f, p.y()) * (style_.cranium - 1) * (p - skull);
    const float ridge = std::exp(-std::pow((p.y() - 0.323f) / 0.009f, 2.0f)) * smooth(0.085f, 0.11f, p.z());
    moved.z() += 0.006f * style_.brow_ridge * ridge;
    return p + moved;
  }

 private:
  const FaceStyle& style_;
  Eigen::Vector3f left_, right_;
};

cv::Mat eye_texture(const FaceStyle& style) {
  cv::Mat3b image(kEyeSize, kEyeSize);
  image.forEach([&](cv::Vec3b& pixel, const int* at) {
    const float x = (at[1] + 0.5f) / kEyeSize - 0.5f, y = (at[0] + 0.5f) / kEyeSize - 0.5f;
    const float radius = std::hypot(x, y) / style.iris_size;  // 1 = ขอบม่านตา
    const float angle = std::atan2(y, x);
    const Eigen::Vector3f around(std::cos(angle), std::sin(angle), 0);
    const float fibers = 0.6f * noise(around * 26 + Eigen::Vector3f(0, 0, radius * 2.0f)) +
                         0.4f * noise(around * 60 + Eigen::Vector3f(0, 0, radius * 4.0f));
    cv::Vec3f iris = mix(style.iris, style.iris * 1.55f, smooth(0.95f, 0.45f, radius) * 0.75f + 0.35f * fibers);
    iris = mix(iris, style.iris * 0.55f, smooth(0.15f, -0.9f, y / style.iris_size) * 0.8f);  // เงาเปลือกตาบน
    iris = mix(iris, style.iris_edge, smooth(0.78f, 0.98f, radius));
    iris = mix(cv::Vec3f(0.015f, 0.012f, 0.012f), iris, smooth(0.36f, 0.43f, radius + 0.02f * fibers));
    const float vein = std::max(0.0f, noise(around * 9 + Eigen::Vector3f(0, 0, radius)) - 0.35f);
    const cv::Vec3f white = mix({0.90f, 0.91f, 0.93f}, {0.70f, 0.70f, 0.88f},
                                smooth(1.5f, 3.0f, radius) * (0.45f + vein));
    pixel = mix(iris, white, smooth(0.96f, 1.06f, radius)) * 255.0f;
  });
  return image;
}

// วาดผิวลงผัง uv โดยรู้ตำแหน่งบนหัวของทุกพิกเซล
class SkinPainter {
 public:
  explicit SkinPainter(const GnmModel& model) : positions_(kSkinSize, kSkinSize, cv::Vec3f(0, -1, 0)) {
    const Points vertices = model.vertices(model.neutral());
    const MeshPart skin = select_part(model, "skin");
    rasterize(skin, [&](cv::Point at, const std::array<int, 3>& v, const cv::Vec3f& w) {
      const Eigen::RowVector3f p = w[0] * vertices.row(v[0]) + w[1] * vertices.row(v[1]) + w[2] * vertices.row(v[2]);
      positions_(at) = {p.x(), p.y(), p.z()};
    });
    upper_lip_ = mask(model, "upper_lip", 5);
    lower_lip_ = mask(model, "lower_lip", 5);
    mouth_ = mask(model, "mouth_sock", 3);
    sockets_ = mask(model, "eye_sockets", 3);
  }

  cv::Mat paint(const FaceStyle& style) const {
    cv::Mat3b image(kSkinSize, kSkinSize);
    image.forEach([&](cv::Vec3b& pixel, const int* at) {
      const cv::Vec3f stored = positions_(at[0], at[1]);
      const Eigen::Vector3f p(stored[0], stored[1], stored[2]);
      const float u = (at[1] + 0.5f) / kSkinSize, v = (at[0] + 0.5f) / kSkinSize;
      const float side = std::abs(u - 0.5f);  // ผังซ้ายขวาสมมาตร
      const Eigen::Vector3f half(std::abs(p.x()), p.y(), p.z());

      cv::Vec3f color = style.skin * (1 + 0.035f * noise(p * 90) + 0.03f * noise(p * 420) + 0.025f * noise(p * 1500));
      const float warm = 0.34f * bump(half, {0.047f, 0.268f, 0.112f}, 0.021f) +
                         0.24f * bump(half, {0, 0.272f, 0.146f}, 0.013f) + 0.26f * bump(half, {0.083f, 0.27f, 0.01f}, 0.03f) +
                         0.22f * bump(half, {0, 0.198f, 0.125f}, 0.014f);
      color = mix(color, style.blush, warm);
      const float lid = bump(half, {0.031f, 0.310f, 0.112f}, 0.0125f);
      color = mix(color, mix(style.skin * 0.55f, style.blush * 0.7f, 0.5f), style.eyeshadow * lid);
      color = mix(color, style.skin * 0.80f, 0.35f * bump(half, {0.030f, 0.289f, 0.112f}, 0.008f));  // ใต้ตา
      if (style.freckles > 0) {
        const float spots = smooth(0.45f, 0.75f, noise(p * 620)) * bump(half, {0.028f, 0.276f, 0.125f}, 0.028f);
        color = mix(color, cv::Vec3f(style.skin[0] * 0.55f, style.skin[1] * 0.62f, style.skin[2] * 0.75f), style.freckles * 2 * spots);
      }
      if (style.stubble > 0) {
        const float beard = smooth(0.250f, 0.236f, p.y() + 0.10f * std::max(0.0f, 0.10f - p.z())) *
                            smooth(0.165f, 0.195f, p.y()) * smooth(0.02f, 0.06f, p.z());
        color = mix(color, style.brow_color, style.stubble * beard * (0.55f + 0.45f * noise(p * 2100)));
      }
      if (style.marks) {  // ลายใต้ตาและหน้าผาก
        const float line = std::abs(half.y() - 0.268f - 0.35f * (half.x() - 0.045f));
        const float stripe = smooth(0.0016f, 0.0009f, line) + smooth(0.0016f, 0.0009f, std::abs(line - 0.006f));
        const float gem = smooth(0.0050f, 0.0042f, std::abs(half.x()) * 1.7f + std::abs(half.y() - 0.336f));
        color = mix(color, {0.86f, 0.46f, 0.42f},
                    0.85f * (stripe * smooth(0.036f, 0.042f, half.x()) * smooth(0.066f, 0.058f, half.x()) + gem) *
                        smooth(0.03f, 0.05f, p.z()));
      }
      color = paint_brow(style, color, side, v);
      const float lips = std::max(upper_lip_(at[0], at[1]), lower_lip_(at[0], at[1]));
      cv::Vec3f lip = style.lips_color * (1 + 0.10f * noise({p.x() * 900, p.y() * 90, 0}));
      lip = mix(lip, style.lips_color * 0.72f, upper_lip_(at[0], at[1]) * 0.6f);
      color = mix(color, lip, 0.92f * lips);
      // ขอบตา: เส้นเข้มชิดโคนขนตาด้านบน จางลงด้านล่าง
      const float ring = std::hypot((side - 0.0736f) / 0.0215f, (v - 0.3714f) / 0.0165f);
      const float top = smooth(0.376f, 0.366f, v);
      color = mix(color, cv::Vec3f(0.05f, 0.05f, 0.07f),
                  smooth(1.32f, 1.02f, ring) * (0.15f + 0.75f * top * std::min(1.0f, 0.35f + style.lashes * 90)));
      color = mix(color, {0.45f, 0.42f, 0.70f}, sockets_(at[0], at[1]) * 0.8f);
      color = mix(color, {0.10f, 0.08f, 0.26f}, mouth_(at[0], at[1]));
      pixel = color * 255.0f;
    });
    return image;
  }

 private:
  template <typename Paint>
  static void rasterize(const MeshPart& part, const Paint& paint) {
    const auto place = [&](std::uint32_t i) {
      return cv::Point2f(part.uvs[i].x() * kSkinSize - 0.5f, part.uvs[i].y() * kSkinSize - 0.5f);
    };
    for (std::size_t t = 0; t < part.triangles.size(); t += 3) {
      const std::uint32_t* c = &part.triangles[t];
      const cv::Point2f a = place(c[0]), b = place(c[1]), d = place(c[2]);
      const double area = (b - a).cross(d - a);
      if (std::abs(area) < 1e-6) continue;
      const cv::Rect box = cv::Rect(cv::Point(cvFloor(std::min({a.x, b.x, d.x})) - 1, cvFloor(std::min({a.y, b.y, d.y})) - 1),
                                    cv::Point(cvCeil(std::max({a.x, b.x, d.x})) + 2, cvCeil(std::max({a.y, b.y, d.y})) + 2)) &
                           cv::Rect(0, 0, kSkinSize, kSkinSize);
      for (int y = box.y; y < box.br().y; ++y) {
        for (int x = box.x; x < box.br().x; ++x) {
          const cv::Point2f p(static_cast<float>(x), static_cast<float>(y));
          const cv::Vec3f w(cv::Vec3d((d - b).cross(p - b), (a - d).cross(p - d), (b - a).cross(p - a)) / area);
          if (std::min({w[0], w[1], w[2]}) < -0.15f) continue;  // เผื่อขอบกันรอยต่อ
          paint({x, y}, {part.vertices[c[0]], part.vertices[c[1]], part.vertices[c[2]]}, w);
        }
      }
    }
  }

  static cv::Mat1f mask(const GnmModel& model, const std::string& group, int blur) {
    cv::Mat1f result(kSkinSize, kSkinSize, 0.0f);
    rasterize(select_part(model, group), [&](cv::Point at, const std::array<int, 3>&, const cv::Vec3f&) { result(at) = 1; });
    cv::GaussianBlur(result, result, {}, blur);
    return result;
  }

  static cv::Vec3f paint_brow(const FaceStyle& style, const cv::Vec3f& color, float side, float v) {
    // หัวคิ้ว -> ยอด -> หาง
    const float along = (side - 0.027f) / 0.112f;
    if (along < -0.1f || along > 1.1f) return color;
    const float arch = 0.338f - 0.024f * std::sin(std::clamp(along * 0.92f + 0.12f, 0.0f, 1.0f) * 3.1416f * 0.78f) -
                       style.brow_tilt * (along - 0.35f);
    const float width = style.brow_width * (0.65f + 0.55f * smooth(0, 0.3f, along)) * smooth(1.04f, 0.45f, along);
    const float across = (v - arch) / std::max(width, 1e-4f);
    // เส้นขนเอียงไปทางหางคิ้ว
    const float slant = side + (v - arch) * 0.9f;
    const float strand = 0.6f * noise({slant * 640, (v - arch) * 60, 3}) + 0.5f * noise({slant * 1150, (v - arch) * 90, 8});
    const float body = smooth(1.05f, 0.35f, std::abs(across) + 0.35f * strand) * smooth(-0.05f, 0.10f, along + 0.04f * strand);
    return mix(color, style.brow_color * (1 + 0.35f * strand), style.brow_strength * body);
  }

  cv::Mat3f positions_;
  cv::Mat1f upper_lip_, lower_lip_, mouth_, sockets_;
};

}  // namespace

struct FaceBuilder::Data {
  Data(const GnmModel& base, const GnmModel& expression_model)
      : model(base),
        expression_names(expression_model.expression_names()),
        neutral(base.vertices(base.neutral())),
        joints(base.joints(base.neutral().identity)),
        painter(base) {
    if (expression_model.triangles() != base.triangles()) {
      throw std::invalid_argument("blendshape กับหัวใช้ mesh คนละแบบ");
    }
    for (std::size_t i = 0; i < expression_names.size(); ++i) {
      offsets.push_back(expression_model.expression_offsets(static_cast<Eigen::Index>(i)));
    }
    ears.assign(static_cast<std::size_t>(neutral.rows()), false);
    for (const int v : base.group("ears")) ears[static_cast<std::size_t>(v)] = true;
    for (const int side : {0, 1}) eyelids[static_cast<std::size_t>(side)] = eyelid_edge(side == 0);
  }

  // จุดขอบเปลือกตาบน เรียงจากหัวตาไปหางตา
  std::vector<int> eyelid_edge(bool left) const {
    std::map<std::pair<int, int>, int> uses;
    const MeshPart outside = select_part(model, "skin_exterior");
    for (std::size_t t = 0; t < outside.triangles.size(); t += 3) {
      for (std::size_t k = 0; k < 3; ++k) {
        const int a = outside.vertices[outside.triangles[t + k]], b = outside.vertices[outside.triangles[t + (k + 1) % 3]];
        ++uses[{std::min(a, b), std::max(a, b)}];
      }
    }
    const Eigen::RowVector3f eye = joints.row(left ? kLeftEye : kRightEye);
    std::vector<int> loop;
    for (const auto& [edge, count] : uses) {
      if (count != 1) continue;
      for (const int v : {edge.first, edge.second}) {
        if ((neutral.row(v) - eye).norm() < 0.022f) loop.push_back(v);
      }
    }
    std::sort(loop.begin(), loop.end());
    loop.erase(std::unique(loop.begin(), loop.end()), loop.end());
    if (loop.size() < 12) throw std::runtime_error("หาขอบเปลือกตาในโมเดลไม่เจอ");
    const auto inward = [&](int v) { return left ? neutral(v, 0) : -neutral(v, 0); };
    const auto [inner, outer] = std::minmax_element(loop.begin(), loop.end(), [&](int a, int b) { return inward(a) < inward(b); });
    const int inner_corner = *inner, outer_corner = *outer;
    std::vector<int> upper;
    for (const int v : loop) {
      const float t = (inward(v) - inward(inner_corner)) / (inward(outer_corner) - inward(inner_corner));
      if (neutral(v, 1) >= neutral(inner_corner, 1) + t * (neutral(outer_corner, 1) - neutral(inner_corner, 1)) - 1e-6f) {
        upper.push_back(v);
      }
    }
    std::sort(upper.begin(), upper.end(), [&](int a, int b) { return inward(a) < inward(b); });
    return upper;
  }

  const GnmModel& model;
  std::vector<std::string> expression_names;
  Points neutral;
  Points joints;
  std::vector<Points> offsets;
  std::vector<bool> ears;
  std::array<std::vector<int>, 2> eyelids;
  SkinPainter painter;
};

namespace {

// ผิวหลังปั้นแล้ว เรียงจุดตาม GNM
struct Sculpted {
  Points positions, normals;
  JointWeights weights;
  std::vector<Points> offsets, normal_offsets;
};

// จุดที่เกาะระหว่างจุดของ GNM สองจุด จึงขยับตามสีหน้าไปด้วยกัน
struct Attached {
  int first, second;
  float t;
  Eigen::RowVector3f position, normal;
};

ModelPart attach(const Sculpted& head, const std::vector<Attached>& points, std::vector<std::uint32_t> triangles) {
  ModelPart part;
  const auto count = static_cast<Eigen::Index>(points.size());
  part.positions.resize(count, 3);
  part.normals.resize(count, 3);
  part.weights.resize(count, kJointCount);
  part.tints = Points::Ones(count, 3);
  part.uvs.assign(points.size(), Eigen::Vector2f(0.5f, 0.5f));
  part.triangles = std::move(triangles);
  for (Eigen::Index i = 0; i < count; ++i) {
    const Attached& point = points[static_cast<std::size_t>(i)];
    part.positions.row(i) = point.position;
    part.normals.row(i) = point.normal;
    part.weights.row(i) = (1 - point.t) * head.weights.row(point.first) + point.t * head.weights.row(point.second);
  }
  for (const Points& offset : head.offsets) {
    Points& moved = part.offsets.emplace_back(count, 3);
    part.normal_offsets.push_back(Points::Zero(count, 3));
    for (Eigen::Index i = 0; i < count; ++i) {
      const Attached& point = points[static_cast<std::size_t>(i)];
      moved.row(i) = (1 - point.t) * offset.row(point.first) + point.t * offset.row(point.second);
    }
  }
  return part;
}

ModelPart pick(const Sculpted& head, const MeshPart& mesh, const std::string& name, const cv::Mat& texture, Surface surface) {
  ModelPart part;
  part.name = name;
  const auto count = static_cast<Eigen::Index>(mesh.vertices.size());
  const auto rows = [&](const Points& source) {
    Points result(count, 3);
    for (Eigen::Index i = 0; i < count; ++i) result.row(i) = source.row(mesh.vertices[static_cast<std::size_t>(i)]);
    return result;
  };
  part.positions = rows(head.positions);
  part.normals = rows(head.normals);
  part.weights.resize(count, kJointCount);
  for (Eigen::Index i = 0; i < count; ++i) part.weights.row(i) = head.weights.row(mesh.vertices[static_cast<std::size_t>(i)]);
  part.tints = Points::Ones(count, 3);
  part.uvs = mesh.uvs;
  part.triangles = mesh.triangles;
  for (std::size_t c = 0; c < head.offsets.size(); ++c) {
    part.offsets.push_back(rows(head.offsets[c]));
    part.normal_offsets.push_back(rows(head.normal_offsets[c]));
  }
  part.texture = texture;
  part.surface = surface;
  return part;
}

cv::Mat plain(const cv::Vec3f& bgr) { return cv::Mat(1, 1, CV_8UC3, cv::Scalar(bgr * 255.0f)); }

ModelPart eyelashes(const Sculpted& head, const std::vector<int>& edge, const Eigen::RowVector3f& eye, float length,
                    std::size_t closed) {
  constexpr int kLashes = 84, kSteps = 5;
  std::vector<Attached> points;
  std::vector<std::uint32_t> triangles;
  const auto corners = static_cast<float>(edge.size() - 1);
  for (int i = 0; i < kLashes; ++i) {
    const float along = 0.10f + 0.90f * (static_cast<float>(i) + 0.6f * random_at(static_cast<std::uint32_t>(i))) / kLashes;
    const float at = std::min(along * corners, corners - 1e-3f);
    const int first = edge[static_cast<std::size_t>(at)], second = edge[static_cast<std::size_t>(at) + 1];
    const float t = at - std::floor(at);
    const Eigen::RowVector3f base = (1 - t) * head.positions.row(first) + t * head.positions.row(second);
    const Eigen::RowVector3f outward = (base - eye).normalized();
    const float side = eye.x() > 0 ? 1.0f : -1.0f;
    const Eigen::RowVector3f forward = (outward + Eigen::RowVector3f(side * 1.1f * (along - 0.35f), -0.75f, 1.5f)).normalized();
    const Eigen::RowVector3f across = Eigen::RowVector3f(1, 0, 0);
    const float reach = length * (0.45f + 0.75f * std::sin(along * 2.6f)) * (0.85f + 0.3f * random_at(static_cast<std::uint32_t>(i + 99)));
    const auto start = static_cast<std::uint32_t>(points.size());
    for (int s = 0; s <= kSteps; ++s) {
      const float u = static_cast<float>(s) / kSteps;
      const Eigen::RowVector3f center = base + reach * (u * forward + 0.80f * u * u * Eigen::RowVector3f(0, 1, 0));
      const float half = 0.00026f * (1 - 0.85f * u);
      points.push_back({first, second, t, center - half * across, outward});
      points.push_back({first, second, t, center + half * across, outward});
      if (s == kSteps) break;
      const std::uint32_t k = start + static_cast<std::uint32_t>(2 * s);
      triangles.insert(triangles.end(), {k, k + 1, k + 2, k + 1, k + 3, k + 2});
    }
  }
  ModelPart part = attach(head, points, std::move(triangles));
  // หลับตาแล้วขนตาต้องพับลงมาทับรอยปิด ไม่ใช่ชี้ขึ้นเหมือนตอนลืมตา
  constexpr Eigen::Index kPerLash = 2 * (kSteps + 1);
  for (Eigen::Index i = 0; i < part.positions.rows(); ++i) {
    const float rise = part.positions(i, 1) - part.positions(i - i % kPerLash, 1);
    part.offsets[closed].row(i) += Eigen::RowVector3f(0, -0.0016f - 1.5f * rise, 0.0008f);
  }
  part.name = "lashes";
  part.texture = plain({0.03f, 0.03f, 0.04f});
  part.surface = Surface::kSkin;
  return part;
}

ModelPart tusks(const Sculpted& head, const GnmModel& model) {
  constexpr int kSides = 12, kSteps = 8;
  std::vector<Attached> points;
  std::vector<std::uint32_t> triangles;
  for (const float side : {-1.0f, 1.0f}) {
    const Eigen::RowVector3f target(side * 0.0185f, 0.2300f, 0.116f);
    int nearest = -1;
    for (const int v : model.group("lower_teeth_and_gums")) {
      if (nearest < 0 || (head.positions.row(v) - target).norm() < (head.positions.row(nearest) - target).norm()) nearest = v;
    }
    const Eigen::RowVector3f base = head.positions.row(nearest) + Eigen::RowVector3f(0, -0.004f, 0.003f);
    const auto start = static_cast<std::uint32_t>(points.size());
    for (int s = 0; s <= kSteps; ++s) {
      const float u = static_cast<float>(s) / kSteps;
      const Eigen::RowVector3f center = base + Eigen::RowVector3f(side * 0.005f * u, 0.024f * u, 0.0135f * std::sin(u * 2.2f));
      const float radius = 0.0042f * std::sqrt(1.0f - 0.97f * u * u);
      for (int k = 0; k < kSides; ++k) {
        const float angle = 6.2831853f * static_cast<float>(k) / kSides;
        const Eigen::RowVector3f out(std::cos(angle), 0, std::sin(angle));
        points.push_back({nearest, nearest, 0, center + radius * out, (out + Eigen::RowVector3f(0, 0.3f * u, 0)).normalized()});
        if (s == kSteps) continue;
        const auto a = start + static_cast<std::uint32_t>(s * kSides + k), b = start + static_cast<std::uint32_t>(s * kSides + (k + 1) % kSides);
        triangles.insert(triangles.end(), {a, a + kSides, b, b, a + kSides, b + kSides});
      }
    }
  }
  ModelPart part = attach(head, points, std::move(triangles));
  part.name = "tusks";
  part.texture = plain({0.66f, 0.82f, 0.88f});
  part.surface = Surface::kWet;
  return part;
}

}  // namespace

FaceBuilder::FaceBuilder(const GnmModel& model, const GnmModel& expressions)
    : data_(std::make_unique<Data>(model, expressions)) {}
FaceBuilder::~FaceBuilder() = default;

std::size_t FaceBuilder::count() { return kStyles.size(); }

Face FaceBuilder::build(std::size_t index) const {
  const FaceStyle& style = kStyles.at(index);
  const Data& data = *data_;
  const Sculptor sculpt(style, data.joints);
  const Eigen::Index count = data.neutral.rows();

  Points shaped = data.neutral;
  if (style.ear_tips > 0) {  // ดึงครึ่งบนของหูให้แหลมไปข้างหลัง
    for (Eigen::Index v = 0; v < count; ++v) {
      if (!data.ears[static_cast<std::size_t>(v)]) continue;
      const float up = smooth(0.268f, 0.303f, shaped(v, 1)) * smooth(0.074f, 0.088f, std::abs(shaped(v, 0)));
      const float side = shaped(v, 0) > 0 ? 1.0f : -1.0f;
      shaped.row(v) += style.ear_tips * up * up * Eigen::RowVector3f(side * 0.030f, 0.036f, -0.026f);
    }
  }
  const auto sculpt_all = [&](const Points& source) {
    Points result(count, 3);
    cv::parallel_for_({0, static_cast<int>(count)}, [&](const cv::Range& range) {
      for (int v = range.start; v < range.end; ++v) result.row(v) = sculpt(source.row(v).transpose()).transpose();
    });
    return result;
  };
  Sculpted head;
  head.positions = sculpt_all(shaped);
  head.normals = vertex_normals(head.positions, data.model.triangles());
  head.weights.resize(count, kJointCount);
  for (Eigen::Index v = 0; v < count; ++v) {
    // ไหล่อยู่กับลำตัว ให้คอหมุนโดยไม่ดันเสื้อ
    head.weights.row(v) = data.model.joint_weights(static_cast<int>(v)).transpose() * smooth(0.125f, 0.165f, data.neutral(v, 1));
  }
  for (const Points& offset : data.offsets) {
    const Points moved = sculpt_all(shaped + offset);
    head.offsets.push_back(moved - head.positions);
    head.normal_offsets.push_back(vertex_normals(moved, data.model.triangles()) - head.normals);
  }

  Face face;
  face.name = style.name;
  face.expression_names = data.expression_names;
  face.joint_parents = data.model.joint_parents();
  for (int j = 0; j < kJointCount; ++j) face.joints.col(j) = sculpt(data.joints.row(j).transpose());
  face.skin_tone = style.skin;
  const auto part = [&](const std::string& group) { return select_part(data.model, group); };
  face.parts.push_back(pick(head, part("skin"), "skin", data.painter.paint(style), Surface::kSkin));
  face.parts.push_back(pick(head, part("eye_exteriors"), "eyes", eye_texture(style), Surface::kEye));
  face.parts.push_back(pick(head, part("teeth"), "teeth", plain({0.80f, 0.89f, 0.93f}), Surface::kWet));
  face.parts.push_back(pick(head, part("gums"), "gums", plain({0.38f, 0.36f, 0.70f}), Surface::kWet));
  face.parts.push_back(pick(head, part("tongue"), "tongue", plain({0.44f, 0.42f, 0.80f}), Surface::kWet));
  // ยิ่งลึกในปากยิ่งมืด
  for (std::size_t i = 2; i < face.parts.size(); ++i) {
    ModelPart& inside = face.parts[i];
    for (Eigen::Index v = 0; v < inside.tints.rows(); ++v) {
      inside.tints.row(v).setConstant(0.22f + 0.78f * smooth(0.075f, 0.118f, inside.positions(v, 2)));
    }
  }
  if (style.lashes > 0) {
    for (const std::size_t side : {std::size_t{0}, std::size_t{1}}) {
      const auto closed = std::find(data.expression_names.begin(), data.expression_names.end(), side == 0 ? "eyes_closed_l" : "eyes_closed_r");
      if (closed == data.expression_names.end()) throw std::runtime_error("โมเดลไม่มีช่องสีหน้าหลับตา");
      face.parts.push_back(eyelashes(head, data.eyelids[side], face.joints.col(side == 0 ? kLeftEye : kRightEye).transpose(), style.lashes,
                                     static_cast<std::size_t>(closed - data.expression_names.begin())));
    }
  }
  if (style.tusks) face.parts.push_back(tusks(head, data.model));
  return face;
}

}  // namespace cloneface
