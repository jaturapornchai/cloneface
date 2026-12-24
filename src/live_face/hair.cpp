#include "live_face/hair.h"

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "build_head/render.h"
#include "live_face/noise.h"
#include "live_face/outfit.h"

namespace cloneface {
namespace {

using Eigen::Vector3f;

enum class Cut { kSpiky, kBob, kLong, kPonytail, kMohawk, kNone };

struct HairStyle {
  const wchar_t* name;
  Cut cut;
  float spacing;  // ระยะห่างระหว่างช่อผม
  float width;    // ครึ่งความกว้างของช่อ
};

constexpr std::array<HairStyle, 6> kStyles = {{
    {L"สั้นตั้ง", Cut::kSpiky, 0.0074f, 0.0056f},
    {L"บ๊อบ", Cut::kBob, 0.0064f, 0.0062f},
    {L"ยาวลอน", Cut::kLong, 0.0064f, 0.0062f},
    {L"หางม้า", Cut::kPonytail, 0.0070f, 0.0068f},
    {L"โมฮอว์ก", Cut::kMohawk, 0.0070f, 0.0075f},
    {L"ไม่มีผม", Cut::kNone, 0, 0},
}};

const Vector3f kEyesInModel(0, 0.3031f, 0.0989f);  // กึ่งกลางระหว่างตาของโมเดลกลาง
const Vector3f kTie(0, 0.352f, -0.082f);           // จุดรัดหางม้า

// สูงกว่าแนวไรผมเท่าไร ติดลบคือผิวที่ไม่มีผม
float above_hairline(const Vector3f& p) {
  constexpr std::array<std::array<float, 2>, 8> kLine = {{{-0.10f, 0.222f}, {-0.05f, 0.232f}, {-0.015f, 0.262f}, {0.0f, 0.312f},
                                                           {0.040f, 0.312f}, {0.062f, 0.327f}, {0.090f, 0.353f}, {0.125f, 0.366f}}};
  if (p.z() <= kLine.front()[0]) return p.y() - kLine.front()[1];
  for (std::size_t i = 1; i < kLine.size(); ++i) {
    if (p.z() > kLine[i][0]) continue;
    const float t = (p.z() - kLine[i - 1][0]) / (kLine[i][0] - kLine[i - 1][0]);
    return p.y() - (kLine[i - 1][1] + t * (kLine[i][1] - kLine[i - 1][1]));
  }
  return p.y() - kLine.back()[1];
}

bool on_ear_tip(const Vector3f& p) { return std::abs(p.x()) > 0.084f && p.y() > 0.29f; }

class Barber {
 public:
  Barber(const HairStyle& style, const Face& face)
      : style_(style),
        skin_(face.parts.at(0)),
        shift_(kEyesInModel - 0.5f * (face.joints.col(kLeftEye) + face.joints.col(kRightEye))) {
    for (Eigen::Index v = 0; v < skin_.positions.rows(); ++v) {
      const Eigen::Vector2f& uv = skin_.uvs[static_cast<std::size_t>(v)];
      if (uv.x() > 0.86f && uv.y() < 0.10f) continue;  // ในปาก
      // ปลายหูแหลมโผล่พ้นผม ผมไม่ต้องพาดอ้อม
      if (skin_.positions(v, 1) > 0.10f && std::abs(skin_.positions(v, 0)) < 0.090f) outside_.push_back(static_cast<int>(v));
    }
  }

  std::vector<ModelPart> work() {
    std::vector<ModelPart> parts;
    parts.push_back(cap());
    const std::vector<Vector3f> roots = choose_roots();
    std::vector<std::vector<Vector3f>> spines(roots.size());
    std::vector<float> widths(roots.size());
    cv::parallel_for_({0, static_cast<int>(roots.size())}, [&](const cv::Range& range) {
      for (int i = range.start; i < range.end; ++i) {
        const auto index = static_cast<std::size_t>(i);
        spines[index] = grow(roots[index], static_cast<std::uint32_t>(i));
        widths[index] = style_.width * (0.8f + 0.5f * random_at(static_cast<std::uint32_t>(i) + 5000));
      }
    });
    for (std::size_t i = 0; i < spines.size(); ++i) add_lock(spines[i], widths[i], static_cast<std::uint32_t>(i));
    if (style_.cut == Cut::kPonytail) add_tail();
    parts.push_back(finish());
    if (style_.cut == Cut::kPonytail) parts.push_back(band());
    return parts;
  }

 private:
  Vector3f row(const Points& points, int v) const { return points.row(v).transpose(); }

  float part_line() const { return style_.cut == Cut::kBob ? 0.020f : 0.0f; }

  int nearest(const Vector3f& p) const {
    int best = outside_.front();
    float distance = 1e9f;
    for (const int v : outside_) {
      const float d = (skin_.positions.row(v).transpose() - p).squaredNorm();
      if (d < distance) {
        distance = d;
        best = v;
      }
    }
    return best;
  }

  // หนังศีรษะสีผม เก็บความหนาแน่นของตอผมไว้ใน uv.x (2 ขึ้นไป) ให้ตัววาดเจาะเป็นไรผม
  ModelPart cap() const {
    ModelPart part;
    part.positions.resize(skin_.positions.rows(), 3);
    part.normals = skin_.normals;
    part.weights = skin_.weights;
    part.tints = Points::Constant(skin_.positions.rows(), 3, 0.55f);
    std::vector<float> height(skin_.uvs.size());
    for (Eigen::Index v = 0; v < skin_.positions.rows(); ++v) {
      const Vector3f p = skin_.positions.row(v).transpose();
      height[static_cast<std::size_t>(v)] = on_ear_tip(p) ? -1.0f : above_hairline(p + shift_);
      part.positions.row(v) = skin_.positions.row(v) + 0.0009f * skin_.normals.row(v);
      part.uvs.emplace_back(2 + 0.99f * smooth(-0.005f, 0.006f, height[static_cast<std::size_t>(v)]), 0.1f);
    }
    for (std::size_t t = 0; t < skin_.triangles.size(); t += 3) {
      const std::uint32_t* v = &skin_.triangles[t];
      if (std::min({height[v[0]], height[v[1]], height[v[2]]}) > -0.012f) part.triangles.insert(part.triangles.end(), v, v + 3);
    }
    dress(part);
    return part;
  }

  std::vector<Vector3f> choose_roots() const {
    // จุดของหัวห่างเกินไป จึงสุ่มเพิ่มบนสามเหลี่ยมด้วย
    std::vector<Vector3f> points;
    std::vector<int> candidates;
    const auto consider = [&](const Vector3f& root) {
      const Vector3f p = root + shift_;
      if (above_hairline(p) < 0.002f || on_ear_tip(p)) return;
      if (style_.cut == Cut::kMohawk && std::abs(p.x()) > 0.013f) return;
      candidates.push_back(static_cast<int>(points.size()));
      points.push_back(root);
    };
    for (std::size_t t = 0; t < skin_.triangles.size(); t += 3) {
      const auto corner = [&](std::size_t k) { return row(skin_.positions, static_cast<int>(skin_.triangles[t + k])); };
      const Vector3f a = corner(0), b = corner(1), c = corner(2);
      const auto seed = static_cast<std::uint32_t>(t);
      for (std::uint32_t k = 0; k < 3; ++k) {
        float u = random_at(seed * 2 + k * 7919 + 11), v = random_at(seed * 2 + k * 7919 + 12);
        if (u + v > 1) u = 1 - u, v = 1 - v;
        consider(a + u * (b - a) + v * (c - a));
      }
    }
    // สลับลำดับแบบคงที่ แล้วเก็บเฉพาะจุดที่ห่างจากจุดก่อนหน้าพอ
    std::sort(candidates.begin(), candidates.end(), [](int a, int b) {
      return std::pair(random_at(static_cast<std::uint32_t>(a)), a) < std::pair(random_at(static_cast<std::uint32_t>(b)), b);
    });
    std::vector<Vector3f> roots;
    for (const int v : candidates) {
      const Vector3f& p = points[static_cast<std::size_t>(v)];
      // รอบแสกผมต้องถี่กว่า ไม่ให้เห็นหนังศีรษะเป็นแถบ
      const bool parted = style_.cut == Cut::kLong || style_.cut == Cut::kBob;
      const float spacing = style_.spacing * (parted && p.y() + shift_.y() > 0.36f && std::abs(p.x() - part_line()) < 0.016f ? 0.55f : 1.0f);
      const bool clear = std::all_of(roots.begin(), roots.end(), [&](const Vector3f& other) { return (other - p).norm() >= spacing; });
      if (clear) roots.push_back(p);
    }
    return roots;
  }

  std::vector<Vector3f> grow(const Vector3f& root, std::uint32_t seed) const {
    constexpr int kSteps = 18;
    const Vector3f q = root + shift_;
    const Vector3f normal = row(skin_.normals, nearest(root));
    const auto chance = [seed](std::uint32_t n) { return random_at(seed * 16 + n + 77); };
    const float side = q.x() - part_line() + 0.006f * (chance(9) - 0.5f) > 0 ? 1.0f : -1.0f;
    const float front = smooth(0.045f, 0.095f, q.z());
    const float top = smooth(0.335f, 0.385f, q.y());

    bool fringe = false;
    float length = 0.05f, lift = 0.2f, gravity = 0.1f, curl = 0;
    Vector3f flow;
    const Vector3f crown(0, 0.40f, -0.015f);
    switch (style_.cut) {
      case Cut::kSpiky:
        flow = (q - crown).normalized() + Vector3f(0.25f * side, 0.15f, 0.55f * front);
        length = 0.017f + 0.024f * top + 0.008f * front + 0.013f * chance(1);
        lift = 0.10f + 0.45f * top + 0.25f * front;
        gravity = 3.0f * (1 - top);
        break;
      case Cut::kBob: {
        const Vector3f part(part_line(), 0.40f, std::clamp(q.z(), -0.02f, 0.10f));
        flow = q - part + Vector3f(0.010f * (chance(8) - 0.5f), 0, 0);
        // ผมหน้าปัดข้างเหนือคิ้ว ให้เห็นคิ้วขยับ
        fringe = front > 0.55f && std::abs(q.x()) < 0.052f;
        if (fringe) flow = Vector3f(0.8f * side, -0.55f, 0.15f);
        length = fringe ? 0.054f + 0.016f * chance(1) : (q.y() - 0.190f) * 1.10f + 0.055f * top + 0.012f * chance(1);
        lift = 0.12f;
        gravity = 14.0f;
        curl = fringe ? 0 : -0.35f;  // ปลายงุ้มเข้า
        break;
      }
      case Cut::kLong: {
        const Vector3f part(part_line(), 0.40f, std::clamp(q.z(), -0.02f, 0.11f));
        flow = q - part + Vector3f(0.02f * side, 0, 0);
        length = (q.y() - 0.02f - 0.125f * smooth(0.0f, -0.05f, q.z())) * 1.08f + 0.05f * top + 0.05f * chance(1);
        lift = 0.14f;
        gravity = 14.0f;
        curl = 1;
        break;
      }
      case Cut::kPonytail:
        flow = kTie - q;
        length = (kTie - q).norm() * 1.18f;
        lift = 0.05f;
        gravity = 0;
        break;
      default:
        flow = Vector3f(0.10f * (chance(2) - 0.5f), 0.3f, -0.25f + 0.55f * front);
        length = 0.060f + 0.022f * chance(1);
        lift = 1.5f;
        gravity = 0;
    }
    if (gravity > 10) flow.x() = side * std::max(0.010f, std::abs(flow.x()));  // แต่ละช่อลงข้างเดียวตลอด
    flow = (flow - flow.dot(normal) * normal).normalized();
    Vector3f direction = (flow + lift * normal + 0.18f * Vector3f(chance(3) - 0.5f, chance(4) - 0.5f, chance(5) - 0.5f)).normalized();

    const float layer = 0.0035f + 0.0085f * chance(6);  // ช่อผมซ้อนกันหลายชั้น
    std::vector<Vector3f> spine{root - 0.002f * normal};
    Vector3f p = root;
    const float phase = 6.28f * chance(7);
    for (int s = 1; s <= kSteps; ++s) {
      const float t = static_cast<float>(s) / kSteps;
      // ช่วงโคนสั้นกว่าช่วงปลาย ผมจึงโผล่พ้นหนังศีรษะทันที
      const auto reached = [&](int n) { return length * std::pow(static_cast<float>(n) / kSteps, 1.4f); };
      const float step = reached(s) - reached(s - 1);
      if (style_.cut == Cut::kPonytail) direction = (0.6f * direction + 0.4f * (kTie - shift_ - p).normalized()).normalized();
      direction += gravity * step * Vector3f(0, -1, 0);
      const Vector3f here = p + shift_;
      if (gravity > 10 && !fringe && here.y() < 0.345f && here.z() > 0.045f) direction += Vector3f(0, 0, -0.42f);  // ไม่บังหน้า
      if (curl < 0 && t > 0.7f) direction += Vector3f(-0.12f * side, 0, -curl * (here.z() < 0 ? 0.3f : -0.1f));
      direction.normalize();
      p += step * direction;
      // เปิดตาไว้เสมอ เพราะสายตาคือส่วนที่บอกอารมณ์มากที่สุด
      const float open = smooth(0.365f, 0.325f, p.y() + shift_.y()) * smooth(0.02f, 0.06f, p.z() + shift_.z());
      if (gravity > 10 && !fringe) p.x() += side * open * std::max(0.0f, 0.066f - std::abs(p.x()));
      if (curl > 0) {
        const float wave = 0.0042f * smooth(0.25f, 0.6f, t);
        p += wave * Vector3f(std::cos(phase + 15 * t), 0, std::sin(phase + 15 * t));
      }
      for (int again = 0; again < 2; ++again) {
        const int v = nearest(p);
        const Vector3f out = row(skin_.normals, v);
        const Vector3f away = p - row(skin_.positions, v);
        const float depth = layer * std::min(1.0f, reached(s) / 0.010f) - out.dot(away);
        if (away.norm() > 0.05f) continue;
        // ผมยาวแนบหนังศีรษะจนพ้นช่วงกว้างสุดของหัว แล้วค่อยห้อยตรง
        const bool hugging = gravity > 10 && here.y() > 0.265f;
        if (depth > 0 || hugging) p += (depth > 0 ? 1.0f : 0.6f) * depth * out;
      }
      if (p.y() < 0.17f) {
        const float depth = 0.026f + layer - body_distance(p);
        if (depth > 0) {
          constexpr float kStep = 0.002f;
          Vector3f out;
          for (int axis = 0; axis < 3; ++axis) out[axis] = body_distance(p + kStep * Vector3f::Unit(axis)) - body_distance(p - kStep * Vector3f::Unit(axis));
          p += depth * out.normalized();
          // ผมที่ตกถึงไหล่แยกลงหน้าอกหรือหลัง ไม่กองบนบ่า
          direction += Vector3f(-0.25f * side, -0.20f, here.z() > -0.012f ? 0.55f : -0.55f);
        }
      }
      direction = (0.75f * direction + 0.25f * (p - spine.back()).normalized()).normalized();
      spine.push_back(p);
    }
    return spine;
  }

  void add_lock(const std::vector<Vector3f>& spine, float width, std::uint32_t seed) {
    constexpr int kSides = 10;
    const float shade = 0.82f + 0.30f * random_at(seed + 900);
    const bool long_hair = style_.cut == Cut::kLong || style_.cut == Cut::kBob;
    const auto count = static_cast<int>(spine.size());
    Vector3f across = Vector3f::Zero();
    for (int s = 0; s < count; ++s) {
      const auto index = static_cast<std::size_t>(s);
      const float t = static_cast<float>(s) / static_cast<float>(count - 1);
      const Vector3f tangent = (spine[std::min(index + 1, spine.size() - 1)] - spine[index == 0 ? 0 : index - 1]).normalized();
      const Vector3f out = spine[index].y() + shift_.y() > 0.24f ? row(skin_.normals, nearest(spine[index]))
                                                                  : Vector3f(spine[index].x(), 0, spine[index].z() + 0.02f).normalized();
      Vector3f next = tangent.cross(out);
      next = next.norm() > 0.05f ? next.normalized() : Vector3f(tangent.cross(Vector3f::UnitZ()).normalized());
      if (s > 0 && next.dot(across) < 0) next = -next;
      across = s > 0 ? Vector3f((0.6f * across + 0.4f * next).normalized()) : next;
      const Vector3f up = across.cross(tangent).normalized();
      const float taper = style_.cut == Cut::kPonytail ? 1.0f - 0.45f * t
                                                       : std::pow(std::max(0.0f, 1 - std::pow(t, long_hair ? 4.0f : 1.7f)), 0.8f);
      const float w = width * (0.55f + 0.45f * smooth(0, 0.2f, t)) * std::max(taper, 0.03f);
      const auto ring = static_cast<std::uint32_t>(positions_.size());
      for (int k = 0; k <= kSides; ++k) {
        const float angle = 6.2831853f * static_cast<float>(k) / kSides;
        const float groove = 1 + 0.10f * std::cos(5 * angle + static_cast<float>(seed % 7));
        const Vector3f offset = w * groove * (std::cos(angle) * across + (long_hair ? 0.34f : 0.42f) * std::sin(angle) * up);
        positions_.push_back(spine[index] + offset);
        uvs_.emplace_back(static_cast<float>(k) / kSides * 0.35f + random_at(seed + 300) * 0.65f, t);
        tints_.push_back(shade * (0.42f + 0.58f * smooth(0, 0.35f, t)) * (0.80f + 0.20f * std::sin(angle) * (up.dot(out) > 0 ? 1.0f : -1.0f)));
        if (s + 1 == count || k == kSides) continue;
        const std::uint32_t a = ring + static_cast<std::uint32_t>(k), b = a + kSides + 1;
        triangles_.insert(triangles_.end(), {a, a + 1, b, a + 1, b + 1, b});
      }
    }
  }

  void add_tail() {
    constexpr int kLocks = 46, kSteps = 22;
    const Vector3f tie = kTie - shift_;
    for (int i = 0; i < kLocks; ++i) {
      const auto seed = static_cast<std::uint32_t>(i) + 4000;
      const float angle = 6.2831853f * random_at(seed), spread = std::sqrt(random_at(seed + 100));
      const float length = 0.27f + 0.06f * random_at(seed + 200);
      std::vector<Vector3f> spine;
      for (int s = 0; s <= kSteps; ++s) {
        const float t = static_cast<float>(s) / kSteps;
        const Vector3f center = tie + Vector3f(0, 0.030f * std::sin(t * 3.0f) - length * std::pow(t, 1.35f), -0.012f - 0.075f * std::sin(std::min(1.0f, t * 1.5f) * 1.5f));
        const float radius = spread * (0.008f + 0.026f * std::sin(std::min(1.0f, 0.12f + t) * 2.6f));
        const float swirl = angle + 0.7f * std::sin(5 * t + 6 * random_at(seed + 400));
        spine.push_back(center + radius * Vector3f(std::cos(swirl), 0.1f, std::sin(swirl)));
      }
      add_lock(spine, 0.0085f, seed);
    }
  }

  ModelPart finish() const {
    ModelPart part;
    const auto count = static_cast<Eigen::Index>(positions_.size());
    part.positions.resize(count, 3);
    part.tints.resize(count, 3);
    part.weights = JointWeights::Zero(count, kJointCount);
    for (Eigen::Index v = 0; v < count; ++v) {
      const Vector3f& p = positions_[static_cast<std::size_t>(v)];
      part.positions.row(v) = p.transpose();
      part.tints.row(v).setConstant(tints_[static_cast<std::size_t>(v)]);
      part.weights(v, kHead) = smooth(0.0f, 0.20f, p.y());  // ปลายผมยาวพาดอยู่กับไหล่
    }
    part.uvs = uvs_;
    part.triangles = triangles_;
    part.normals = vertex_normals(part.positions, {triangles_.begin(), triangles_.end()});
    dress(part);
    return part;
  }

  ModelPart band() const {
    constexpr int kAround = 24, kSides = 10;
    ModelPart part;
    const auto count = static_cast<Eigen::Index>(kAround * kSides);
    part.positions.resize(count, 3);
    part.normals.resize(count, 3);
    part.tints = Points::Ones(count, 3);
    part.weights = JointWeights::Zero(count, kJointCount);
    part.weights.col(kHead).setOnes();
    part.uvs.assign(static_cast<std::size_t>(count), Eigen::Vector2f(0.5f, 0.5f));
    const Vector3f axis = Vector3f(0, 0.35f, -1).normalized(), x = Vector3f::UnitX(), y = axis.cross(x);
    for (int i = 0; i < kAround; ++i) {
      const float a = 6.2831853f * static_cast<float>(i) / kAround;
      const Vector3f out = std::cos(a) * x + std::sin(a) * y;
      for (int k = 0; k < kSides; ++k) {
        const float b = 6.2831853f * static_cast<float>(k) / kSides;
        const Vector3f normal = std::cos(b) * out + std::sin(b) * axis;
        const Eigen::Index v = i * kSides + k;
        part.positions.row(v) = (kTie - shift_ + 0.012f * axis + 0.0195f * out + 0.0065f * normal).transpose();
        part.normals.row(v) = normal.transpose();
        const auto at = [](int ring, int side) { return static_cast<std::uint32_t>((ring % kAround) * kSides + side % kSides); };
        part.triangles.insert(part.triangles.end(), {at(i, k), at(i + 1, k), at(i, k + 1), at(i, k + 1), at(i + 1, k), at(i + 1, k + 1)});
      }
    }
    part.name = "hair_band";
    part.texture = cv::Mat(1, 1, CV_8UC3, cv::Scalar(60, 60, 205));
    part.surface = Surface::kCloth;
    return part;
  }

  static void dress(ModelPart& part) {
    static const cv::Mat strands = [] {
      cv::Mat3b image(256, 512);
      image.forEach([](cv::Vec3b& pixel, const int* at) {
        const float u = static_cast<float>(at[1]), v = static_cast<float>(at[0]) / 256;
        const float value = 0.86f + 0.16f * noise({u * 0.23f, v * 2.0f, 1}) + 0.12f * noise({u * 0.71f, v * 3.0f, 2});
        pixel = cv::Vec3b::all(cv::saturate_cast<uchar>(255 * value));
      });
      return cv::Mat(image);
    }();
    part.name = "hair";
    part.texture = strands;
    part.surface = Surface::kHair;
    part.tone = Tone::kHair;
  }

  const HairStyle& style_;
  const ModelPart& skin_;
  Vector3f shift_;  // จากพิกัดของหน้านี้ไปพิกัดโมเดลกลาง
  std::vector<int> outside_;
  std::vector<Vector3f> positions_;
  std::vector<Eigen::Vector2f> uvs_;
  std::vector<float> tints_;
  std::vector<std::uint32_t> triangles_;
};

}  // namespace

std::size_t hair_count() { return kStyles.size(); }

Hair build_hair(std::size_t index, const Face& face) {
  const HairStyle& style = kStyles.at(index);
  Hair hair;
  hair.name = style.name;
  if (style.cut != Cut::kNone) hair.parts = Barber(style, face).work();
  return hair;
}

const std::vector<HairColor>& hair_colors() {
  static const std::vector<HairColor> colors = {
      {L"ดำ", {0.050f, 0.045f, 0.045f}},   {L"น้ำตาล", {0.09f, 0.17f, 0.32f}}, {L"ทอง", {0.34f, 0.62f, 0.88f}},
      {L"แดงส้ม", {0.09f, 0.22f, 0.74f}}, {L"เงิน", {0.82f, 0.78f, 0.76f}},     {L"ชมพู", {0.66f, 0.46f, 0.94f}},
      {L"น้ำเงิน", {0.72f, 0.34f, 0.12f}},  {L"เขียว", {0.34f, 0.62f, 0.18f}},
  };
  return colors;
}

}  // namespace cloneface
