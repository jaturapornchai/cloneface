#include "live_face/critter_model.h"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <functional>
#include <opencv2/imgproc.hpp>
#include <utility>

#include "live_face/noise.h"
#include "live_face/sdf.h"

namespace cloneface {
namespace {

using Eigen::Vector2f;
using Eigen::Vector3f;
using namespace sdf;

constexpr float kPi = 3.14159265f;

Vector3f folded(const Vector3f& p) { return {std::abs(p.x()), p.y(), p.z()}; }
Vector3f bgr(float r, float g, float b) { return {b, g, r}; }
Vector3f mixed(const Vector3f& a, const Vector3f& b, float t) { return a + (b - a) * std::clamp(t, 0.0f, 1.0f); }

// ---------- ข้อต่อ ----------

// ส่วนของตัวที่ข้อต่อหนึ่งพาไป
struct Reach {
  int bone;
  Vector3f from, to;
  float radius;
};

// ข้อต่อที่ใกล้ผิวที่สุดไม่เกินสี่ข้อ soft คือช่วงที่สองข้อช่วยกันพา
Eigen::RowVector4f follow(const std::vector<Reach>& reaches, const Vector3f& p, float soft) {
  std::vector<std::pair<float, int>> near;
  for (const Reach& reach : reaches) {
    const float distance = limb(p, reach.from, reach.to, reach.radius, reach.radius);
    const auto same = std::find_if(near.begin(), near.end(), [&](const auto& item) { return item.second == reach.bone; });
    if (same == near.end()) {
      near.emplace_back(distance, reach.bone);
    } else {
      same->first = std::min(same->first, distance);
    }
  }
  std::sort(near.begin(), near.end());
  near.resize(std::min<std::size_t>(near.size(), 4));
  float total = 0;
  std::array<float, 4> share{};
  for (std::size_t i = 0; i < near.size(); ++i) {
    share[i] = std::pow(std::max(0.0f, 1 - (near[i].first - near[0].first) / soft), 2.0f);
    total += share[i];
  }
  Eigen::RowVector4f result = Eigen::RowVector4f::Zero();
  for (std::size_t i = 0; i < near.size(); ++i) {
    if (share[i] > 0) result[static_cast<Eigen::Index>(i)] = static_cast<float>(near[i].second) + share[i] / total * kLimbShare;
  }
  return result;
}

void attach(ModelPart& part, const std::vector<Reach>& reaches, float soft) {
  part.limbs.resize(part.positions.rows(), 4);
  cv::parallel_for_({0, static_cast<int>(part.positions.rows())}, [&](const cv::Range& range) {
    for (int v = range.start; v < range.end; ++v) part.limbs.row(v) = follow(reaches, part.positions.row(v).transpose(), soft);
  });
}

void attach(ModelPart& part, int bone) {
  part.limbs = LimbWeights::Zero(part.positions.rows(), 4);
  part.limbs.col(0).setConstant(static_cast<float>(bone) + kLimbShare);
}

using Paint = std::function<Vector3f(const Vector3f&)>;  // สี BGR 0-1 ที่จุดนี้

// ชิ้นผิวเรียบที่ทาสีแล้ว
ModelPart solid(const Sdf& shape, const Vector3f& low, const Vector3f& high, float cell, Surface surface, const Paint& paint) {
  ModelPart part = mesh_sdf(shape, shape, low, high, cell);
  part.surface = surface;
  for (Eigen::Index v = 0; v < part.positions.rows(); ++v) {
    const Vector3f color = paint(part.positions.row(v).transpose());
    part.tints.row(v) = part.tints.row(v).cwiseProduct(color.transpose()).eval();
  }
  return part;
}

// ---------- ขน ----------

// สะสมแถบบางหลายเส้นเป็นชิ้นเดียว ทุกเส้นมีจำนวนแถวเท่ากัน
class Ribbons {
 public:
  explicit Ribbons(int rows) : rows_(rows) {}

  struct Lock {
    std::function<Vector3f(float)> path;  // 0 ที่โคน 1 ที่ปลาย
    Vector3f side, normal;
    float width;
    bool blade = false;  // ปลายมนแบบขนปีก ไม่ใช่ปลายแหลม
    Vector3f root, tip;  // สี BGR
    Eigen::RowVector4f limbs;
  };

  void add(const Lock& lock) {
    const auto first = static_cast<std::uint32_t>(positions_.size());
    for (int r = 0; r <= rows_; ++r) {
      const float t = static_cast<float>(r) / static_cast<float>(rows_);
      const float shape = lock.blade ? std::pow(std::sin(kPi * std::clamp(0.10f + 0.90f * t, 0.0f, 0.985f)), 0.45f) : 1 - 0.92f * t * t;
      const Vector3f center = lock.path(t), across = 0.5f * lock.width * shape * lock.side;
      for (const float sign : {-1.0f, 1.0f}) {
        positions_.push_back(center + sign * across);
        normals_.push_back((lock.normal + sign * 0.35f * lock.side).normalized());
        uvs_.emplace_back(0.5f + 0.4f * sign, t);
        tints_.push_back(mixed(lock.root, lock.tip, t));
        limbs_.push_back(lock.limbs);
      }
      if (r == rows_) break;
      const std::uint32_t a = first + 2 * static_cast<std::uint32_t>(r);
      triangles_.insert(triangles_.end(), {a, a + 1, a + 2, a + 1, a + 3, a + 2});
    }
  }

  ModelPart part(Surface surface = Surface::kHair) const {
    ModelPart part;
    const auto count = static_cast<Eigen::Index>(positions_.size());
    part.positions.resize(count, 3);
    part.normals.resize(count, 3);
    part.tints.resize(count, 3);
    part.limbs.resize(count, 4);
    part.weights = JointWeights::Zero(count, kJointCount);
    for (Eigen::Index v = 0; v < count; ++v) {
      const auto at = static_cast<std::size_t>(v);
      part.positions.row(v) = positions_[at].transpose();
      part.normals.row(v) = normals_[at].transpose();
      part.tints.row(v) = tints_[at].transpose();
      part.limbs.row(v) = limbs_[at];
    }
    part.uvs = uvs_;
    part.triangles = triangles_;
    part.bundle = rows_ * 6;
    part.surface = surface;
    return part;
  }

 private:
  int rows_;
  std::vector<Vector3f> positions_, normals_, tints_;
  std::vector<Vector2f> uvs_;
  std::vector<Eigen::RowVector4f> limbs_;
  std::vector<std::uint32_t> triangles_;
};

struct Coat {
  int count;    // จำนวนเส้น
  float width;  // เมตร
  float lift;   // 0 คือขนแนบผิว 1 คือตั้งฉาก
  std::function<float(const Vector3f&)> length;  // 0 คือไม่มีขน
  std::function<Vector3f(const Vector3f&)> flow;  // ทิศที่ขนลู่ไป
  Paint paint;
  bool feathers = false;
};

// ปลูกขนทั่วผิวตามพื้นที่ เส้นเรียงสุ่ม มองไกลจึงวาดแค่ส่วนต้นได้
ModelPart grow(const ModelPart& skin, const Coat& coat) {
  std::vector<float> reached;  // พื้นที่สะสม
  const std::size_t faces = skin.triangles.size() / 3;
  reached.reserve(faces);
  float total = 0;
  const auto at = [&](std::size_t face, std::size_t corner) { return static_cast<Eigen::Index>(skin.triangles[3 * face + corner]); };
  for (std::size_t f = 0; f < faces; ++f) {
    const Vector3f a = skin.positions.row(at(f, 0)), b = skin.positions.row(at(f, 1)), c = skin.positions.row(at(f, 2));
    total += (b - a).cross(c - a).norm() / 2;
    reached.push_back(total);
  }
  Ribbons ribbons(coat.feathers ? 3 : 2);
  std::uint32_t seed = 1;
  const auto random = [&seed] { return random_at(seed++ * 2654435761u); };
  for (int i = 0; i < coat.count; ++i) {
    const auto found = std::lower_bound(reached.begin(), reached.end(), random() * total);
    const auto face = std::min(static_cast<std::size_t>(found - reached.begin()), faces - 1);
    float u = random(), v = random();
    if (u + v > 1) {
      u = 1 - u;
      v = 1 - v;
    }
    const std::array<float, 3> share = {1 - u - v, u, v};
    Vector3f p = Vector3f::Zero(), n = Vector3f::Zero();
    float shade = 0;
    for (std::size_t k = 0; k < 3; ++k) {
      p += share[k] * skin.positions.row(at(face, k)).transpose();
      n += share[k] * skin.normals.row(at(face, k)).transpose();
      shade += share[k] * skin.tints.row(at(face, k)).maxCoeff();
    }
    n.normalize();
    const float length = coat.length(p) * (0.75f + 0.5f * random());
    const Vector3f jitter(random() - 0.5f, random() - 0.5f, random() - 0.5f);
    if (length <= 0) continue;
    // ขนจับเป็นกระจุก ทิศจึงเปลี่ยนตามตำแหน่ง ไม่ใช่สุ่มทีละเส้นอย่างเดียว
    const Vector3f clump(noise(p * 70.0f), noise(p * 70.0f + Vector3f::Constant(9)), noise(p * 70.0f + Vector3f::Constant(21)));
    Vector3f along = coat.flow(p) + (coat.feathers ? 0.10f : 0.45f) * clump + (coat.feathers ? 0.10f : 0.40f) * jitter;
    along -= along.dot(n) * n;
    if (along.norm() < 1e-4f) continue;
    along.normalize();
    const float lift = coat.lift * (0.7f + 0.6f * random());
    const Vector3f color = coat.paint(p) * (0.86f + 0.26f * random()) * (0.55f + 0.45f * std::min(1.0f, shade * 1.4f));
    ribbons.add({[=](float t) { return Vector3f(p + length * (along * t * (1 - 0.35f * lift) + n * lift * (t - 0.45f * t * t) + Vector3f(0, -0.10f * t * t, 0))); },
                 n.cross(along).normalized(), (n + 0.35f * along).normalized(), coat.width, coat.feathers,
                 color * (coat.feathers ? 0.72f : 0.62f), color * 1.06f, skin.limbs.row(static_cast<Eigen::Index>(at(face, 0)))});
  }
  return ribbons.part();
}

// ---------- แมวและหมา ----------

struct Fur {
  Paint paint;
  std::function<float(const Vector3f&)> length;
  int count;
  float width, lift;
};

std::array<std::array<Vector3f, 4>, 4> four_legs(const std::array<Vector3f, 4>& front, const std::array<Vector3f, 4>& hind) {
  std::array<std::array<Vector3f, 4>, 4> legs{front, front, hind, hind};
  for (const std::size_t right : {1u, 3u}) {
    for (Vector3f& p : legs[right]) p.x() = -p.x();
  }
  return legs;
}

const Quadruped kCatJoints = {
    .pelvis = {0, 0.205f, -0.150f},
    .spine = {0, 0.212f, -0.010f},
    .neck = {0, 0.232f, 0.140f},
    .head = {0, 0.290f, 0.215f},
    .jaw = {0, 0.300f, 0.262f},
    .ear = {0.032f, 0.345f, 0.232f},
    .eye = {0.0200f, 0.3200f, 0.2748f},
    .tail = {{{0, 0.222f, -0.205f}, {0, 0.222f, -0.265f}, {0, 0.222f, -0.325f}, {0, 0.222f, -0.385f}, {0, 0.222f, -0.440f}, {0, 0.222f, -0.490f}}},
    .legs = four_legs({{{0.040f, 0.185f, 0.120f}, {0.043f, 0.122f, 0.098f}, {0.042f, 0.048f, 0.112f}, {0.042f, 0.012f, 0.132f}}},
                      {{{0.040f, 0.185f, -0.150f}, {0.047f, 0.125f, -0.100f}, {0.045f, 0.060f, -0.182f}, {0.045f, 0.012f, -0.140f}}})};

const Quadruped kDogJoints = {
    .pelvis = {0, 0.315f, -0.185f},
    .spine = {0, 0.318f, 0.000f},
    .neck = {0, 0.350f, 0.170f},
    .head = {0, 0.448f, 0.262f},
    .jaw = {0, 0.440f, 0.318f},
    .ear = {0.047f, 0.525f, 0.280f},
    .eye = {0.0315f, 0.4840f, 0.3520f},
    .tail = {{{0, 0.350f, -0.265f}, {0, 0.350f, -0.315f}, {0, 0.350f, -0.365f}, {0, 0.350f, -0.415f}, {0, 0.350f, -0.460f}, {0, 0.350f, -0.500f}}},
    .legs = four_legs({{{0.062f, 0.285f, 0.150f}, {0.066f, 0.190f, 0.112f}, {0.064f, 0.070f, 0.132f}, {0.064f, 0.018f, 0.162f}}},
                      {{{0.060f, 0.285f, -0.190f}, {0.070f, 0.195f, -0.125f}, {0.066f, 0.092f, -0.240f}, {0.066f, 0.018f, -0.190f}}})};

constexpr float kCatEye = 0.0114f, kDogEye = 0.0115f;

std::vector<Reach> reaches_of(const Quadruped& joints, float size) {
  const auto r = [size](float radius) { return radius * size; };
  std::vector<Reach> result = {{kPelvis, joints.tail[0], joints.spine, r(0.066f)},
                               {kChest, joints.spine, joints.neck, r(0.068f)},
                               {kCritterNeck, joints.neck, joints.head, r(0.044f)},
                               {kCritterHead, joints.head + r(0.030f) * Vector3f(0, 1, 0.2f), joints.jaw + Vector3f(0, r(0.012f), r(0.02f)), r(0.040f)}};
  for (int t = 0; t < 5; ++t) result.push_back({kTail + t, joints.tail[static_cast<std::size_t>(t)], joints.tail[static_cast<std::size_t>(t) + 1], r(0.011f)});
  for (const int side : {0, 1}) {
    const float sign = side == 0 ? 1.0f : -1.0f;
    const Vector3f ear(sign * joints.ear.x(), joints.ear.y(), joints.ear.z());
    result.push_back({kLeftEar + side, ear + r(0.016f) * Vector3f(0, 1, 0), ear + r(0.050f) * Vector3f(sign * 0.2f, 1, 0), r(0.014f)});
  }
  for (int leg = 0; leg < 4; ++leg) {
    const auto& at = joints.legs[static_cast<std::size_t>(leg)];
    result.push_back({kLegs + 3 * leg, at[0], at[1], r(0.024f)});
    result.push_back({kLegs + 3 * leg + 1, at[1], at[2], r(0.015f)});
    result.push_back({kLegs + 3 * leg + 2, at[2], at[3], r(0.014f)});
  }
  return result;
}

// ใบหูสามเหลี่ยมบาง ด้านหน้าเว้า q อยู่ซีกซ้าย
float ear_shape(const Vector3f& q, const Vector3f& base, const Vector3f& tip, float radius) {
  constexpr float kFlat = 0.42f;
  const auto cone = [&](Vector3f p, float grow) {
    p.z() = base.z() + (p.z() - base.z()) / kFlat;
    return kFlat * limb(p, base, tip, radius + grow, 0.0035f + 0.4f * grow);
  };
  return cut(cone(q, 0), -cone(q - Vector3f(0, -0.0015f, 0.36f * radius), -0.12f * radius), 0.003f);
}

float cat_shape(const Vector3f& p) {
  const Vector3f q = folded(p);
  const Quadruped& j = kCatJoints;
  float d = limb(q, {0, 0.200f, -0.150f}, {0, 0.196f, 0.105f}, 0.062f, 0.066f);
  d = join(d, ellipsoid(q, {0, 0.172f, -0.020f}, {0.056f, 0.050f, 0.110f}), 0.030f);
  d = join(d, ellipsoid(q, {0.034f, 0.176f, -0.150f}, {0.034f, 0.062f, 0.056f}), 0.030f);
  d = join(d, ellipsoid(q, {0.034f, 0.190f, 0.112f}, {0.030f, 0.056f, 0.042f}), 0.030f);
  d = join(d, limb(q, {0, 0.215f, 0.120f}, {0, 0.292f, 0.212f}, 0.052f, 0.040f), 0.040f);
  d = join(d, limb(q, {0, 0.217f, -0.190f}, j.tail[1], 0.020f, 0.0115f), 0.025f);
  d = std::min(d, limb(q, j.tail[1], j.tail[5], 0.0115f, 0.0090f));
  for (const std::size_t leg : {0u, 2u}) {
    const auto& at = j.legs[leg];
    const float upper = leg == 0 ? 0.025f : 0.030f;
    float part = limb(q, at[0], at[1], upper, 0.0185f);
    part = join(part, limb(q, at[1], at[2], 0.0170f, 0.0125f), 0.014f);
    part = join(part, limb(q, at[2], at[3], 0.0125f, 0.0130f), 0.010f);
    part = join(part, ellipsoid(q, at[3] + Vector3f(0, 0.0005f, 0.006f), {0.0175f, 0.0125f, 0.0215f}), 0.008f);
    d = join(d, part, 0.026f);
  }
  // หัวกลม แก้มอูม ปากสั้น
  float head = ellipsoid(q, {0, 0.3180f, 0.2400f}, {0.0480f, 0.0415f, 0.0455f});
  head = join(head, ellipsoid(q, {0.0240f, 0.3035f, 0.2560f}, {0.0240f, 0.0210f, 0.0260f}), 0.014f);
  head = join(head, limb(q, {0, 0.3200f, 0.2720f}, {0, 0.3115f, 0.2930f}, 0.0130f, 0.0070f), 0.012f);
  head = join(head, ellipsoid(q, {0.0090f, 0.3025f, 0.2880f}, {0.0130f, 0.0098f, 0.0120f}), 0.006f);
  head = join(head, ellipsoid(q, {0, 0.2930f, 0.2820f}, {0.0105f, 0.0075f, 0.0110f}), 0.005f);
  head = cut(head, -(((q - j.eye).norm()) - (kCatEye + 0.0004f)), 0.0015f);
  d = join(d, head, 0.022f);
  return join(d, ear_shape(q, {0.0300f, 0.3430f, 0.2320f}, {0.0420f, 0.3900f, 0.2300f}, 0.0215f), 0.008f);
}

float dog_shape(const Vector3f& p) {
  const Vector3f q = folded(p);
  const Quadruped& j = kDogJoints;
  float d = limb(q, {0, 0.312f, -0.185f}, {0, 0.300f, 0.130f}, 0.086f, 0.100f);
  d = join(d, ellipsoid(q, {0, 0.275f, 0.120f}, {0.078f, 0.092f, 0.085f}), 0.040f);
  d = join(d, ellipsoid(q, {0.050f, 0.275f, -0.190f}, {0.046f, 0.088f, 0.078f}), 0.045f);
  d = join(d, ellipsoid(q, {0.052f, 0.290f, 0.140f}, {0.044f, 0.080f, 0.060f}), 0.045f);
  d = join(d, limb(q, {0, 0.330f, 0.150f}, {0, 0.455f, 0.255f}, 0.084f, 0.062f), 0.060f);
  d = join(d, limb(q, {0, 0.345f, -0.245f}, j.tail[1], 0.030f, 0.020f), 0.040f);
  d = std::min(d, limb(q, j.tail[1], j.tail[5], 0.020f, 0.012f));
  for (const std::size_t leg : {0u, 2u}) {
    const auto& at = j.legs[leg];
    float part = limb(q, at[0], at[1], leg == 0 ? 0.040f : 0.048f, 0.027f);
    part = join(part, limb(q, at[1], at[2], 0.026f, 0.0185f), 0.022f);
    part = join(part, limb(q, at[2], at[3], 0.0185f, 0.0185f), 0.014f);
    part = join(part, ellipsoid(q, at[3] + Vector3f(0, 0.000f, 0.008f), {0.0250f, 0.0180f, 0.0310f}), 0.012f);
    d = join(d, part, 0.040f);
  }
  float head = ellipsoid(q, {0, 0.4830f, 0.2950f}, {0.0700f, 0.0610f, 0.0660f});
  head = join(head, ellipsoid(q, {0.0300f, 0.4630f, 0.3130f}, {0.0340f, 0.0310f, 0.0380f}), 0.022f);
  head = join(head, limb(q, {0, 0.4690f, 0.3420f}, {0, 0.4590f, 0.4030f}, 0.0300f, 0.0195f), 0.018f);
  head = join(head, ellipsoid(q, {0.0115f, 0.4520f, 0.3920f}, {0.0155f, 0.0140f, 0.0230f}), 0.008f);
  head = cut(head, -(((q - j.eye).norm()) - (kDogEye + 0.0004f)), 0.0020f);
  d = join(d, head, 0.035f);
  return join(d, ear_shape(q, {0.0450f, 0.5220f, 0.2830f}, {0.0580f, 0.5850f, 0.2850f}, 0.0270f), 0.012f);
}

// แมวส้มลายเสือ ปาก อก ท้อง และเท้าขาว
Vector3f cat_paint(const Vector3f& p) {
  const Vector3f light = bgr(0.93f, 0.66f, 0.38f), dark = bgr(0.74f, 0.38f, 0.14f), white = bgr(0.97f, 0.94f, 0.90f);
  const Vector3f q = folded(p);
  const float wobble = noise(p * 26.0f) + 0.5f * noise(p * 60.0f);
  float stripe;
  if (p.y() > 0.275f && p.z() > 0.17f) {  // หัว: ลายตัว M บนหน้าผาก แล้ววิ่งไปท้ายทอย
    stripe = std::sin(q.x() * 520.0f + 0.9f * wobble + 0.5f);
    stripe = std::max(stripe * smooth(0.330f, 0.340f, p.y()), std::sin((p.y() - 0.35f * q.x()) * 430.0f + wobble) * smooth(0.026f, 0.036f, q.x()));
  } else if (p.z() < -0.21f) {  // หางเป็นปล้อง
    stripe = std::sin(p.z() * 190.0f + 0.6f * wobble);
  } else if (p.y() < 0.13f) {
    stripe = std::sin(p.y() * 260.0f + wobble);
  } else {
    stripe = std::sin((p.z() + 0.25f * (0.2f - p.y())) * 165.0f + 1.7f * wobble);
  }
  Vector3f color = mixed(light, dark, smooth(0.05f, 0.65f, stripe));
  const float belly = smooth(0.165f, 0.140f, p.y() + 0.012f * wobble) * smooth(0.055f, 0.035f, q.x()) * smooth(0.10f, 0.14f, p.y());
  const float chest = smooth(0.115f, 0.150f, p.z()) * smooth(0.275f, 0.235f, p.y() + 0.01f * wobble) * smooth(0.10f, 0.15f, p.y());
  const float paws = smooth(0.058f, 0.040f, p.y() + 0.008f * wobble);
  const float muzzle = smooth(0.270f, 0.281f, p.z()) * smooth(0.3150f, 0.3075f, p.y() + 0.10f * q.x());
  const float blaze = smooth(0.255f, 0.27f, p.z()) * smooth(0.0085f, 0.0040f, q.x() + 0.10f * (p.y() - 0.31f)) * smooth(0.352f, 0.335f, p.y());
  color = mixed(color, white, std::max({belly, chest, paws, muzzle, blaze}));
  const float mouth = smooth(0.0011f, 0.0004f, std::abs(p.y() - 0.2965f - 0.20f * std::max(0.0f, q.x() - 0.004f))) * smooth(0.283f, 0.288f, p.z()) * smooth(0.012f, 0.007f, q.x());
  color = mixed(color, bgr(0.28f, 0.14f, 0.12f), 0.7f * mouth);
  const float lid = smooth(kCatEye + 0.0032f, kCatEye + 0.0010f, (q - kCatJoints.eye).norm());
  return mixed(color, bgr(0.20f, 0.10f, 0.07f), 0.9f * lid);
}

float cat_fur(const Vector3f& p) {
  const Vector3f q = folded(p);
  if ((q - kCatJoints.eye).norm() < kCatEye + 0.0016f || (q - Vector3f(0, 0.3125f, 0.3010f)).norm() < 0.0075f) return 0;
  const bool head = p.y() > 0.27f && p.z() > 0.19f;
  if (head) {
    if (p.y() > 0.350f) return 0.0055f;
    return 0.0035f + 0.0100f * smooth(0.285f, 0.235f, p.z());
  }
  if (p.z() < -0.21f) return 0.019f;
  return 0.0045f + 0.0135f * smooth(0.03f, 0.17f, p.y());
}

// หมาชิบะ หลังน้ำตาลส้ม หน้า อก และท้องสีครีม
Vector3f dog_paint(const Vector3f& p) {
  const Vector3f red = bgr(0.80f, 0.48f, 0.22f), deep = bgr(0.58f, 0.30f, 0.13f), cream = bgr(0.96f, 0.90f, 0.80f);
  const Vector3f q = folded(p);
  const float wobble = noise(p * 20.0f);
  Vector3f color = mixed(red, deep, 0.55f * smooth(0.33f, 0.42f, p.y()) * smooth(0.12f, -0.10f, p.z()) + 0.18f * wobble);
  const float belly = smooth(0.255f, 0.215f, p.y() + 0.02f * wobble) * smooth(0.13f, 0.18f, p.y()) * smooth(0.085f, 0.055f, q.x());
  const float chest = smooth(0.16f, 0.215f, p.z()) * smooth(0.435f, 0.385f, p.y() + 0.015f * wobble) * smooth(0.13f, 0.18f, p.y());
  const float legs = 0.85f * smooth(0.12f, 0.07f, p.y() + 0.015f * wobble);
  const float tail = p.z() < -0.27f ? smooth(0.355f, 0.342f, p.y() + 0.006f * wobble) : 0.0f;
  const float cheek = smooth(0.300f, 0.335f, p.z()) * smooth(0.4790f, 0.4610f, p.y() - 0.35f * std::max(0.0f, q.x() - 0.024f) + 0.004f * wobble) ;
  const float brow = smooth(0.0095f, 0.0055f, (q - Vector3f(0.0250f, 0.5040f, 0.3540f)).norm());
  color = mixed(color, cream, std::max({belly, chest, legs, tail, cheek, brow}));
  const float bridge = smooth(0.345f, 0.385f, p.z()) * smooth(0.462f, 0.472f, p.y()) * 0.35f;
  color = mixed(color, deep, bridge);
  const float lips = smooth(0.4445f, 0.4400f, p.y()) * smooth(0.335f, 0.350f, p.z()) * smooth(0.425f, 0.415f, p.y());
  const float lid = smooth(kDogEye + 0.0045f, kDogEye + 0.0014f, (q - kDogJoints.eye).norm());
  return mixed(color, bgr(0.11f, 0.07f, 0.06f), std::max(0.95f * lid, lips));
}

float dog_fur(const Vector3f& p) {
  const Vector3f q = folded(p);
  if ((q - kDogJoints.eye).norm() < kDogEye + 0.0020f || (q - Vector3f(0, 0.4650f, 0.4230f)).norm() < 0.0155f) return 0;
  if (p.z() > 0.335f && p.y() < 0.4430f && p.y() > 0.42f) return 0;  // ในปาก
  if (p.y() > 0.41f && p.z() > 0.21f) {
    if (p.y() > 0.535f) return 0.009f;
    return 0.0045f + 0.0200f * smooth(0.350f, 0.275f, p.z());
  }
  if (p.z() < -0.27f) return 0.040f;
  return 0.007f + 0.0230f * smooth(0.05f, 0.24f, p.y());
}

// ขนลู่จากจมูกไปหาง ขาลู่ลง
Vector3f quadruped_flow(const Quadruped& joints, const Vector3f& p) {
  const float low = joints.legs[0][1].y();
  if (p.y() > joints.head.y() - 0.02f && p.z() > joints.neck.z() + 0.02f) {
    const Vector3f nose = joints.jaw + Vector3f(0, 0.01f, 0.05f);
    return (p - nose).normalized() + Vector3f(0, -0.25f, -0.3f);
  }
  const float leg = smooth(low + 0.05f, low, p.y());
  return Vector3f(0, -0.35f - 1.2f * leg, -1.0f + 0.9f * leg);
}

// ลูกตาซีกซ้ายและขวา ม่านตาทาสีตามมุมจากทิศที่มอง
ModelPart eyes(const Vector3f& center, float radius, float iris, bool slit, const Vector3f& inner, const Vector3f& outer) {
  const Sdf balls = [=](const Vector3f& p) { return (folded(p) - center).norm() - radius; };
  const Vector3f reach = Vector3f::Constant(radius + 0.002f);
  const Vector3f ahead = Vector3f(0.20f, 0.02f, 1).normalized();
  const Paint paint = [=](const Vector3f& p) -> Vector3f {
    const Vector3f d = (folded(p) - center) / radius;
    const float up = d.y() - ahead.y(), across = d.x() - ahead.x();
    const float round = std::hypot(up, across);
    if (d.z() < 0 || round > iris * 1.10f) return bgr(0.10f, 0.07f, 0.06f);
    const float height = 0.80f * iris;
    const float width = slit ? 0.17f * std::sqrt(std::max(0.0f, 1 - up * up / (height * height))) : 0.55f * iris;
    const float pupil = slit ? std::abs(across) - width : round - width;
    const float streak = 0.10f * noise(Vector3f(std::atan2(up, across) * 9.0f, round * 3.0f, 1));
    Vector3f color = mixed(inner, outer, smooth(0.35f * iris, 0.95f * iris, round) + streak);
    color = mixed(color, bgr(0.05f, 0.04f, 0.04f), smooth(iris * 0.94f, iris * 1.06f, round));
    return mixed(bgr(0.015f, 0.015f, 0.015f), color, smooth(-0.015f, 0.035f, pupil));
  };
  Vector3f low = center - reach, high = center + reach;
  low.x() = -high.x();
  ModelPart part = solid(balls, low, high, radius / 20, Surface::kGloss, paint);
  part.tints = part.tints.cwiseMax(0.01f);
  attach(part, kCritterHead);
  return part;
}

// เปลือกตา หงายหลังอยู่ในเบ้าเมื่อลืมตา หมุนรอบแกน x มาปิดเมื่อกะพริบ
ModelPart lids(const Vector3f& center, float radius, int bone, const Vector3f& color) {
  const Vector3f away = Vector3f(0, 0.25f, -1).normalized();
  const Sdf shells = [=](const Vector3f& p) {
    const Vector3f d = folded(p) - center;
    return std::max(std::abs(d.norm() - radius * 1.07f) - radius * 0.045f, radius * 0.02f - d.dot(away));
  };
  const Vector3f reach = Vector3f::Constant(radius * 1.25f);
  Vector3f low = center - reach, high = center + reach;
  low.x() = -high.x();
  ModelPart part = solid(shells, low, high, radius / 18, Surface::kFuzz, [&](const Vector3f&) { return color; });
  for (Eigen::Index v = 0; v < part.tints.rows(); ++v) part.tints.row(v) = color.transpose() * 0.8f;
  attach(part, bone);
  return part;
}

ModelPart whiskers() {
  Ribbons ribbons(4);
  Eigen::RowVector4f on_head = Eigen::RowVector4f::Zero();
  on_head[0] = static_cast<float>(kCritterHead) + kLimbShare;
  for (int i = 0; i < 14; ++i) {
    const float side = i % 2 == 0 ? 1.0f : -1.0f, row = static_cast<float>(i / 2);
    const Vector3f root(side * (0.0140f + 0.0015f * random_at(400u + static_cast<unsigned>(i))), 0.2985f + 0.0016f * row * 0.7f, 0.2915f - 0.0010f * row);
    const Vector3f out = Vector3f(side, 0.10f * (row - 3) + 0.05f, 0.12f - 0.06f * row).normalized();
    const float length = 0.052f + 0.014f * random_at(500u + static_cast<unsigned>(i));
    ribbons.add({[=](float t) { return Vector3f(root + length * (out * t + Vector3f(0, -0.22f * t * t, -0.12f * t * t))); }, Vector3f(0, 1, 0.3f).normalized(),
                 Vector3f(0, 0.3f, 1).normalized(), 0.0006f, false, bgr(0.95f, 0.95f, 0.93f), bgr(1, 1, 1), on_head});
  }
  ModelPart part = ribbons.part();
  part.bundle = 0;
  return part;
}

ModelPart furry(const Sdf& shape, const Vector3f& low, const Vector3f& high, float cell, const Paint& paint) {
  // ผิวใต้ขนเข้มกว่าขนเล็กน้อย ช่องระหว่างเส้นจึงดูลึก
  return solid(shape, low, high, cell, Surface::kFuzz, [&](const Vector3f& p) { return Vector3f(0.80f * paint(p)); });
}

std::vector<ModelPart> build_cat() {
  const Quadruped& joints = kCatJoints;
  std::vector<ModelPart> parts;
  ModelPart skin = furry(cat_shape, {-0.085f, -0.006f, -0.515f}, {0.085f, 0.410f, 0.320f}, 0.0022f, cat_paint);
  attach(skin, reaches_of(joints, 1), 0.026f);
  parts.push_back(grow(skin, {95000, 0.00085f, 0.34f, cat_fur, [&](const Vector3f& p) { return quadruped_flow(joints, p); }, cat_paint}));
  parts.push_back(std::move(skin));
  parts.push_back(eyes(joints.eye, kCatEye, 0.96f, true, bgr(0.72f, 0.80f, 0.28f), bgr(0.36f, 0.56f, 0.20f)));
  parts.push_back(lids(joints.eye, kCatEye, kLids, bgr(0.80f, 0.50f, 0.26f)));
  const Sdf nose = [](const Vector3f& p) {
    const Vector3f q = folded(p);
    float d = ellipsoid(q, {0, 0.3135f, 0.2995f}, {0.0068f, 0.0040f, 0.0045f});
    d = join(d, ellipsoid(q, {0, 0.3100f, 0.3000f}, {0.0032f, 0.0040f, 0.0036f}), 0.004f);
    return cut(d, -ellipsoid(q, {0.0042f, 0.3115f, 0.3035f}, {0.0013f, 0.0009f, 0.0020f}), 0.0008f);
  };
  parts.push_back(solid(nose, {-0.010f, 0.303f, 0.292f}, {0.010f, 0.320f, 0.307f}, 0.0005f, Surface::kLeather, [](const Vector3f&) { return bgr(0.88f, 0.55f, 0.52f); }));
  attach(parts.back(), kCritterHead);
  parts.push_back(whiskers());
  return parts;
}

std::vector<ModelPart> build_dog() {
  const Quadruped& joints = kDogJoints;
  std::vector<ModelPart> parts;
  const auto flow = [&](const Vector3f& p) { return quadruped_flow(joints, p); };
  ModelPart skin = furry(dog_shape, {-0.130f, -0.006f, -0.530f}, {0.130f, 0.605f, 0.440f}, 0.0032f, dog_paint);
  attach(skin, reaches_of(joints, 1.5f), 0.040f);
  parts.push_back(grow(skin, {120000, 0.00125f, 0.42f, dog_fur, flow, dog_paint}));
  parts.push_back(std::move(skin));
  parts.push_back(eyes(joints.eye, kDogEye, 0.86f, false, bgr(0.34f, 0.17f, 0.08f), bgr(0.16f, 0.08f, 0.04f)));
  parts.push_back(lids(joints.eye, kDogEye, kLids, bgr(0.42f, 0.24f, 0.13f)));
  const Sdf nose = [](const Vector3f& p) {
    const Vector3f q = folded(p);
    float d = ellipsoid(q, {0, 0.4670f, 0.4170f}, {0.0150f, 0.0105f, 0.0110f});
    d = join(d, ellipsoid(q, {0, 0.4600f, 0.4180f}, {0.0060f, 0.0080f, 0.0080f}), 0.006f);
    return cut(d, -ellipsoid(q, {0.0078f, 0.4650f, 0.4270f}, {0.0032f, 0.0024f, 0.0050f}), 0.002f);
  };
  parts.push_back(solid(nose, {-0.018f, 0.449f, 0.404f}, {0.018f, 0.480f, 0.431f}, 0.0008f, Surface::kLeather, [](const Vector3f&) { return bgr(0.12f, 0.11f, 0.11f); }));
  attach(parts.back(), kCritterHead);
  // ขากรรไกรล่างกับลิ้น อ้าปากหอบได้ ร่องบนขากรรไกรห้อยตามลิ้น
  const auto drooped = [](const Vector3f& q) { return Vector3f(q.x(), q.y() + 0.030f * std::pow(std::max(0.0f, (q.z() - 0.385f) / 0.04f), 1.6f), q.z()); };
  const Sdf jaw = [drooped](const Vector3f& p) {
    const Vector3f q = folded(p);
    const float d = limb(q, {0, 0.4340f, 0.3180f}, {0, 0.4325f, 0.3960f}, 0.0230f, 0.0130f);
    return cut(d, -box(drooped(q), {0, 0.4470f, 0.3800f}, {0.0135f, 0.0125f, 0.0550f}, 0.006f), 0.003f);
  };
  const Paint jaw_paint = [](const Vector3f& p) {
    return mixed(bgr(0.95f, 0.89f, 0.80f), bgr(0.13f, 0.07f, 0.07f), smooth(0.4375f, 0.4405f, p.y() - 0.12f * std::max(0.0f, 0.38f - p.z()) * 0.1f));
  };
  ModelPart chin = furry(jaw, {-0.030f, 0.405f, 0.290f}, {0.030f, 0.462f, 0.415f}, 0.0014f, jaw_paint);
  attach(chin, kJaw);
  parts.push_back(grow(chin, {5000, 0.0011f, 0.30f, [](const Vector3f& p) { return p.y() > 0.4375f || (p.z() > 0.392f && p.y() > 0.424f) ? 0.0f : 0.0060f; }, flow, jaw_paint}));
  parts.push_back(std::move(chin));
  const Sdf tongue = [drooped](const Vector3f& p) {
    const Vector3f r = drooped(folded(p));
    const float d = box(r, {0, 0.4430f, 0.3790f}, {0.0125f - 0.10f * std::max(0.0f, p.z() - 0.405f), 0.0030f, 0.0470f}, 0.0028f);
    return 0.7f * cut(d, -limb(r, {0, 0.4475f, 0.340f}, {0, 0.4475f, 0.418f}, 0.0018f, 0.0010f), 0.002f);
  };
  parts.push_back(solid(tongue, {-0.018f, 0.395f, 0.328f}, {0.018f, 0.455f, 0.432f}, 0.0011f, Surface::kGloss, [](const Vector3f&) { return bgr(0.88f, 0.42f, 0.45f); }));
  attach(parts.back(), kJaw);
  return parts;
}

// ---------- นกแก้ว ----------

const BirdJoints kBirdAt = {
    .body = {0, 0.060f, 0},
    .neck = {0, 0.118f, 0.022f},
    .eye = {0.0172f, 0.1500f, 0.0420f},
    .wing = {0.022f, 0.098f, 0.004f},
    .wing_tip = {0.092f, 0.104f, 0.004f},
    .tail = {0, 0.032f, -0.024f}};
constexpr float kBirdEye = 0.0052f;

float bird_shape(const Vector3f& p) {
  const Vector3f q = folded(p);
  float d = limb(q, {0, 0.046f, -0.010f}, {0, 0.092f, 0.012f}, 0.0235f, 0.0290f);
  d = join(d, limb(q, {0, 0.040f, -0.016f}, {0, 0.022f, -0.040f}, 0.0170f, 0.0080f), 0.016f);
  d = join(d, ellipsoid(q, {0, 0.146f, 0.030f}, {0.0215f, 0.0220f, 0.0235f}), 0.026f);
  return cut(d, -((q - kBirdAt.eye).norm() - kBirdEye - 0.0002f), 0.0008f);
}

// เหลืองส้มแบบคอนัวร์ ปีกเขียว ปลายหางน้ำเงิน
Vector3f bird_paint(const Vector3f& p) {
  const float wobble = noise(p * 90.0f);
  Vector3f color = mixed(bgr(0.98f, 0.76f, 0.12f), bgr(0.95f, 0.38f, 0.08f), smooth(0.075f, 0.055f, p.y() + 0.008f * wobble));
  color = mixed(color, bgr(0.96f, 0.42f, 0.08f), smooth(0.030f, 0.046f, p.z() + 0.004f * wobble) * smooth(0.128f, 0.140f, p.y()));
  const float ring = smooth(kBirdEye + 0.0040f, kBirdEye + 0.0026f, (folded(p) - kBirdAt.eye).norm());
  return mixed(color, bgr(0.95f, 0.93f, 0.90f), ring);
}

struct Feather {
  Vector3f root, along, up;  // along ยาวเท่าขน
  float width;
  Vector3f base, tip;  // สี
  int bone;
};

void add_feather(Ribbons& ribbons, const Feather& feather) {
  Eigen::RowVector4f limbs = Eigen::RowVector4f::Zero();
  limbs[0] = static_cast<float>(feather.bone) + kLimbShare;
  const Vector3f across = feather.up.cross(feather.along).normalized(), up = feather.along.cross(across).normalized();
  const float length = feather.along.norm();
  ribbons.add({[=](float t) { return Vector3f(feather.root + feather.along * t - up * 0.06f * length * t * t); }, across, up, feather.width, true,
               feather.base, feather.tip, limbs});
}

std::vector<ModelPart> build_bird() {
  std::vector<ModelPart> parts;
  ModelPart skin = furry(bird_shape, {-0.040f, 0.008f, -0.060f}, {0.040f, 0.175f, 0.062f}, 0.0012f, bird_paint);
  attach(skin, {{kBirdBody, {0, 0.045f, -0.010f}, {0, 0.092f, 0.012f}, 0.026f}, {kBirdHead, {0, 0.135f, 0.026f}, {0, 0.150f, 0.032f}, 0.021f}}, 0.020f);
  const auto length = [](const Vector3f& p) {
    if ((folded(p) - kBirdAt.eye).norm() < kBirdEye + 0.0034f) return 0.0f;
    return p.y() > 0.125f ? 0.0055f : 0.0120f;
  };
  const auto flow = [](const Vector3f& p) { return p.y() > 0.125f ? Vector3f(0, -0.6f, -1) : Vector3f(0, -1, -0.45f); };
  parts.push_back(grow(skin, {9000, 0.0036f, 0.16f, length, flow, bird_paint, true}));
  parts.push_back(std::move(skin));

  const Sdf eye = [](const Vector3f& p) { return (folded(p) - kBirdAt.eye).norm() - kBirdEye; };
  parts.push_back(solid(eye, {-0.024f, 0.143f, 0.035f}, {0.024f, 0.157f, 0.049f}, 0.0004f, Surface::kGloss, [](const Vector3f& p) {
    const Vector3f d = (folded(p) - kBirdAt.eye) / kBirdEye;
    const float off = std::acos(std::clamp(d.dot(Vector3f(0.86f, 0.05f, 0.50f).normalized()), -1.0f, 1.0f));
    return mixed(bgr(0.02f, 0.02f, 0.02f), bgr(0.36f, 0.20f, 0.10f), smooth(0.52f, 0.62f, off));
  }));
  attach(parts.back(), kBirdHead);
  parts.push_back(lids(kBirdAt.eye, kBirdEye, kBirdLids, bgr(0.92f, 0.88f, 0.82f)));

  // จะงอยปากงุ้ม กับขาและนิ้วเท้า
  const Sdf beak = [](const Vector3f& p) {
    const Vector3f q = folded(p);
    float d = limb(q, {0, 0.1480f, 0.0500f}, {0, 0.1450f, 0.0610f}, 0.0088f, 0.0062f);
    d = join(d, limb(q, {0, 0.1450f, 0.0610f}, {0, 0.1310f, 0.0655f}, 0.0060f, 0.0008f), 0.004f);
    return std::min(d, limb(q, {0, 0.1370f, 0.0500f}, {0, 0.1350f, 0.0580f}, 0.0058f, 0.0030f));
  };
  parts.push_back(solid(beak, {-0.012f, 0.126f, 0.040f}, {0.012f, 0.160f, 0.072f}, 0.0007f, Surface::kNail, [](const Vector3f& p) { return mixed(bgr(0.16f, 0.15f, 0.15f), bgr(0.34f, 0.31f, 0.29f), smooth(0.145f, 0.156f, p.y())); }));
  attach(parts.back(), kBirdHead);
  const Sdf feet = [](const Vector3f& p) {
    const Vector3f q = folded(p), ankle(0.013f, 0.0045f, 0.004f);
    float d = limb(q, {0.012f, 0.036f, -0.002f}, ankle, 0.0055f, 0.0024f);
    for (const Vector3f& toe : {Vector3f(0.008f, 0.0022f, 0.022f), Vector3f(0.018f, 0.0022f, 0.021f), Vector3f(0.010f, 0.0022f, -0.012f), Vector3f(0.019f, 0.0022f, -0.010f)}) {
      d = join(d, limb(q, ankle, toe, 0.0024f, 0.0013f), 0.002f);
    }
    return d;
  };
  parts.push_back(solid(feet, {-0.026f, -0.001f, -0.018f}, {0.026f, 0.044f, 0.028f}, 0.0007f, Surface::kLeather, [](const Vector3f&) { return bgr(0.42f, 0.36f, 0.34f); }));
  attach(parts.back(), kBirdLegs);

  const Vector3f green = bgr(0.20f, 0.55f, 0.16f), gold = bgr(0.98f, 0.74f, 0.12f), blue = bgr(0.10f, 0.25f, 0.62f), dark = bgr(0.10f, 0.16f, 0.24f);
  Ribbons spread(8), folded_wings(8), tail(8);
  for (const float side : {1.0f, -1.0f}) {
    const int inner = side > 0 ? kLeftWing : kRightWing, outer = inner + 1;
    const auto place = [side](float x, float y, float z) { return Vector3f(side * x, y, z); };
    // ขนปีกหลักไล่จากปลายปีกเข้าหาตัว แล้วขนคลุมสั้นทับอีกสามชั้น
    constexpr int kQuills = 20;
    for (int i = 0; i < kQuills; ++i) {
      const float t = static_cast<float>(i) / (kQuills - 1);
      const float turn = (1 - smooth(0.0f, 0.62f, t)) * 1.25f;  // ปลายปีกชี้ออก โคนปีกชี้ไปข้างหลัง
      const float reach = 0.074f + 0.040f * std::pow(1 - t, 1.2f) - 0.03f * smooth(0.12f, 0.0f, t);
      const float x = kBirdAt.wing.x() + 0.112f * (1 - t);
      add_feather(spread, {place(x, 0.1000f - 0.0004f * static_cast<float>(i % 2), 0.004f), reach * place(std::sin(turn), 0, -std::cos(turn)), {0, 1, 0},
                           0.0165f, mixed(green, blue, smooth(0.55f, 0.15f, t)), mixed(blue, dark, 0.5f), x > kBirdAt.wing_tip.x() ? outer : inner});
    }
    for (int layer = 0; layer < 3; ++layer) {
      constexpr int kCoverts = 15;
      for (int i = 0; i < kCoverts; ++i) {
        const float t = (static_cast<float>(i) + 0.5f * static_cast<float>(layer % 2)) / kCoverts;
        const float x = kBirdAt.wing.x() - 0.004f + 0.108f * (1 - t), reach = 0.052f - 0.013f * static_cast<float>(layer);
        const float turn = 0.75f * (1 - smooth(0.0f, 0.7f, t));
        for (const float face : {1.0f, -1.0f}) {
          add_feather(spread, {place(x, 0.1000f + face * (0.0012f + 0.0010f * static_cast<float>(layer)), 0.010f), reach * place(std::sin(turn), 0, -std::cos(turn)), {0, face, 0},
                               0.0140f, mixed(gold, green, 0.7f - 0.3f * static_cast<float>(layer)), mixed(gold, green, 1.0f - 0.38f * static_cast<float>(layer)), x > kBirdAt.wing_tip.x() ? outer : inner});
        }
      }
    }
    // ปีกหุบแนบข้างตัว
    const Vector3f down = Vector3f(0, -0.80f, -0.60f).normalized();
    for (int layer = 0; layer < 5; ++layer) {
      const int count = 5 + layer / 2;
      for (int i = 0; i < count; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(count - 1), row = static_cast<float>(layer);
        const Vector3f root = place(0.0255f - 0.004f * std::abs(t - 0.5f) + 0.0010f * row, 0.074f + 0.0085f * row - 0.004f * t, 0.022f - 0.036f * t + 0.003f * row);
        const Vector3f color = layer == 0 ? blue : mixed(green, gold, 0.24f * row - 0.1f);
        add_feather(folded_wings, {root, (layer == 0 ? 0.078f : 0.040f) * (down + place(-0.10f, 0, 0)), place(1, 0.15f, 0.15f - 0.4f * t), 0.0130f,
                                   color, mixed(color, layer == 0 ? dark : green, 0.5f), kFoldedWings});
      }
    }
  }
  for (int i = 0; i < 9; ++i) {
    const float t = static_cast<float>(i) / 8 - 0.5f;
    const Vector3f color = mixed(green, gold, 0.4f - 0.6f * std::abs(t));
    add_feather(tail, {{0.010f * t, 0.030f + 0.0010f * static_cast<float>(i % 3), -0.026f}, (0.125f - 0.09f * std::abs(t)) * Vector3f(0.30f * t, -0.62f, -0.78f).normalized(),
                       Vector3f(0, 0.78f, -0.62f), 0.0150f, color, blue, kBirdTail});
  }
  for (const Ribbons* feathers : {&spread, &folded_wings, &tail}) {
    parts.push_back(feathers->part());
    parts.back().bundle = 0;
  }
  return parts;
}

// ---------- ผีเสื้อ ----------

// ลายปีกหนึ่งซีก โคนปีกอยู่ขอบซ้ายกลางภาพ
cv::Mat wing_image() {
  constexpr int kSize = 256;
  cv::Mat image(kSize, kSize, CV_8UC3);
  for (int y = 0; y < kSize; ++y) {
    for (int x = 0; x < kSize; ++x) {
      const Vector2f p(static_cast<float>(x) / kSize, static_cast<float>(y) / kSize - 0.5f);
      const float out = p.norm() / 0.86f, angle = std::atan2(p.y(), p.x() + 0.02f);
      Vector3f color = mixed(bgr(0.30f, 0.72f, 0.98f), bgr(0.05f, 0.24f, 0.86f), out + 0.15f * noise(Vector3f(angle * 14, out * 3, 2)));
      const float vein = smooth(0.05f, 0.02f, std::abs(std::sin(angle * 7.0f + 0.4f * std::sin(out * 5))) * out);
      color = mixed(color, bgr(0.02f, 0.05f, 0.16f), 0.75f * vein);
      color = mixed(color, bgr(0.02f, 0.02f, 0.05f), smooth(0.70f, 0.84f, out + 0.03f * std::sin(angle * 22)));
      const float dots = std::hypot(std::sin(angle * 11.0f), (out - 0.90f) * 22);
      color = mixed(color, bgr(0.96f, 0.97f, 1.0f), smooth(0.55f, 0.35f, dots));
      for (int k = 0; k < 3; ++k) image.at<cv::Vec3b>(y, x)[k] = cv::saturate_cast<uchar>(255 * color[k]);
    }
  }
  return image;
}

std::vector<ModelPart> build_butterfly() {
  std::vector<ModelPart> parts;
  const Sdf body = [](const Vector3f& p) {
    const Vector3f q = folded(p);
    float d = limb(q, {0, 0.006f, 0.004f}, {0, 0.005f, -0.020f}, 0.0024f, 0.0012f);
    d = join(d, ellipsoid(q, {0, 0.0065f, 0.0040f}, {0.0030f, 0.0030f, 0.0050f}), 0.002f);
    d = join(d, (q - Vector3f(0, 0.0068f, 0.0105f)).norm() - 0.0022f, 0.001f);
    d = std::min(d, limb(q, {0.0008f, 0.0082f, 0.0118f}, {0.0075f, 0.0170f, 0.0230f}, 0.00035f, 0.00030f));
    return std::min(d, (q - Vector3f(0.0075f, 0.0170f, 0.0230f)).norm() - 0.0008f);
  };
  parts.push_back(solid(body, {-0.010f, 0, -0.023f}, {0.010f, 0.019f, 0.025f}, 0.00035f, Surface::kFuzz, [](const Vector3f& p) { return Vector3f((1 + 0.5f * std::sin(p.z() * 2600)) * bgr(0.13f, 0.10f, 0.12f)); }));
  attach(parts.back(), kButterflyBody);
  // ขอบปีกเป็นรัศมีรอบโคนปีก ปีกหน้าใหญ่ชี้เฉียงไปข้างหน้า ปีกหลังกลม
  const auto rim = [](float a) {
    const auto lobe = [a](float middle, float spread, float size) { return size * std::pow(std::max(0.0f, std::cos(std::clamp((a - middle) / spread, -1.0f, 1.0f) * kPi / 2)), 0.42f); };
    return std::max(lobe(0.62f, 0.72f, 0.0400f), lobe(-0.72f, 0.80f, 0.0310f) * (1 + 0.04f * std::sin(a * 24)));
  };
  constexpr int kRays = 96, kRings = 8;
  const cv::Mat image = wing_image();
  for (const float side : {1.0f, -1.0f}) {
    ModelPart wing;
    const Eigen::Index count = (kRays + 1) * (kRings + 1);
    wing.positions.resize(count, 3);
    wing.normals.resize(count, 3);
    wing.tints.setOnes(count, 3);
    wing.weights = JointWeights::Zero(count, kJointCount);
    for (int r = 0; r <= kRays; ++r) {
      const float a = -1.5f + 2.82f * static_cast<float>(r) / kRays;
      for (int k = 0; k <= kRings; ++k) {
        const float out = rim(a) * static_cast<float>(k) / kRings, x = out * std::cos(a), z = out * std::sin(a);
        const Eigen::Index v = r * (kRings + 1) + k;
        wing.positions.row(v) << side * (0.0015f + x), 0.0075f + 0.8f * out * out + 0.0004f * std::sin(a * 14) * out / 0.04f, z;
        wing.normals.row(v) << 0, 1, 0;
        wing.uvs.emplace_back(x / 0.046f, 0.5f - z / 0.090f);
        if (r == kRays || k == kRings) continue;
        const auto i = static_cast<std::uint32_t>(v), next = i + kRings + 1;
        wing.triangles.insert(wing.triangles.end(), {i, i + 1, next + 1, i, next + 1, next});
      }
    }
    wing.texture = image;
    wing.surface = Surface::kFuzz;
    attach(wing, side > 0 ? kButterflyLeft : kButterflyRight);
    parts.push_back(std::move(wing));
  }
  return parts;
}

}  // namespace

const Quadruped& quadruped(Species species) { return species == Species::kDog ? kDogJoints : kCatJoints; }

const BirdJoints& bird_joints() { return kBirdAt; }

std::vector<ModelPart> build_critter(Species species) {
  switch (species) {
    case Species::kCat: return build_cat();
    case Species::kDog: return build_dog();
    case Species::kBird: return build_bird();
    default: return build_butterfly();
  }
}

}  // namespace cloneface
