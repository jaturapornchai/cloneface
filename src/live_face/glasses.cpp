#include "live_face/glasses.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "live_face/sdf.h"

namespace cloneface {
namespace {

using Eigen::Vector2f;
using Eigen::Vector3f;
using namespace sdf;

struct GlassesStyle {
  const wchar_t* name;
  Vector2f half;  // ครึ่งขนาดของเลนส์ (เมตร)
  float corner;   // รัศมีมุม
  float rim;      // ครึ่งความหนาของขอบเมื่อมองตรง
  Surface surface;
  cv::Vec3f bgr;
};

const std::array<GlassesStyle, 2> kStyles = {{
    {L"กรอบเหลี่ยม", {0.0250f, 0.0185f}, 0.0085f, 0.00155f, Surface::kLeather, {0.045f, 0.040f, 0.040f}},
    {L"กรอบกลม", {0.0225f, 0.0225f}, 0.0225f, 0.00085f, Surface::kMetal, {0.42f, 0.66f, 0.88f}},
}};

constexpr float kCurve = 1.6f;   // หน้ากรอบโค้งไปข้างหลังตาม x กำลังสอง
constexpr float kTemple = 0.0017f;

// ตำแหน่งของแว่นบนหน้าหนึ่ง คิดซีกซ้าย ซีกขวาได้จากการกลับ x
struct Fit {
  Vector2f lens;               // กลางเลนส์
  float front;                 // z ของหน้ากรอบที่สันจมูก
  std::vector<Vector3f> arm;   // แนวขาแว่น จากบานพับถึงหลังหู

  float depth(float x) const { return front - kCurve * x * x; }
};

Fit fit(const GlassesStyle& style, const Face& face) {
  const Points& skin = face.parts.front().positions;
  const Vector3f eye = face.joints.col(kLeftEye);
  Fit result;
  result.lens = {std::abs(eye.x()) + 0.0015f, eye.y() - 0.002f};
  const float outer = result.lens.x() + style.half.x();
  result.front = -1;
  for (Eigen::Index v = 0; v < skin.rows(); ++v) {
    const float x = std::abs(skin(v, 0)), y = skin(v, 1) - result.lens.y(), z = skin(v, 2);
    const bool bridge = x < 0.012f && std::abs(y - 0.004f) < 0.004f;  // จมูกใต้สะพานแว่นอยู่ระหว่างเลนส์ ไม่ดันกรอบ
    const bool socket = x > 0.016f && x < outer && std::abs(y) < style.half.y();
    if (z > eye.z() - 0.02f && (bridge || socket)) result.front = std::max(result.front, z + kCurve * x * x + (bridge ? 0.0015f : 0.0035f));
  }
  if (result.front < 0) throw std::runtime_error("หาที่วางแว่นบนหน้าไม่เจอ");

  // ขาแว่นแนบขมับแล้วพาดเหนือใบหู
  const float hinge_y = result.lens.y() + 0.45f * style.half.y();
  const auto side = [&](float z, float reach) {
    float x = 0;
    for (Eigen::Index v = 0; v < skin.rows(); ++v) {
      if (std::abs(skin(v, 2) - z) < reach && std::abs(skin(v, 1) - hinge_y) < 0.007f) x = std::max(x, std::abs(skin(v, 0)));
    }
    return x;
  };
  const Vector3f hinge(outer + 0.0030f, hinge_y, result.depth(outer) - 0.002f);
  const float temple = side(0.042f, 0.006f) + 0.0022f;  // ข้างหัวก่อนถึงใบหู
  const Vector3f ear(temple + 0.0015f, eye.y() + 0.001f, 0.008f);
  result.arm = {hinge};
  for (const float z : {0.100f, 0.080f, 0.060f, 0.042f}) {
    const float t = (hinge.z() - z) / (hinge.z() - ear.z());
    const Vector3f line = hinge + t * (ear - hinge);
    result.arm.emplace_back(std::max(line.x(), side(z, 0.006f) + 0.0022f), line.y(), z);
  }
  result.arm.push_back(ear);
  result.arm.push_back(ear + Vector3f(-0.0015f, -0.010f, -0.014f));
  result.arm.push_back(ear + Vector3f(-0.0045f, -0.032f, -0.020f));
  return result;
}

// ระยะจากขอบเลนส์บนระนาบหน้า
float outline(const GlassesStyle& style, const Vector2f& q) {
  const Vector2f d = q.cwiseAbs() - style.half + Vector2f::Constant(style.corner);
  return d.cwiseMax(0.0f).norm() + std::min(d.maxCoeff(), 0.0f) - style.corner;
}

ModelPart lens(const GlassesStyle& style, const Fit& fit, float side) {
  constexpr int kAround = 64, kRings = 8;
  ModelPart part;
  part.surface = Surface::kLens;
  const int count = 1 + kAround * kRings;
  part.positions.resize(count, 3);
  part.normals.resize(count, 3);
  const auto put = [&](int at, const Vector2f& q) {
    const float x = fit.lens.x() + q.x();
    part.positions.row(at) << side * x, fit.lens.y() + q.y(), fit.depth(x);
    part.normals.row(at) = Eigen::RowVector3f(side * (2 * kCurve * x + 2.0f * q.x()), 4.0f * q.y(), 1).normalized();  // ผิวเลนส์นูนเล็กน้อย
  };
  put(0, Vector2f::Zero());
  for (int a = 0; a < kAround; ++a) {
    const float angle = static_cast<float>(a) * 6.2831853f / kAround;
    const Vector2f direction(std::cos(angle), std::sin(angle));
    float reach = 0;
    for (int i = 0; i < 24; ++i) reach -= outline(style, reach * direction);
    for (int r = 0; r < kRings; ++r) put(1 + r * kAround + a, direction * (reach * static_cast<float>(r + 1) / kRings));
    const auto next = (a + 1) % kAround;
    const auto add = [&](int i, int j, int k) {
      if (side < 0) std::swap(j, k);
      for (const int v : {i, j, k}) part.triangles.push_back(static_cast<std::uint32_t>(v));
    };
    add(0, 1 + a, 1 + next);
    for (int r = 1; r < kRings; ++r) {
      const int inner = 1 + (r - 1) * kAround, outer = 1 + r * kAround;
      add(inner + a, outer + a, outer + next);
      add(inner + a, outer + next, inner + next);
    }
  }
  part.uvs.assign(static_cast<std::size_t>(count), Vector2f(0.5f, 0.5f));
  part.tints = Points::Ones(count, 3);
  return part;
}

}  // namespace

std::size_t glasses_count() { return kStyles.size(); }
const wchar_t* glasses_name(std::size_t index) { return kStyles.at(index).name; }

Glasses build_glasses(std::size_t index, const Face& face) {
  const GlassesStyle& style = kStyles.at(index);
  const Fit at = fit(style, face);
  const float inner = at.lens.x() - style.half.x(), outer = at.lens.x() + style.half.x();
  const auto front = [&](const Vector3f& p) {
    const float x = std::abs(p.x());
    const float edge = std::abs(outline(style, {x - at.lens.x(), p.y() - at.lens.y()}) - style.rim) - style.rim;
    float d = cut(edge, std::abs(p.z() - at.depth(x)) - (style.rim + 0.0005f), 0.0012f);
    const Vector3f h(x, p.y(), p.z());
    const Vector3f middle(0, at.lens.y() + 0.0065f, at.front + 0.0010f), end(inner - style.rim, at.lens.y() + 0.0035f, at.depth(inner));
    d = join(d, limb(h, middle, end, 1.15f * style.rim, 1.15f * style.rim), 0.0015f);
    return join(d, limb(h, {outer + style.rim, at.arm[0].y(), at.depth(outer)}, at.arm[0], 1.25f * style.rim, 1.25f * style.rim), 0.0015f);
  };
  const auto arms = [&](const Vector3f& p) {
    const Vector3f h(std::abs(p.x()), p.y(), p.z());
    float d = 1;
    for (std::size_t i = 0; i + 1 < at.arm.size(); ++i) d = std::min(d, limb(h, at.arm[i], at.arm[i + 1], kTemple, kTemple));
    return d;
  };
  Glasses result;
  const auto add = [&](const Sdf& shape, const Vector3f& low, const Vector3f& high, float cell) {
    ModelPart part = mesh_sdf(shape, [](const Vector3f&) { return 1.0f; }, low, high, cell);
    part.texture = cv::Mat(1, 1, CV_8UC3, cv::Scalar(style.bgr * 255.0f));
    part.surface = style.surface;
    result.parts.push_back(std::move(part));
  };
  const float wide = at.arm[0].x() + 0.004f, tall = style.half.y() + 0.006f;
  add(front, {-wide, at.lens.y() - tall, at.depth(wide) - 0.006f}, {wide, at.lens.y() + tall, at.front + 0.006f}, 0.00065f);
  Vector3f low = at.arm[0], high = at.arm[0];
  for (const Vector3f& p : at.arm) {
    low = low.cwiseMin(p);
    high = high.cwiseMax(p);
  }
  low.array() -= 0.004f;
  high.array() += 0.004f;
  add(arms, low, high, 0.0010f);
  add(arms, {-high.x(), low.y(), low.z()}, {-low.x(), high.y(), high.z()}, 0.0010f);
  for (const float side : {1.0f, -1.0f}) result.parts.push_back(lens(style, at, side));
  for (ModelPart& part : result.parts) {
    part.name = "glasses";
    part.weights = JointWeights::Zero(part.positions.rows(), kJointCount);
    part.weights.col(kHead).setOnes();
  }
  return result;
}

}  // namespace cloneface
