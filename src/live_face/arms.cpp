#include "live_face/arms.h"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>

namespace cloneface {
namespace {

using Eigen::Matrix3f;
using Eigen::Quaternionf;
using Eigen::Vector3f;

constexpr Eigen::Index kMeasures = 3 + 6 + 3 * kFingers * kFingerBones;
constexpr float kHold = 0.30f;        // หายจากภาพไม่ถึงเท่านี้ค้างท่าเดิมไว้
constexpr float kRaise = 0.10f;       // เวลาที่ยกแขนตามเมื่อเริ่มเห็นมือ
constexpr float kLower = 0.28f;       // เวลาที่ปล่อยแขนลงเมื่อมือหายไป
constexpr float kFollow = 0.030f;     // เวลาที่ไล่ตามค่าจากกล้องระหว่างสองภาพ
constexpr float kMaxFingerBend = 1.75f;
// จุดหมุนหลังคาง: ในหน้ามาตรฐานของ MediaPipe (ซม.) และในตัวละคร (เมตร) ห่างจากตาเท่ากัน
const Vector3f kNeckInFace(0, -4.4f, -5.5f), kNeck(0, 0.233f, 0.009f);

// แกนภาพ (y ลง, z ออกจากกล้อง) เป็นแกนตัวละคร (y ขึ้น, z เข้าหากล้อง)
Vector3f to_actor(const Vector3f& p) { return {p.x(), -p.y(), -p.z()}; }

// มืออยู่ตรงไหนหน้ากล้อง จึงฉายจุดสามมิติลงตรงกับจุดในภาพที่สุด
Vector3f locate(const HandObservation& hand, cv::Size image) {
  const float focal = static_cast<float>(image.height) / 2 / std::tan(kVerticalFov / 2);
  Matrix3f normal = Matrix3f::Zero();
  Vector3f right = Vector3f::Zero();
  for (std::size_t i = 0; i < kHandPoints; ++i) {
    const float u = (hand.points[i].x - static_cast<float>(image.width) / 2) / focal;
    const float v = (hand.points[i].y - static_cast<float>(image.height) / 2) / focal;
    const Vector3f& w = hand.world[i];
    for (const auto& [row, value] : {std::pair{Vector3f(1, 0, -u), u * w.z() - w.x()}, std::pair{Vector3f(0, 1, -v), v * w.z() - w.y()}}) {
      normal += row * row.transpose();
      right += row * value;
    }
  }
  return normal.ldlt().solve(right);
}

Quaternionf turn_to(const Vector3f& from, const Vector3f& to) { return Quaternionf::FromTwoVectors(from, to); }

// ระยะที่ต้องดันจุดออกมาให้พ้นทรงรี ศูนย์เมื่ออยู่นอกแล้ว
Vector3f push_out(const Vector3f& p, const Vector3f& center, const Vector3f& radii) {
  const Vector3f q = p - center;
  const float inside = (q.array() / radii.array()).matrix().norm();
  if (inside >= 1) return Vector3f::Zero();
  Vector3f away = (q.array() / radii.array().square()).matrix();
  away.z() = std::max(away.z(), 0.0f) + 0.35f * away.norm() + 1e-3f;  // มือมาจากด้านหน้า จึงดันกลับไปด้านหน้า
  return away.normalized() * (1 - inside) * radii.minCoeff();
}

// หาท่าต้นแขนและปลายแขนที่ข้อมือไปถึง goal โดยศอกตกลงและกางออกเล็กน้อย
void bend(Side side, const Vector3f& goal, ArmPose& pose) {
  const ArmSkeleton& rest = arm_skeleton(side);
  const Vector3f upper = rest.elbow - rest.shoulder, lower = rest.wrist - rest.elbow;
  const float a = upper.norm(), b = lower.norm();
  const Vector3f line = goal - rest.shoulder;
  const float distance = std::clamp(line.norm(), 0.35f * a, 0.998f * (a + b));
  const Vector3f direction = line.normalized();
  const Vector3f hint(side == kLeftSide ? 0.55f : -0.55f, -1.0f, -0.35f);
  const Vector3f outward = (hint - hint.dot(direction) * direction).normalized();
  const float cosine = std::clamp((a * a + distance * distance - b * b) / (2 * a * distance), -1.0f, 1.0f);
  const Vector3f elbow = a * (cosine * direction + std::sqrt(1 - cosine * cosine) * outward);
  pose.upper = turn_to(upper, elbow);
  const Quaternionf lifted = turn_to(pose.upper * lower, distance * direction - elbow) * pose.upper;
  pose.forearm = pose.upper.conjugate() * lifted;
}

}  // namespace

Eigen::ArrayXf measure_hand(const HandObservation& hand, Side side, const Vector3f& neck, cv::Size image) {
  Eigen::ArrayXf result(kMeasures);
  const auto at = [&](std::size_t i) { return to_actor(hand.world[i]); };
  const Vector3f wrist = to_actor(hand.world[0] + locate(hand, image));
  result.head<3>() = kNeck + wrist - neck;
  const Matrix3f axes = hand_axes(at(0), at(9), at(5), at(17), side);
  result.segment<3>(3) = axes.col(0);
  result.segment<3>(6) = axes.col(1);
  for (std::size_t bone = 0; bone < kFingers * kFingerBones; ++bone) {
    const std::size_t root = 1 + bone / kFingerBones * 4 + bone % kFingerBones;
    result.segment<3>(9 + 3 * static_cast<Eigen::Index>(bone)) = axes.transpose() * (at(root + 1) - at(root)).normalized();
  }
  return result;
}

ArmPose reach(Side side, const Eigen::ArrayXf& measured) {
  const ArmSkeleton& rest = arm_skeleton(side);
  Matrix3f axes;
  axes.col(0) = measured.segment<3>(3).matrix().normalized();
  const Vector3f across = measured.segment<3>(6).matrix();
  axes.col(1) = (across - across.dot(axes.col(0)) * axes.col(0)).normalized();
  axes.col(2) = axes.col(0).cross(axes.col(1)) * (side == kLeftSide ? 1.0f : -1.0f);
  const Quaternionf hand(Matrix3f(axes * rest.hand_axes.transpose()));

  ArmPose pose;
  for (std::size_t f = 0; f < kFingers; ++f) {
    Quaternionf turned = Quaternionf::Identity();  // หมุนไปแล้วเท่าไรในแกนของมือท่าห้อยแขน
    for (std::size_t b = 0; b < kFingerBones; ++b) {
      const std::size_t bone = f * kFingerBones + b;
      const Vector3f seen = rest.hand_axes * measured.segment<3>(9 + 3 * static_cast<Eigen::Index>(bone)).matrix();
      Eigen::AngleAxisf step(turn_to(turned * (rest.fingers[f][b + 1] - rest.fingers[f][b]), seen));
      step.angle() = std::min(step.angle(), kMaxFingerBend);
      const Quaternionf next = Quaternionf(step) * turned;
      pose.fingers[bone] = turned.conjugate() * next;
      turned = next;
    }
  }

  // มือทะลุหน้าหรือตัวได้เพราะระยะจากกล้องเดียวคลาดเคลื่อน จึงดันออกมาจนแตะพอดี
  Vector3f wrist = measured.head<3>().matrix();
  for (int round = 0; round < 8; ++round) {
    bend(side, wrist, pose);
    pose.hand = (pose.upper * pose.forearm).conjugate() * hand;
    const ArmSkeleton at = posed(side, pose);
    Vector3f push = push_out(at.wrist, {0, -0.14f, -0.01f}, {0.21f, 0.34f, 0.17f});
    const auto keep = [&](const Vector3f& joint) {
      const Vector3f out = push_out(joint, {0, 0.300f, 0.005f}, {0.092f, 0.135f, 0.128f});
      if (out.squaredNorm() > push.squaredNorm()) push = out;
    };
    keep(at.wrist);
    for (const auto& finger : at.fingers) {
      for (const Vector3f& joint : finger) keep(joint);
    }
    if (push.squaredNorm() < 1e-8f) break;
    wrist = at.wrist + push;
  }
  return pose;
}

void ArmPerformer::observe(const std::vector<HandObservation>& hands, const std::optional<FaceObservation>& face,
                           cv::Size image, double seconds) {
  const auto dt = static_cast<float>(std::clamp(seconds - observed_, 0.005, 0.1));
  observed_ = seconds;
  if (face) {
    const Vector3f neck = (face->pose * kNeckInFace.homogeneous()).head<3>() / 100;
    neck_ = neck_ ? Vector3f(*neck_ + 0.35f * (neck - *neck_)) : neck;
  }
  if (!neck_) return;

  // แต่ละข้างใช้มือที่มั่นใจที่สุด ถ้าโมเดลบอกว่าเป็นข้างเดียวกันทั้งคู่ มือที่อยู่ซ้ายกว่าคือข้างซ้าย
  std::array<const HandObservation*, 2> chosen{};
  if (hands.size() == 2 && hands[0].left == hands[1].left) {
    const bool first_is_left = hands[0].points[9].x > hands[1].points[9].x;  // ภาพไม่กลับกระจก
    chosen = {&hands[first_is_left ? 0 : 1], &hands[first_is_left ? 1 : 0]};
  } else {
    for (const HandObservation& hand : hands) chosen[hand.left ? kLeftSide : kRightSide] = &hand;
  }
  for (const Side side : {kLeftSide, kRightSide}) {
    if (!chosen[side]) continue;
    Arm& arm = arms_[side];
    if (seconds - arm.seen > kHold) arm.filter.reset();
    arm.seen = seconds;
    arm.target = arm.filter(measure_hand(*chosen[side], side, *neck_, image), dt);
  }
}

LimbPose ArmPerformer::pose(double seconds) {
  const auto dt = static_cast<float>(std::clamp(seconds - posed_, 0.0, 0.1));
  posed_ = seconds;
  LimbPose result = resting_limbs();
  for (const Side side : {kLeftSide, kRightSide}) {
    Arm& arm = arms_[side];
    if (arm.target.size() == 0) continue;
    const bool visible = seconds - arm.seen < kHold;
    if (arm.share < 0.02f && visible) arm.shown = arm.target;
    arm.share += ((visible ? 1.0f : 0.0f) - arm.share) * (1 - std::exp(-dt / (visible ? kRaise : kLower)));
    arm.shown += (arm.target - arm.shown) * (1 - std::exp(-dt / kFollow));
    if (arm.share > 0.005f) result[side] = blend(result[side], reach(side, arm.shown), arm.share);
  }
  return result;
}

}  // namespace cloneface
