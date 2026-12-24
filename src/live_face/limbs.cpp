#include "live_face/limbs.h"

#include <algorithm>
#include <cmath>
#include <opencv2/core.hpp>

#include "live_face/noise.h"

namespace cloneface {
namespace {

using Eigen::Matrix3f;
using Eigen::Matrix4f;
using Eigen::Quaternionf;
using Eigen::Vector3f;

constexpr float kLift = 0.70f;  // มุมที่กางแขนตอนปั้น (เรเดียน)
enum ArmMatrix { kShoulderHalf, kUpper, kForearm, kTwist, kHand, kFirstFinger };

Vector3f mirrored(const Vector3f& p) { return {-p.x(), p.y(), p.z()}; }
Quaternionf mirrored(const Quaternionf& q) { return {q.w(), q.x(), -q.y(), -q.z()}; }

ArmSkeleton left_skeleton() {
  ArmSkeleton s;
  s.shoulder = {0.160f, 0.082f, -0.014f};
  s.elbow = {0.226f, -0.175f, -0.028f};
  s.wrist = {0.250f, -0.405f, 0.026f};
  Matrix3f axes;
  axes.col(0) = Vector3f(0.04f, -1.0f, 0.13f).normalized();
  axes.col(1) = (Vector3f::UnitZ() - axes(2, 0) * axes.col(0)).normalized();
  axes.col(2) = axes.col(0).cross(axes.col(1));
  // ตำแหน่งในแกนของมือ: ไปทางปลายนิ้ว ไปทางนิ้วชี้ ออกจากฝ่ามือ
  struct Finger {
    Vector3f root;
    float splay;
    std::array<float, 3> lengths;
  };
  const std::array<Finger, 4> fingers = {{
      {{0.0850f, 0.0255f, 0.000f}, 0.09f, {0.0400f, 0.0240f, 0.0205f}},
      {{0.0880f, 0.0045f, -0.001f}, 0.01f, {0.0440f, 0.0275f, 0.0215f}},
      {{0.0835f, -0.0155f, 0.000f}, -0.08f, {0.0405f, 0.0255f, 0.0212f}},
      {{0.0755f, -0.0340f, 0.003f}, -0.19f, {0.0320f, 0.0190f, 0.0185f}},
  }};
  const auto place = [&](const Vector3f& local) { return Vector3f(s.wrist + axes * local); };
  Vector3f thumb(0.020f, 0.024f, 0.009f);
  s.fingers[0][0] = place(thumb);
  thumb += 0.044f * Vector3f(0.62f, 0.68f, 0.38f).normalized();
  s.fingers[0][1] = place(thumb);
  thumb += 0.033f * Vector3f(0.84f, 0.47f, 0.26f).normalized();
  s.fingers[0][2] = place(thumb);
  thumb += 0.026f * Vector3f(0.92f, 0.34f, 0.18f).normalized();
  s.fingers[0][3] = place(thumb);
  for (std::size_t f = 0; f < fingers.size(); ++f) {
    Vector3f at = fingers[f].root;
    s.fingers[f + 1][0] = place(at);
    for (std::size_t b = 0; b < 3; ++b) {
      const float bend = 0.05f + 0.05f * static_cast<float>(b);  // งอเล็กน้อยเหมือนมือที่ไม่เกร็ง
      at += fingers[f].lengths[b] * Vector3f(std::cos(bend) * std::cos(fingers[f].splay), std::sin(fingers[f].splay), std::sin(bend));
      s.fingers[f + 1][b + 1] = place(at);
    }
  }
  s.hand_axes = hand_axes(s.wrist, s.fingers[2][0], s.fingers[1][0], s.fingers[4][0], kLeftSide);
  return s;
}

ArmSkeleton right_skeleton() {
  ArmSkeleton s = arm_skeleton(kLeftSide);
  s.shoulder = mirrored(s.shoulder);
  s.elbow = mirrored(s.elbow);
  s.wrist = mirrored(s.wrist);
  for (auto& finger : s.fingers) {
    for (Vector3f& joint : finger) joint = mirrored(joint);
  }
  s.hand_axes.row(0) *= -1;
  return s;
}

// ข้อต่อทุกข้อหมุนไปเท่าไรจากท่าห้อยแขน และไปอยู่ที่ไหน
struct Chain {
  Quaternionf upper, forearm, twist, hand;
  std::array<Quaternionf, kFingers * kFingerBones> fingers;
  ArmSkeleton at;
};

Chain follow(Side side, const ArmPose& pose) {
  const ArmSkeleton& rest = arm_skeleton(side);
  Chain chain;
  chain.at = rest;
  chain.upper = pose.upper;
  chain.at.elbow = rest.shoulder + chain.upper * (rest.elbow - rest.shoulder);
  chain.forearm = chain.upper * pose.forearm;
  chain.at.wrist = chain.at.elbow + chain.forearm * (rest.wrist - rest.elbow);
  // การบิดข้อมือกระจายครึ่งหนึ่งไปที่กลางแขนท่อนล่าง
  const Vector3f axis = (rest.wrist - rest.elbow).normalized();
  const float turn = std::remainder(2 * std::atan2(pose.hand.vec().dot(axis), pose.hand.w()), 2 * static_cast<float>(EIGEN_PI));
  chain.twist = chain.forearm * Eigen::AngleAxisf(turn / 2, axis);
  chain.hand = chain.forearm * pose.hand;
  chain.at.hand_axes = chain.hand * rest.hand_axes;
  for (std::size_t f = 0; f < kFingers; ++f) {
    Quaternionf turned = chain.hand;
    chain.at.fingers[f][0] = chain.at.wrist + turned * (rest.fingers[f][0] - rest.wrist);
    for (std::size_t b = 0; b < kFingerBones; ++b) {
      turned = turned * pose.fingers[f * kFingerBones + b];
      chain.fingers[f * kFingerBones + b] = turned;
      chain.at.fingers[f][b + 1] = chain.at.fingers[f][b] + turned * (rest.fingers[f][b + 1] - rest.fingers[f][b]);
    }
  }
  return chain;
}

Quaternionf lift(Side side) { return Quaternionf(Eigen::AngleAxisf(side == kLeftSide ? kLift : -kLift, Vector3f::UnitZ())); }

float segment_distance(const Vector3f& p, const Vector3f& a, const Vector3f& b) {
  const Vector3f axis = b - a;
  return (p - a - std::clamp((p - a).dot(axis) / axis.squaredNorm(), 0.0f, 1.0f) * axis).norm();
}

float packed(float index, float weight) { return index + std::clamp(weight, 0.0f, 1.0f) * kLimbShare; }

// ลำดับข้อต่อเป็นเลขต่อเนื่อง 0 ลำตัว, 1 ครึ่งไหล่, 2 ต้นแขน, 3 ปลายแขน, 4 ครึ่งบิด, 5 มือ ค่าระหว่างกลางคือผสมสองข้อ
Eigen::Vector4f follow_two(float stage, int base) {
  const float low = std::floor(stage);
  const float high_share = stage - low;
  const auto index = [&](float s) { return s < 0.5f ? 0.0f : static_cast<float>(base) + s - 1; };
  return {packed(index(low), low < 0.5f ? 0.0f : 1 - high_share), packed(index(low + 1), high_share), 0, 0};
}

Eigen::Vector4f weights_at(const Vector3f& position, float from_torso) {
  const Side side = position.x() >= 0 ? kLeftSide : kRightSide;
  const int base = side == kLeftSide ? 0 : kArmMatrices;
  const ArmSkeleton& s = arm_skeleton(kLeftSide);
  const Vector3f p = hanging({std::abs(position.x()), position.y(), position.z()});
  const float from_arm = std::min(segment_distance(p, s.shoulder, s.elbow) - 0.045f, segment_distance(p, s.elbow, s.wrist) - 0.03f);

  // นิ้วที่ใกล้ที่สุด
  std::size_t nearest = 0;
  std::array<float, kFingers> away;
  away.fill(1e9f);
  for (std::size_t f = 0; f < kFingers; ++f) {
    for (std::size_t b = 0; b < kFingerBones; ++b) away[f] = std::min(away[f], segment_distance(p, s.fingers[f][b], s.fingers[f][b + 1]));
    if (away[f] < away[nearest]) nearest = f;
  }
  const float reach = away[nearest];
  constexpr float kFingerReach = 0.06f;  // เท้าและกางเกงอยู่เลยปลายนิ้วไปทางเดียวกัน แต่ไม่ใช่นิ้ว
  const auto& finger = s.fingers[nearest];
  const auto past = [&](std::size_t joint, float before, float after) {
    const Vector3f next = (finger[joint + 1] - finger[joint]).normalized();
    const Vector3f previous = joint == 0 ? next : Vector3f((finger[joint] - finger[joint - 1]).normalized());
    return smooth(before, after, (p - finger[joint]).dot((next + previous).normalized()));
  };
  float bend = nearest == 0 ? past(0, -0.012f, 0.022f) * (1 - smooth(0.014f, 0.026f, reach) * (1 - past(0, 0.022f, 0.044f))) : past(0, -0.013f, 0.008f);
  if (bend > 0.999f) bend += past(1, -0.009f, 0.009f);
  if (bend > 1.999f) bend += past(2, -0.007f, 0.007f);
  if (bend > 0 && reach < kFingerReach) {
    const float low = std::min(std::floor(bend), 2.0f);
    const float share = bend - low;
    const auto first_of = [base](std::size_t f) { return static_cast<float>(base + kFirstFinger + static_cast<int>(f) * kFingerBones); };
    const float first = first_of(nearest);
    const float before = low < 0.5f ? static_cast<float>(base + kHand) : first + low - 1;
    if (bend < 1.001f && nearest > 0) {
      // พังผืดระหว่างนิ้วตามทั้งสองนิ้ว ไม่ฉีกเมื่อนิ้วข้างกันงอไม่เท่ากัน
      const std::size_t next = nearest == 1 ? 2 : nearest == 4 || away[nearest - 1] < away[nearest + 1] ? nearest - 1 : nearest + 1;
      const float between = 0.5f * smooth(0.010f, 0.0f, away[next] - reach);
      const float turned = std::min(bend, 1.0f);
      return {packed(static_cast<float>(base + kHand), 1 - turned), packed(first, turned * (1 - between)), packed(first_of(next), turned * between), 0};
    }
    return {packed(before, 1 - share), packed(first + low, share), 0, 0};
  }

  const float on_arm = smooth(-0.045f, 0.045f, from_torso - from_arm) * (1 - smooth(0.07f, 0.13f, from_arm));
  if (on_arm < 0.999f) return follow_two(2 * on_arm, base);
  const Vector3f upper = (s.elbow - s.shoulder).normalized(), lower = (s.wrist - s.elbow).normalized();
  const float along = (p - s.elbow).dot(lower) / (s.wrist - s.elbow).norm();
  const float stage = 2 + smooth(-0.036f, 0.036f, (p - s.elbow).dot((upper + lower).normalized())) + smooth(0.25f, 0.62f, along) + smooth(0.68f, 1.02f, along);
  return follow_two(std::min(stage, 4.9999f), base);
}

}  // namespace

const ArmSkeleton& arm_skeleton(Side side) {
  static const ArmSkeleton left = left_skeleton();
  if (side == kLeftSide) return left;
  static const ArmSkeleton right = right_skeleton();
  return right;
}

Matrix3f hand_axes(const Vector3f& wrist, const Vector3f& middle, const Vector3f& index, const Vector3f& little, Side side) {
  Matrix3f axes;
  axes.col(0) = (middle - wrist).normalized();
  const Vector3f across = index - little;
  axes.col(1) = (across - across.dot(axes.col(0)) * axes.col(0)).normalized();
  axes.col(2) = axes.col(0).cross(axes.col(1)) * (side == kLeftSide ? 1.0f : -1.0f);
  return axes;
}

ArmPose resting_arm(Side side) {
  static const ArmPose left = [] {
    ArmPose pose;
    const ArmSkeleton& s = arm_skeleton(kLeftSide);
    const Vector3f fold = s.hand_axes.col(2).cross(s.hand_axes.col(0)) * -1;  // หมุนนิ้วเข้าหาฝ่ามือ
    pose.hand = Eigen::AngleAxisf(0.25f, s.hand_axes.col(0));             // ฝ่ามือหันเข้าหาตัว
    constexpr float kCurl[kFingers][kFingerBones] = {{0.02f, 0.12f, 0.16f}, {0.16f, 0.26f, 0.12f}, {0.24f, 0.32f, 0.16f}, {0.30f, 0.38f, 0.20f}, {0.34f, 0.42f, 0.22f}};
    for (std::size_t f = 0; f < kFingers; ++f) {
      for (std::size_t b = 0; b < kFingerBones; ++b) {
        pose.fingers[f * kFingerBones + b] = Eigen::AngleAxisf(kCurl[f][b], fold);
      }
    }
    return pose;
  }();
  if (side == kLeftSide) return left;
  ArmPose right;
  right.hand = mirrored(left.hand);
  for (std::size_t i = 0; i < left.fingers.size(); ++i) right.fingers[i] = mirrored(left.fingers[i]);
  return right;
}

LimbPose resting_limbs() { return {resting_arm(kLeftSide), resting_arm(kRightSide)}; }

ArmPose blend(const ArmPose& from, const ArmPose& to, float amount) {
  ArmPose pose;
  pose.upper = from.upper.slerp(amount, to.upper);
  pose.forearm = from.forearm.slerp(amount, to.forearm);
  pose.hand = from.hand.slerp(amount, to.hand);
  for (std::size_t i = 0; i < pose.fingers.size(); ++i) pose.fingers[i] = from.fingers[i].slerp(amount, to.fingers[i]);
  return pose;
}

ArmSkeleton posed(Side side, const ArmPose& pose) { return follow(side, pose).at; }

std::array<Matrix4f, kLimbMatrices> limb_matrices(const LimbPose& pose) {
  std::array<Matrix4f, kLimbMatrices> result;
  for (const Side side : {kLeftSide, kRightSide}) {
    const Chain chain = follow(side, pose[side]);
    const ArmSkeleton& rest = arm_skeleton(side);
    const Quaternionf lower = lift(side).conjugate();
    Matrix4f* out = &result[static_cast<std::size_t>(side * kArmMatrices)];
    const auto put = [&](int index, const Quaternionf& turn, const Vector3f& joint, const Vector3f& place) {
      const Vector3f sculpted = rest.shoulder + lift(side) * (joint - rest.shoulder);
      out[index].setIdentity();
      out[index].topLeftCorner<3, 3>() = turn.toRotationMatrix();
      out[index].topRightCorner<3, 1>() = place - turn * sculpted;
    };
    put(kShoulderHalf, Quaternionf::Identity().slerp(0.5f, chain.upper * lower), rest.shoulder, rest.shoulder);
    put(kUpper, chain.upper * lower, rest.shoulder, rest.shoulder);
    put(kForearm, chain.forearm * lower, rest.elbow, chain.at.elbow);
    put(kTwist, chain.twist * lower, rest.elbow, chain.at.elbow);
    put(kHand, chain.hand * lower, rest.wrist, chain.at.wrist);
    for (std::size_t f = 0; f < kFingers; ++f) {
      for (std::size_t b = 0; b < kFingerBones; ++b) {
        const std::size_t i = f * kFingerBones + b;
        put(kFirstFinger + static_cast<int>(i), chain.fingers[i] * lower, rest.fingers[f][b], chain.at.fingers[f][b]);
      }
    }
  }
  return result;
}

Vector3f hanging(const Vector3f& p) {
  static const Matrix3f turn = Eigen::AngleAxisf(-kLift, Vector3f::UnitZ()).toRotationMatrix();
  static const Vector3f shoulder = arm_skeleton(kLeftSide).shoulder;
  return shoulder + turn * (p - shoulder);
}

Vector3f lifted(const Vector3f& p) {
  const Vector3f shoulder = arm_skeleton(kLeftSide).shoulder;
  return shoulder + lift(kLeftSide) * (p - shoulder);
}

LimbWeights limb_weights(const Points& positions, const std::function<float(const Vector3f&)>& torso) {
  LimbWeights result(positions.rows(), 4);
  cv::parallel_for_({0, static_cast<int>(positions.rows())}, [&](const cv::Range& range) {
    for (int i = range.start; i < range.end; ++i) {
      const Vector3f p = positions.row(i).transpose();
      result.row(i) = weights_at(p, torso(p)).transpose();
    }
  });
  return result;
}

}  // namespace cloneface
