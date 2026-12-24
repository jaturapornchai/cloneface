#include "live_face/hand_shape.h"

#include <algorithm>
#include <array>
#include <cmath>

#include "live_face/limbs.h"
#include "live_face/noise.h"
#include "live_face/sdf.h"

namespace cloneface {
namespace {

using Eigen::Vector2f;
using Eigen::Vector3f;
using namespace sdf;

// ทุกอย่างคิดในแกนของมือ: x ไปปลายนิ้ว, y ไปทางนิ้วชี้, z ออกจากฝ่ามือ จุดเริ่มอยู่ที่ข้อมือ
struct Bone {
  Vector3f from, along, side, pad;  // pad คือทิศที่แผ่นเนื้อนิ้วหันไป
  float length;
};
using Finger = std::array<Bone, kFingerBones>;

constexpr float kTipRound = 0.0085f;

const std::array<Finger, kFingers>& fingers() {
  static const std::array<Finger, kFingers> all = [] {
    const ArmSkeleton& s = arm_skeleton(kLeftSide);
    const auto local = [&](const Vector3f& p) { return Vector3f(s.hand_axes.transpose() * (p - s.wrist)); };
    std::array<Finger, kFingers> result;
    for (std::size_t f = 0; f < kFingers; ++f) {
      const Vector3f pad = f == 0 ? Vector3f(0.26f, -0.46f, 0.80f) : Vector3f(0, 0, 1);  // นิ้วโป้งหันเข้าหานิ้วอื่น
      for (std::size_t b = 0; b < kFingerBones; ++b) {
        Bone& bone = result[f][b];
        bone.from = local(s.fingers[f][b]);
        const Vector3f to = local(s.fingers[f][b + 1]);
        bone.length = (to - bone.from).norm();
        bone.along = (to - bone.from) / bone.length;
        bone.pad = (pad - pad.dot(bone.along) * bone.along).normalized();
        bone.side = bone.pad.cross(bone.along);
      }
    }
    return result;
  }();
  return all;
}

// ครึ่งความกว้าง ความหนาฝั่งแผ่นเนื้อ และความหนาฝั่งหลังนิ้ว (มม.) ที่ระยะ 0, 0.5, 1, ... ข้อ
struct Section {
  float side, pad, back;
};
constexpr std::array<Section, 7> kFinger = {{{9.2f, 9.4f, 8.6f}, {8.7f, 8.9f, 7.4f}, {8.9f, 7.7f, 7.9f}, {8.1f, 7.9f, 6.6f}, {8.0f, 6.8f, 6.5f}, {7.9f, 7.5f, 5.5f}, {7.2f, 6.4f, 4.8f}}};
constexpr std::array<Section, 7> kThumb = {{{12.0f, 12.0f, 9.0f}, {11.6f, 11.5f, 9.0f}, {10.8f, 10.2f, 9.2f}, {9.7f, 9.3f, 7.9f}, {10.4f, 8.6f, 8.2f}, {10.6f, 9.3f, 6.6f}, {9.4f, 7.6f, 5.6f}}};
constexpr std::array<float, kFingers> kSize = {0.98f, 0.97f, 1.0f, 0.95f, 0.83f};

Section section_at(std::size_t finger, float station) {
  const auto& table = finger == 0 ? kThumb : kFinger;
  const float at = std::clamp(station * 2, 0.0f, 5.999f);
  const auto low = static_cast<std::size_t>(at);
  const float t = at - static_cast<float>(low), share = t * t * (3 - 2 * t), scale = 0.001f * kSize[finger];
  const auto mix = [&](float a, float b) { return scale * (a + (b - a) * share); };
  return {mix(table[low].side, table[low + 1].side), mix(table[low].pad, table[low + 1].pad), mix(table[low].back, table[low + 1].back)};
}

struct Near {
  float distance = 1;
  std::size_t finger = 0;
  float station = 0;       // 1 คือข้อกลาง 2 คือข้อปลาย
  float side = 0, pad = 0;  // -1 ถึง 1 รอบนิ้ว
};

Near finger_at(std::size_t f, const Vector3f& q) {
  Near best;
  best.finger = f;
  for (std::size_t b = 0; b < kFingerBones; ++b) {
    const Bone& bone = fingers()[f][b];
    const Vector3f from = q - bone.from;
    const float along = from.dot(bone.along);
    const float end = bone.length - (b + 1 == kFingerBones ? kTipRound * kSize[f] : 0.0f);
    const float at = std::clamp(along, 0.0f, end), station = static_cast<float>(b) + at / bone.length;
    const Section size = section_at(f, station);
    const float side = from.dot(bone.side) / size.side;
    const float out = from.dot(bone.pad), depth = out > 0 ? size.pad : size.back;
    const Vector3f around(side, out / depth, (along - at) / (kTipRound * kSize[f]));
    const Vector3f slope(around.x() / size.side, around.y() / depth, around.z() / (kTipRound * kSize[f]));
    const float k = around.norm();
    const float distance = k < 1e-4f ? -std::min(size.side, depth) : k * (k - 1) / slope.norm();
    if (distance < best.distance) {
      best.distance = distance;
      best.station = station + std::max(0.0f, along - end) / bone.length;
      best.side = around.x() / std::max(k, 1e-4f);
      best.pad = around.y() / std::max(k, 1e-4f);
    }
  }
  return best;
}

struct Shape {
  float distance;
  Near near;
};

// แท่งที่หน้าตัดแบน ใช้กับข้อมือ
float flat_limb(const Vector3f& q, float length, float wide, float thick) {
  const Vector3f p(q.x() - std::clamp(q.x(), -0.004f, length), q.y() * thick / wide, q.z());
  return (p.norm() - thick) * 0.85f;
}

Shape shape_at(const Vector3f& q) {
  const auto& all = fingers();
  float d = flat_limb(q, 0.022f, 0.0275f, 0.0205f);
  // กระดูกฝ่ามือสี่แท่งแผ่จากข้อมือ
  for (std::size_t f = 1; f < kFingers; ++f) {
    const Vector3f& knuckle = all[f][0].from;
    const Vector3f base(0.020f, 0.52f * knuckle.y(), 0.0005f);
    d = join(d, limb(q, base, knuckle, 0.0150f, f == 4 ? 0.0092f : 0.0104f), 0.016f);
  }
  // เนินโคนนิ้วโป้ง เนินฝั่งนิ้วก้อย และแผ่นเนื้อใต้โคนนิ้ว
  const Vector3f& thumb = all[0][1].from;
  d = join(d, limb(q, {0.024f, 0.013f, 0.0065f}, thumb - Vector3f(0.006f, 0.008f, 0), 0.0165f, 0.0118f), 0.016f);
  d = join(d, limb(q, {0.024f, -0.015f, 0.0050f}, {0.062f, -0.0285f, 0.0035f}, 0.0145f, 0.0108f), 0.014f);
  d = join(d, limb(q, all[1][0].from + Vector3f(0.004f, -0.002f, 0.003f), all[4][0].from + Vector3f(0.006f, 0.002f, 0.001f), 0.0088f, 0.0076f), 0.012f);
  // เนื้อระหว่างนิ้วโป้งกับนิ้วชี้
  d = join(d, limb(q, {0.044f, 0.024f, 0.001f}, {0.066f, 0.027f, 0.0005f}, 0.0085f, 0.0060f), 0.018f);

  Near near;
  for (std::size_t f = 0; f < kFingers; ++f) {
    const Near finger = finger_at(f, q);
    d = join(d, finger.distance, f == 0 ? 0.010f : 0.0040f);
    if (finger.distance < near.distance) near = finger;
  }
  // พังผืดระหว่างนิ้วยื่นเลยข้อโคนนิ้วออกไป นิ้วจึงแยกจากกันช้ากว่าข้อจริง
  for (std::size_t f = 1; f + 1 < kFingers; ++f) {
    const auto web = [&](std::size_t finger) { return Vector3f(all[finger][0].from + 0.36f * all[finger][0].length * all[finger][0].along + Vector3f(0, 0, 0.0012f)); };
    d = join(d, limb(q, web(f), web(f + 1), 0.0056f, 0.0056f), 0.0075f);
  }
  return {d, near};
}

float dent(float offset, float width) { return std::exp(-(offset * offset) / (width * width)); }

// ระยะจากจุดถึงเส้นหัก
template <std::size_t N>
float line_distance(const Vector2f& q, const std::array<Vector2f, N>& points) {
  float nearest = 1;
  for (std::size_t i = 0; i + 1 < N; ++i) {
    const Vector2f axis = points[i + 1] - points[i], from = q - points[i];
    nearest = std::min(nearest, (from - std::clamp(from.dot(axis) / axis.squaredNorm(), 0.0f, 1.0f) * axis).norm());
  }
  return nearest;
}

// ลายมือสามเส้นหลัก (0-1)
float palm_lines(const Vector3f& q) {
  const Vector2f at(q.x() + 0.0012f * noise(q * 90), q.y() + 0.0012f * noise(q * 90 + Vector3f(7, 0, 0)));
  static const std::array<Vector2f, 7> life = {{{0.0690f, 0.0330f}, {0.0655f, 0.0215f}, {0.0590f, 0.0120f}, {0.0480f, 0.0050f}, {0.0350f, 0.0015f}, {0.0220f, 0.0020f}, {0.0120f, 0.0050f}}};
  static const std::array<Vector2f, 6> head = {{{0.0690f, 0.0330f}, {0.0672f, 0.0210f}, {0.0640f, 0.0080f}, {0.0585f, -0.0050f}, {0.0510f, -0.0170f}, {0.0420f, -0.0270f}}};
  static const std::array<Vector2f, 6> heart = {{{0.0880f, 0.0150f}, {0.0800f, 0.0080f}, {0.0745f, -0.0030f}, {0.0710f, -0.0150f}, {0.0685f, -0.0270f}, {0.0670f, -0.0400f}}};
  static const std::array<Vector2f, 4> fate = {{{0.0180f, -0.0030f}, {0.0380f, -0.0050f}, {0.0560f, -0.0020f}, {0.0720f, 0.0020f}}};
  float line = dent(line_distance(at, life), 0.0010f);
  line = std::max(line, 0.9f * dent(line_distance(at, head), 0.0009f));
  line = std::max(line, 0.95f * dent(line_distance(at, heart), 0.0009f));
  line = std::max(line, 0.4f * dent(line_distance(at, fate), 0.0008f));
  return line;
}

// ความลึกของรอยพับ (0-1) ที่ข้อนิ้ว ฝั่งแผ่นเนื้อและฝั่งหลังนิ้ว
Vector2f finger_folds(const Near& near) {
  const Finger& finger = fingers()[near.finger];
  const auto offset = [&](float joint) {
    const auto b = static_cast<std::size_t>(std::clamp(near.station < joint ? joint - 1 : joint, 0.0f, 2.0f));
    return (near.station - joint) * finger[b].length;
  };
  const bool thumb = near.finger == 0;
  const float middle = offset(1) - 0.0016f * near.side * near.side, last = offset(2) - 0.0012f * near.side * near.side;
  float front = std::max(dent(last, 0.0008f), 0.45f * dent(last - 0.0024f, 0.0006f));
  front = std::max(front, thumb ? 0.6f * dent(middle, 0.0010f) : std::max(dent(middle - 0.0011f, 0.0008f), 0.85f * dent(middle + 0.0014f, 0.0008f)));
  if (!thumb) front = std::max(front, dent((near.station - 0.50f) * finger[0].length + 0.0015f * near.side * near.side, 0.0009f));
  float back = 0;
  for (int i = -2; i <= 2; ++i) {
    const float bow = 0.0016f * static_cast<float>(i) * (1 - 0.8f * near.side * near.side);
    if (!thumb) back = std::max(back, (1 - 0.24f * static_cast<float>(std::abs(i))) * dent(offset(1) - 1.25f * bow, 0.00065f));
    if (std::abs(i) < 2) back = std::max(back, (0.8f - 0.25f * static_cast<float>(std::abs(i))) * dent(offset(2) - bow, 0.00055f));
  }
  return {front * smooth(-0.35f, 0.25f, near.pad), back * smooth(-0.30f, -0.75f, near.pad)};
}

bool on_finger(const Near& near) { return near.station > (near.finger == 0 ? 0.8f : 0.36f); }

// เส้นเอ็นจากข้อมือไปข้อโคนนิ้ว และเส้นเลือดบนหลังมือ
Vector2f back_lines(const Vector3f& q) {
  if (q.z() > -0.002f) return {0, 0};
  float tendon = 0, vein = 0;
  for (std::size_t f = 1; f < kFingers; ++f) {
    const Vector3f& knuckle = fingers()[f][0].from;
    const float t = std::clamp((q.x() - 0.014f) / (knuckle.x() - 0.014f), 0.0f, 1.0f);
    tendon = std::max(tendon, smooth(0.15f, 0.8f, t) * smooth(knuckle.x() + 0.010f, knuckle.x(), q.x()) * dent(q.y() - (0.32f + 0.68f * t) * knuckle.y(), 0.0026f));
  }
  const float bend = 0.0045f * noise(q * 38) + 0.0018f * noise(q * 110);
  const float side = q.y() + bend;
  vein = std::max(dent(side - 0.016f + 0.10f * (q.x() - 0.04f), 0.0016f), dent(side + 0.006f - 0.22f * (q.x() - 0.03f), 0.0015f));
  vein = std::max(vein, dent(side + 0.021f + 0.12f * (q.x() - 0.05f), 0.0014f));
  return {tendon, vein * smooth(0.012f, 0.026f, q.x()) * smooth(0.082f, 0.062f, q.x())};
}

struct Nail {
  float from, length, half_width;
};
// from วัดจากข้อปลายนิ้ว
Nail nail_of(std::size_t f) {
  const float bone = fingers()[f][2].length, size = kSize[f] * (f == 0 ? 1.28f : 1.0f);
  const float length = 0.0112f * size;
  return {bone - length - 0.0006f, length, 0.0059f * size};
}

Vector3f to_hand(const Vector3f& p) {
  const ArmSkeleton& s = arm_skeleton(kLeftSide);
  return s.hand_axes.transpose() * (p - s.wrist);
}

}  // namespace

float hand_shape(const Vector3f& p) {
  const Vector3f q = to_hand(p);
  const float far_away = (q - Vector3f(0.09f, 0.01f, 0)).norm() - 0.13f;
  return far_away > 0.12f ? far_away : shape_at(q).distance;  // ไกลมือมาก ไม่ต้องคิดทีละนิ้ว
}

float glove_shape(const Vector3f& p, float thick) {
  const float d = hand_shape(p) - thick;
  if (std::abs(d) > 0.02f) return d;
  const Vector3f q = to_hand(p);
  float nearest = 1, second = 1, past_web = 0;
  for (std::size_t f = 1; f < kFingers; ++f) {
    const float distance = finger_at(f, q).distance;
    if (distance < nearest) {
      second = nearest;
      nearest = distance;
      const Bone& bone = fingers()[f][0];
      past_web = (q - bone.from).dot(bone.along) - 0.42f * bone.length;
    } else {
      second = std::min(second, distance);
    }
  }
  return cut(d, std::min(0.0011f - 0.5f * (second - nearest), past_web), 0.003f);
}

float hand_skin(const Vector3f& p) {
  const Vector3f q = to_hand(p);
  const float far_away = (q - Vector3f(0.09f, 0.01f, 0)).norm() - 0.13f;
  if (far_away > 0.12f) return far_away;
  const Shape shape = shape_at(q);
  float d = shape.distance;
  if (std::abs(d) > 0.004f) return d;
  const Near& near = shape.near;
  if (on_finger(near)) {
    const Vector2f folds = finger_folds(near);
    d += 0.00050f * folds.x() + 0.00026f * folds.y();
    // ขอบเนื้อรอบโคนเล็บนูนขึ้นเล็กน้อย
    const Bone& bone = fingers()[near.finger][2];
    const Vector3f from = q - bone.from;
    const Nail nail = nail_of(near.finger);
    if (from.dot(bone.pad) < 0 && from.dot(bone.along) > 0) {
      const float along = nail.from - from.dot(bone.along), side = std::abs(from.dot(bone.side)) - nail.half_width;
      d -= 0.00045f * dent(std::max(along, side) - 0.0010f, 0.0011f) * smooth(0.0f, -0.0035f, along - nail.length + 0.0045f);
    }
  } else {
    d += 0.00060f * palm_lines(q) * smooth(0.0045f, 0.0085f, q.z());
    const Vector2f lines = back_lines(q);
    d -= 0.0009f * lines.x() + 0.00040f * lines.y();
  }
  return d + 0.00016f * noise(q * 260) + 0.00035f * noise(q * 90);
}

Vector3f hand_tint(const Vector3f& p) {
  const Vector3f q = to_hand(p);
  if (q.x() < -0.05f || q.x() > 0.25f || std::abs(q.y()) > 0.12f || std::abs(q.z()) > 0.08f) return Vector3f::Ones();
  const Near near = shape_at(q).near;
  const bool finger = on_finger(near);
  const float start = smooth(-0.015f, 0.020f, q.x());
  const float palm = start * (finger ? smooth(-0.25f, 0.45f, near.pad) : smooth(-0.001f, 0.009f, q.z()));
  const auto mix = [](const Vector3f& tint, const Vector3f& to, float share) { return Vector3f(tint.cwiseProduct(Vector3f::Ones() + share * (to - Vector3f::Ones()))); };
  Vector3f tint = mix(Vector3f::Ones(), {1.06f, 1.015f, 1.035f}, palm);
  // เลือดฝาดเป็นปื้นๆ บนฝ่ามือ เนินมือแดงกว่ากลางฝ่ามือ
  const float blotch = 0.5f + 0.5f * noise(q * 70);
  tint = mix(tint, {0.90f, 0.89f, 1.00f}, palm * (0.25f + 0.55f * blotch) * (finger ? 0.6f : 0.35f + 0.65f * smooth(0.010f, 0.030f, std::abs(q.y() - 0.002f))));
  if (finger) {
    const float tip = smooth(2.25f, 2.75f, near.station);
    tint = mix(tint, {0.87f, 0.84f, 0.99f}, tip * (0.45f + 0.40f * palm));
    const float knuckle = std::max(near.finger == 0 ? 0.0f : dent(near.station - 1, 0.16f), 0.8f * dent(near.station - 2, 0.20f));
    tint = mix(tint, {0.84f, 0.84f, 0.94f}, knuckle * (1 - palm) * 0.6f);
    const Vector2f folds = finger_folds(near);
    tint = mix(tint, {0.80f, 0.78f, 0.88f}, 0.70f * folds.x() + 0.30f * folds.y());
  } else {
    float knuckle = 0;
    for (std::size_t f = 1; f < kFingers; ++f) knuckle = std::max(knuckle, std::exp(-(q - fingers()[f][0].from).head<2>().squaredNorm() / (0.0085f * 0.0085f)));
    tint = mix(tint, {0.84f, 0.83f, 0.97f}, knuckle * (1 - palm) * 0.7f);
    tint = mix(tint, {0.82f, 0.79f, 0.89f}, palm_lines(q) * palm * 0.75f);
    tint = mix(tint, {1.02f, 0.97f, 0.90f}, back_lines(q).y() * (1 - palm) * 0.7f);
  }
  return mix(tint, {0.94f, 0.94f, 0.97f}, 0.5f + 0.5f * noise(q * 140));
}

ModelPart hand_nails() {
  constexpr int kAcross = 14, kAlong = 18;
  const ArmSkeleton& s = arm_skeleton(kLeftSide);
  ModelPart part;
  part.name = "nails";
  constexpr Eigen::Index kEach = (kAcross + 1) * (kAlong + 1);
  part.positions.resize(2 * kFingers * kEach, 3);
  part.normals.resize(2 * kFingers * kEach, 3);
  part.tints.resize(2 * kFingers * kEach, 3);
  part.weights = JointWeights::Zero(2 * kFingers * kEach, kJointCount);
  part.uvs.assign(static_cast<std::size_t>(2 * kFingers * kEach), Vector2f(0.5f, 0.5f));
  Eigen::Index at = 0;
  for (int hand = 0; hand < 2; ++hand) {
    for (std::size_t f = 0; f < kFingers; ++f) {
      const Bone& bone = fingers()[f][2];
      const Nail nail = nail_of(f);
      for (int i = 0; i <= kAlong; ++i) {
        for (int j = 0; j <= kAcross; ++j, ++at) {
          const float u = 2 * static_cast<float>(j) / kAcross - 1, v = static_cast<float>(i) / kAlong;
          // โคนเล็บโค้งเป็นรูปเกือกม้า ปลายเล็บโค้งน้อยกว่า
          const float root = 0.26f * (1 - std::sqrt(std::max(0.0f, 1 - 0.96f * u * u))), end = 1 - 0.16f * u * u * u * u - 0.05f * u * u;
          const float t = root + (end - root) * v, along = nail.from + nail.length * t;
          const float side = u * nail.half_width * (0.94f + 0.06f * std::sin(t * 3.0f));
          const Section size = section_at(f, 2 + std::min(along, bone.length - kTipRound * kSize[f]) / bone.length);
          const float wide = size.side * 1.02f, lean = std::clamp(side / wide, -0.97f, 0.97f);
          const float rim = std::max(std::pow(std::abs(u), 6.0f), std::pow(1 - v, 9.0f));  // ขอบจมในเนื้อ ยกเว้นปลายเล็บ
          const float height = size.back * std::sqrt(1 - lean * lean) + 0.00055f - 0.0011f * rim - 0.0014f * t * t * t;
          Vector3f point = bone.from + along * bone.along + side * bone.side - height * bone.pad;
          Vector3f normal = (side / (wide * wide) * bone.side - height / (size.back * size.back) * bone.pad + 24.0f * t * bone.along).normalized();
          normal = lifted(s.wrist + s.hand_axes * (point + normal)) - lifted(s.wrist + s.hand_axes * point);
          point = lifted(s.wrist + s.hand_axes * point);
          if (hand == 1) {
            point.x() = -point.x();
            normal.x() = -normal.x();
          }
          part.positions.row(at) = point.transpose();
          part.normals.row(at) = normal.transpose();
          const float moon = smooth(0.24f, 0.15f, t + 0.10f * u * u) * (f == 4 ? 0.3f : 0.8f), free_edge = smooth(0.90f, 0.94f, t + 0.05f * u * u);
          Vector3f tint(0.93f, 0.88f, 1.02f);
          tint += moon * Vector3f(0.10f, 0.12f, 0.02f) + free_edge * Vector3f(0.22f, 0.24f, 0.07f);
          tint *= 1 - 0.28f * std::pow(std::abs(u), 8.0f) - 0.22f * std::pow(1 - v, 12.0f);
          part.tints.row(at) = tint.transpose();
          if (i == kAlong || j == kAcross) continue;
          const auto a = static_cast<std::uint32_t>(at), b = a + 1, c = a + kAcross + 1, d = c + 1;
          if (hand == 0) part.triangles.insert(part.triangles.end(), {a, b, c, b, d, c});
          else part.triangles.insert(part.triangles.end(), {a, c, b, b, c, d});
        }
      }
    }
  }
  return part;
}

}  // namespace cloneface
