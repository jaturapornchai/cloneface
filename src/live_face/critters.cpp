#include "live_face/critters.h"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>

#include "live_face/noise.h"
#include "live_face/outfit.h"

namespace cloneface {
namespace {

using Eigen::AngleAxisf;
using Eigen::Matrix3f;
using Eigen::Matrix4f;
using Eigen::Quaternionf;
using Eigen::Vector3f;

constexpr float kPi = 3.14159265f;
constexpr float kWidest = 2.3f;  // ภาพกว้างต่อสูงไม่เกินนี้ สัตว์จึงเริ่มนอกภาพเสมอ

Matrix3f turn_x(float a) { return AngleAxisf(a, Vector3f::UnitX()).toRotationMatrix(); }
Matrix3f turn_y(float a) { return AngleAxisf(a, Vector3f::UnitY()).toRotationMatrix(); }
Matrix3f turn_z(float a) { return AngleAxisf(a, Vector3f::UnitZ()).toRotationMatrix(); }
float mix(float a, float b, float t) { return a + (b - a) * t; }
// 0 ถึง 1 ระหว่าง in แล้วกลับเป็น 0 ระหว่าง out
float during(float t, float in, float out, float ease) { return smooth(in, in + ease, t) * (1 - smooth(out - ease, out, t)); }

struct Joint {
  Matrix3f turn = Matrix3f::Identity();
  Vector3f at = Vector3f::Zero();
  Vector3f operator()(const Vector3f& rest, const Vector3f& p) const { return at + turn * (p - rest); }
  Matrix4f matrix(const Vector3f& rest) const {
    Matrix4f m = Matrix4f::Identity();
    m.topLeftCorner<3, 3>() = turn;
    m.topRightCorner<3, 1>() = at - turn * rest;
    return m;
  }
};

Matrix4f placed(const Vector3f& at, const Matrix3f& turn, float size = 1) {
  Matrix4f m = Matrix4f::Identity();
  m.topLeftCorner<3, 3>() = size * turn;
  m.topRightCorner<3, 1>() = at;
  return m;
}

// ท่าของแมวหรือหมา มุมเป็นเรเดียน
struct Stance {
  Vector3f at = Vector3f::Zero();
  float yaw = 0;                      // 0 คือหันไปทาง +z
  Matrix3f tumble = Matrix3f::Identity();  // หมุนทั้งตัวรอบกลางตัว ใช้ตอนลอย
  float sit = 0;                      // 0 ยืน 1 นั่ง
  float walked = 0, pace = 0;         // ระยะที่เดินมาแล้ว และความแรงของการก้าว 0-1
  bool trot = false;
  float paddle = 0;                   // ตะกุยขากลางอากาศ
  float twist = 0;                    // บิดช่วงหน้าไปทางซ้าย
  std::optional<Vector3f> look;       // จุดที่มองในฉาก
  float attention = 0;                // 0-1 หันไปมองมากแค่ไหน
  float tilt = 0;                     // เอียงคอ
  float nod = 0;
  float tail_lift = 0, tail_curl = 0, wag = 0;
  float jaw = 0, blink = 0;
  std::array<float, 2> ears{};
  float breath = 0;
};

// หมุนกระดูกให้ชี้ทิศใหม่โดยบิดน้อยที่สุดจากข้อก่อนหน้า
Matrix3f aim(const Matrix3f& parent, const Vector3f& rest, const Vector3f& wanted) {
  return Quaternionf::FromTwoVectors(parent * rest, wanted).toRotationMatrix() * parent;
}

std::array<Matrix4f, kLimbMatrices> bones_of(Species species, const Stance& s) {
  const Quadruped& rest = quadruped(species);
  std::array<Joint, kQuadrupedBones> joint;
  std::array<Vector3f, kQuadrupedBones> pivot;
  const float height = rest.legs[0][0].y();
  const auto set = [&](int bone, const Vector3f& at, int parent, const Matrix3f& turn) {
    const auto b = static_cast<std::size_t>(bone);
    pivot[b] = at;
    if (parent < 0) return;
    const Joint& from = joint[static_cast<std::size_t>(parent)];
    joint[b] = {from.turn * turn, from(pivot[static_cast<std::size_t>(parent)], at)};
  };

  const float step = height * (s.trot ? 1.5f : 1.05f);  // ระยะหนึ่งรอบขา
  const float cycle = s.walked / step;
  const float bob = s.pace * height * 0.022f * std::sin(4 * kPi * cycle);
  set(kPelvis, rest.pelvis, -1, {});
  joint[kPelvis] = {turn_x(-0.62f * s.sit) * turn_z(0.05f * s.pace * std::sin(2 * kPi * cycle)),
                    rest.pelvis + Vector3f(0, bob - s.sit * 0.62f * rest.pelvis.y(), -0.12f * s.sit * height)};
  set(kChest, rest.spine, kPelvis, turn_y(s.twist - 0.05f * s.pace * std::sin(2 * kPi * cycle)) * turn_x(0.26f * s.sit + 0.012f * s.breath));

  // หัวหันไปหาจุดที่มอง แบ่งกันระหว่างคอกับหัว
  const Matrix3f facing = turn_y(s.yaw);
  float yaw = 0, pitch = 0;
  if (s.look) {
    const Vector3f eye = joint[kChest](pivot[kChest], rest.head);
    const Vector3f there = joint[kChest].turn.transpose() * (facing.transpose() * (*s.look - s.at) - eye);
    yaw = std::clamp(std::atan2(there.x(), there.z()), -1.45f, 1.45f) * s.attention;
    pitch = std::clamp(-std::atan2(there.y(), std::hypot(there.x(), there.z())), -0.75f, 0.7f) * s.attention;
  }
  const float level = 0.36f * s.sit * (1 - s.attention);
  set(kCritterNeck, rest.neck, kChest, turn_y(0.45f * yaw) * turn_x(0.40f * pitch + 0.5f * level + 0.4f * s.nod));
  set(kCritterHead, rest.head, kCritterNeck, turn_y(0.55f * yaw) * turn_x(0.60f * pitch + 0.5f * level + 0.6f * s.nod) * turn_z(s.tilt));
  set(kJaw, rest.jaw, kCritterHead, turn_x(s.jaw));
  for (const int side : {0, 1}) {
    const float sign = side == 0 ? 1.0f : -1.0f;
    set(kLeftEar + side, {sign * rest.ear.x(), rest.ear.y(), rest.ear.z()}, kCritterHead, turn_x(-0.5f * s.ears[static_cast<std::size_t>(side)]) * turn_y(sign * 0.7f * s.ears[static_cast<std::size_t>(side)]));
  }
  set(kLids, {0, rest.eye.y(), rest.eye.z()}, kCritterHead, turn_x(1.75f * s.blink));
  for (int t = 0; t < 5; ++t) {
    const float swing = s.wag * std::sin(-0.55f * static_cast<float>(t));
    const float lift = t == 0 ? s.tail_lift + 0.62f * s.sit : s.tail_curl;
    set(kTail + t, rest.tail[static_cast<std::size_t>(t)], t == 0 ? static_cast<int>(kPelvis) : kTail + t - 1, turn_y((t == 0 ? 1.0f : 0.35f) * s.wag + 0.4f * swing) * turn_x(lift));
  }

  // เท้าอยู่กับพื้นแล้วคำนวณเข่าย้อนขึ้นไป
  constexpr std::array<float, 4> kWalk = {0.25f, 0.75f, 0.0f, 0.5f}, kTrot = {0.0f, 0.5f, 0.5f, 0.0f};
  for (int leg = 0; leg < 4; ++leg) {
    const auto l = static_cast<std::size_t>(leg);
    const auto& at = rest.legs[l];
    const bool front = leg < 2;
    const int first = kLegs + 3 * leg;
    const Joint& body = joint[front ? kChest : kPelvis];
    const Vector3f root = body(pivot[front ? kChest : kPelvis], at[0]);
    const float stance = s.trot ? 0.5f : 0.62f;
    float phase = cycle + (s.trot ? kTrot : kWalk)[l];
    phase -= std::floor(phase);
    float forward, lift = 0;
    if (phase < stance) {
      forward = stance * (0.5f - phase / stance);
    } else {
      const float swing = (phase - stance) / (1 - stance);
      forward = stance * (smooth(0, 1, swing) - 0.5f);
      lift = std::sin(kPi * swing);
    }
    Vector3f ankle = at[2] + s.pace * Vector3f(0, lift * height * 0.24f, forward * step);
    float curl = s.pace * lift * 0.9f;  // เท้าพับลงตอนยก
    if (s.sit > 0) {
      const Vector3f seated = front ? Vector3f(at[2].x() * 0.85f, at[2].y(), root.z() + 0.10f * height)
                                    : Vector3f(at[2].x() * 1.55f, 0.105f * height, root.z() + 0.05f * height);
      ankle += s.sit * (seated - ankle);
      if (!front) curl -= s.sit * std::atan2(at[2].y() - at[3].y(), at[3].z() - at[2].z()) * 0.92f;
    }
    if (s.paddle > 0) {
      const float beat = 2 * kPi * (s.walked * 1.0f + (s.trot ? kTrot : kWalk)[l]);
      const Vector3f loose = body(pivot[front ? kChest : kPelvis], at[2]) + height * Vector3f(0, 0.12f + 0.10f * std::cos(beat), 0.26f * std::sin(beat) + (front ? 0.12f : -0.10f));
      ankle += s.paddle * (loose - ankle);
      curl += s.paddle * (0.5f + 0.4f * std::cos(beat));
    }
    const float upper = (at[1] - at[0]).norm(), lower = (at[2] - at[1]).norm();
    const Vector3f line = ankle - root;
    const float length = std::clamp(line.norm(), 0.35f * (upper + lower), 0.995f * (upper + lower));
    const Vector3f along = line.normalized();
    const float share = (upper * upper - lower * lower + length * length) / (2 * length);
    Vector3f pole = (front ? Vector3f(0, 0, -1) : Vector3f((leg == 2 ? 0.7f : -0.7f) * s.sit, 0.6f * s.sit, 1));
    pole = (pole - pole.dot(along) * along).normalized();
    const Vector3f knee = root + share * along + std::sqrt(std::max(0.0f, upper * upper - share * share)) * pole;
    const Vector3f end = root + length * along;
    const Matrix3f thigh = aim(body.turn, at[1] - at[0], knee - root), shin = aim(thigh, at[2] - at[1], end - knee);
    const Matrix3f level_foot = s.paddle > 0 ? Matrix3f(body.turn * turn_x(curl)) : turn_x(curl);
    const std::array<Matrix3f, 3> turns = {thigh, shin, level_foot};
    const std::array<Vector3f, 3> places = {root, knee, end};
    for (std::size_t b = 0; b < 3; ++b) {
      pivot[static_cast<std::size_t>(first) + b] = at[b];
      joint[static_cast<std::size_t>(first) + b] = {turns[b], places[b]};
    }
  }

  const Vector3f middle = rest.spine;
  const Matrix4f whole = placed(s.at, facing) * placed(middle, s.tumble) * placed(-middle, Matrix3f::Identity());
  std::array<Matrix4f, kLimbMatrices> result;
  result.fill(Matrix4f::Identity());
  for (std::size_t b = 0; b < joint.size(); ++b) result[b] = whole * joint[b].matrix(pivot[b]);
  return result;
}

struct BirdPose {
  Vector3f at = Vector3f::Zero();  // ใต้เท้า
  Matrix3f facing = Matrix3f::Identity();
  float lean = 0;    // เอนไปข้างหน้า ตอนบินเกือบนอน
  float open = 0;    // 0 หุบปีก 1 กาง
  float beat = 0;    // มุมปีก
  float beat_tip = 0;
  float yaw = 0, pitch = 0, roll = 0;  // ของหัว
  float blink = 0, tail = 0;
};

std::array<Matrix4f, kLimbMatrices> bones_of(const BirdPose& s) {
  const BirdJoints& rest = bird_joints();
  const auto about = [](const Vector3f& pivot, const Matrix3f& turn, float size = 1) {
    return Matrix4f(placed(pivot, turn, size) * placed(-pivot, Matrix3f::Identity()));
  };
  const Matrix4f body = placed(s.at, s.facing) * about(rest.body, turn_x(s.lean));
  const Matrix4f head = body * about(rest.neck, turn_x(-0.75f * s.lean) * turn_y(s.yaw) * turn_x(s.pitch) * turn_z(s.roll));
  const float hidden = 0.02f;  // ย่อปีกแบบที่ไม่ใช้ไว้ในตัว ไม่ใช้ศูนย์เพราะทิศผิวจะหายไป
  const float spread = mix(hidden, 1, smooth(0.1f, 0.7f, s.open)), tucked = mix(1, hidden, smooth(0.3f, 0.8f, s.open));
  std::array<Matrix4f, kLimbMatrices> result;
  result.fill(Matrix4f::Identity());
  result[kBirdBody] = body;
  result[kBirdHead] = head;
  result[kBirdLids] = head * about({0, rest.eye.y(), rest.eye.z()}, turn_x(1.75f * s.blink));
  result[kFoldedWings] = body * about(rest.body, Matrix3f::Identity(), tucked);
  for (const int side : {0, 1}) {
    const float sign = side == 0 ? 1.0f : -1.0f;
    const Vector3f wing(sign * rest.wing.x(), rest.wing.y(), rest.wing.z()), tip(sign * rest.wing_tip.x(), rest.wing_tip.y(), rest.wing_tip.z());
    // ตอนตัวตั้ง ปีกยังกระพือในแนวราบ
    const Matrix4f inner = body * about(wing, turn_x(-0.35f * s.lean) * turn_z(sign * s.beat), spread);
    result[static_cast<std::size_t>(kLeftWing + 2 * side)] = inner;
    result[static_cast<std::size_t>(kLeftWingTip + 2 * side)] = inner * about(tip, turn_z(sign * s.beat_tip));
  }
  result[kBirdTail] = body * about(rest.tail, turn_x(s.tail));
  result[kBirdLegs] = body * about({0, 0.034f, 0}, turn_x(mix(-s.lean, 0.9f, smooth(0.3f, 1.0f, s.open) * smooth(0.5f, 1.0f, s.lean))));
  return result;
}

// ---------- ฉากของแต่ละตัว ----------

struct Moment {
  const Surroundings& around;
  float t, length, side;
  bool close;

  // กล้องหมุนรอบตัวละครตอนซูมใกล้ สัตว์จึงอยู่หน้ากล้องเสมอ
  Vector3f front(const Vector3f& p) const { return turn_y(turned()) * p; }
  float turned() const { return around.yaw * (1 - smooth(0.4f, 0.9f, around.rise)); }
  float depth(float z) const { return std::max(0.1f, (around.eye - around.target).norm() - z); }
  float half_height(float z) const { return around.tangent * depth(z); }
  float outside(float z, float body) const { return kWidest * half_height(z) + body; }
  // พื้นที่ยืน ซูมใกล้คือใต้ขอบล่างของภาพ ซูมออกแล้วเป็นพื้นจริง
  float ground(float z, float hidden) const {
    const float eye_z = std::hypot(around.eye.x(), around.eye.z());
    const float edge = around.eye.y() - (eye_z - z) * std::tan(std::clamp(around.pitch, -0.2f, 0.9f) + std::atan(around.tangent));
    return std::max(kFloor, edge - hidden);
  }
  Vector3f face() const { return (around.head * Vector3f(0, 0.29f, 0.10f).homogeneous()).head<3>(); }
};

// กะพริบตาเป็นระยะ บางครั้งช้าแบบแมว
float blink_at(float t, float every, float slow) {
  const float turn = std::floor(t / every), in = t - turn * every;
  const float width = random_at(static_cast<std::uint32_t>(turn) + 77u) < slow ? 0.55f : 0.09f;
  return during(in, 0.4f, 0.4f + 2 * width + 0.05f, width);
}

float flick_at(float t, float every, std::uint32_t seed) {
  const float turn = std::floor(t / every), in = t - turn * every, start = 0.7f * every * random_at(static_cast<std::uint32_t>(turn) * 7u + seed);
  return during(in, start, start + 0.18f, 0.08f);
}

// ลอยข้ามหน้ากล้องพลางตะกุยขา ใช้ในฉากไร้น้ำหนัก
Stance drifting(const Moment& m, Species species) {
  const float size = species == Species::kDog ? 1.0f : 0.7f, z = mix(0.27f, 0.50f, m.around.rise);
  const float edge = m.outside(z, 0.45f * size), go = smooth(0, 1, 0.5f + 0.5f * (m.t / m.length * 2 - 1) * 0.98f);
  const Quadruped& rest = quadruped(species);
  Stance s;
  const float height = m.around.target.y() + 0.30f * m.half_height(z) * std::sin(0.45f * m.t + m.side) - mix(0.95f, 0.3f, m.around.rise) * m.half_height(z);
  s.at = m.front({m.side * edge * (1 - 2 * go), height - rest.spine.y(), z});
  s.yaw = -m.side * (kPi / 2 - 0.45f) + m.turned();
  s.tumble = turn_z(0.30f * std::sin(0.5f * m.t)) * turn_x(0.35f * std::sin(0.37f * m.t + 1) - 0.15f);
  s.paddle = 1;
  s.walked = 1.1f * m.t;
  s.look = m.around.eye;
  s.attention = 0.8f * smooth(0.2f, 0.4f, m.t / m.length) * (1 - smooth(0.75f, 0.9f, m.t / m.length));
  return s;
}

Stance cat(const Moment& m) {
  Stance s;
  const float t = m.t;
  if (m.around.weightless) {
    s = drifting(m, Species::kCat);
  } else {
    // เดินเข้ามาหยุดขวางหน้า มองกล้อง แล้วเดินออกอีกข้าง ตอนเห็นพื้นจะนั่งลงด้วย
    const float z = m.close ? 0.215f : 0.28f, edge = m.outside(z, 0.40f), stop = m.close ? 0.13f : 0.40f;
    const float arrive = 4.0f, leave = m.length - 4.0f;
    const float in = smooth(0, arrive, t), out = smooth(leave, m.length, t), before = edge - stop, after = edge + stop;
    const float pace_in = 4 * t / arrive * (1 - t / arrive), pace_out = 4 * (t - leave) / 4.0f * (1 - (t - leave) / 4.0f);
    s.at = m.front({m.side * (edge - before * in - after * out), m.ground(z, 0.225f), z});
    s.walked = before * in + after * out;
    s.pace = smooth(0.05f, 0.45f, t < arrive ? pace_in : t > leave ? pace_out : 0);
    const float still = during(t, arrive - 0.6f, leave + 0.5f, 0.9f);
    s.yaw = -m.side * mix(kPi / 2, m.close ? 1.20f : 0.55f, still) + m.turned();
    s.twist = m.side * 0.22f * still * (m.close ? 1 : 0.4f);
    s.sit = m.close ? 0 : during(t, arrive, leave, 0.8f);
    const float at_face = during(t, arrive + 2.4f, arrive + 4.2f, 0.5f);
    s.look = m.around.eye + at_face * (m.face() - m.around.eye);
    s.attention = still;
    s.tilt = 0.20f * during(t, arrive + 1.0f, arrive + 2.4f, 0.35f) * m.side;
  }
  s.blink = std::max(0.16f, blink_at(t, 2.3f, 0.6f));  // เปลือกตาบนทับลูกตานิดหนึ่งเสมอ
  s.tail_lift = mix(1.25f, 0.45f, s.sit) + 0.10f * std::sin(1.3f * t);
  s.tail_curl = 0.10f * std::sin(1.7f * t) + 0.05f;
  s.wag = (0.22f + 0.15f * s.sit) * std::sin(2.1f * t);
  s.ears = {flick_at(t, 1.9f, 3), flick_at(t, 2.6f, 11)};
  s.breath = std::sin(2 * kPi * 0.5f * t);
  return s;
}

Stance dog(const Moment& m) {
  Stance s;
  const float t = m.t;
  float bark = 0;
  if (m.around.weightless) {
    s = drifting(m, Species::kDog);
  } else if (m.close) {
    // โผล่จากขอบล่างข้างตัวละคร หอบ เอียงคอ หันไปดูหน้าแล้วมุดลง
    const float z = 0.25f, up = during(t, 0, m.length, 0.55f), rise = up + 0.06f * std::sin(kPi * up);
    s.at = m.front({m.side * 1.15f * m.half_height(z), m.ground(z, 0.375f) - (1 - rise) * 0.30f * (1 - m.around.rise), z - 0.262f});
    s.yaw = -m.side * 0.22f + m.turned();
    const float at_face = std::max(during(t, 3.6f, 5.2f, 0.35f), during(t, 8.0f, 9.0f, 0.3f));
    s.look = m.around.eye + at_face * (m.face() - m.around.eye);
    s.attention = 0.9f;
    s.tilt = 0.38f * (during(t, 1.8f, 3.4f, 0.22f) - during(t, 5.6f, 7.2f, 0.22f)) * m.side;
    bark = during(t, 7.35f, 7.60f, 0.08f) + during(t, 7.75f, 8.0f, 0.08f);
  } else {
    // วิ่งเข้ามานั่งข้างเท้า กระดิกหาง เห่า แล้ววิ่งตัดหน้าออกไป
    const float z = 0.36f, edge = m.outside(z, 0.45f), stop = 0.55f, arrive = 2.6f, leave = m.length - 3.0f;
    const float in = smooth(0, arrive, t), out = smooth(leave, m.length, t), before = edge - stop, after = edge + stop;
    const float pace_in = 4 * t / arrive * (1 - t / arrive), pace_out = 4 * (t - leave) / 3.0f * (1 - (t - leave) / 3.0f);
    s.at = m.front({m.side * (edge - before * in - after * out), m.ground(z, 0.375f), z});
    s.walked = before * in + after * out;
    s.pace = smooth(0.05f, 0.45f, t < arrive ? pace_in : t > leave ? pace_out : 0);
    s.trot = true;
    const float still = during(t, arrive - 0.4f, leave + 0.4f, 0.6f);
    s.yaw = -m.side * mix(kPi / 2, 0.50f, still);
    s.sit = during(t, arrive, leave, 0.6f);
    const float at_face = during(t, 4.6f, 7.2f, 0.4f);
    s.look = m.around.eye + at_face * (m.face() - m.around.eye);
    s.attention = still;
    s.tilt = 0.34f * during(t, 7.4f, 9.0f, 0.25f) * m.side;
    bark = during(t, 5.2f, 5.45f, 0.08f) + during(t, 5.65f, 5.9f, 0.08f);
  }
  const float pant = 0.5f + 0.5f * std::sin(2 * kPi * 3.1f * t);
  s.jaw = 0.30f + 0.10f * pant + 0.22f * bark;
  s.nod = 0.03f * pant - 0.22f * bark;
  s.breath = 2.5f * pant;
  s.blink = blink_at(t + 0.9f, 2.7f, 0.1f);
  s.ears = {0.8f * flick_at(t, 2.9f, 5) + 0.3f * bark, 0.8f * flick_at(t, 3.4f, 17) + 0.3f * bark};
  s.tail_lift = 1.35f - 0.30f * s.sit;
  s.tail_curl = 0.62f;
  s.wag = 0.42f * std::sin(2 * kPi * 3.4f * t);
  return s;
}

// มุมที่กระโดดเป็นจังหวะแบบนก
float jerk(float t, float every, std::uint32_t seed) {
  const float turn = std::floor(t / every), in = (t - turn * every) / every;
  const auto value = [seed](float n) { return 2 * random_at(static_cast<std::uint32_t>(static_cast<int>(n) + 1000) * 31u + seed) - 1; };
  return mix(value(turn - 1), value(turn), smooth(0, 0.16f, in));
}

struct Path {
  Vector3f at, ahead;
};

// บินโค้งจาก from ไป to มาถึงแบบชะลอเมื่อ slow เป็น 1 และออกตัวช้าเมื่อเป็น 0
Path glide(const Vector3f& from, const Vector3f& to, float t, bool slow, float arch) {
  const auto at = [&](float u) {
    const float s = slow ? 1 - (1 - u) * (1 - u) : u * u;
    return Vector3f(from + (to - from) * s + Vector3f(0, arch * std::sin(kPi * s), 0));
  };
  const Vector3f here = at(t);
  Vector3f ahead = at(std::min(1.0f, t + 0.01f)) - at(std::max(0.0f, t - 0.01f));
  if (ahead.norm() < 1e-5f) ahead = to - from;
  return {here, ahead.normalized()};
}

// บนบ่าข้างที่สัตว์เข้ามา ห่างจากแก้มและหู
Vector3f on_shoulder(const Moment& m) { return Vector3f(m.side * kShoulderPerch, m.around.shoulder, 0.012f) + m.around.sway; }

BirdPose bird(const Moment& m) {
  // ซูมใกล้เกาะบ่า เพราะบนหัวอยู่พ้นภาพ ซูมออกเกาะบนหัว
  constexpr float kFly = 1.7f;
  const Surroundings& a = m.around;
  const float t = m.t, leave = m.length - kFly;
  const Vector3f perch = m.close ? on_shoulder(m) : Vector3f((a.head * a.crown.homogeneous()).head<3>());
  // เกาะบ่าแล้วกลับออกข้างเดิม จะได้ไม่บินผ่านหน้า
  const float z = m.close ? 0.06f : 0.22f, edge = m.outside(z, 0.25f), exit = m.close ? m.side : -m.side;
  const Vector3f from = m.front({m.side * edge, a.target.y() + 0.55f * m.half_height(z), z}), to = m.front({exit * edge, a.target.y() + 0.75f * m.half_height(z), z});
  const bool flying = t < kFly || t > leave;
  const Path path = t < kFly ? glide(from, perch, t / kFly, true, 0.05f) : glide(perch, to, std::max(0.0f, t - leave) / kFly, false, 0.03f);
  const float prone = smooth(0.04f, 0.30f, (path.at - perch).norm());  // ตั้งตัวขึ้นเมื่อใกล้ที่เกาะ
  const float climb = -0.5f * std::asin(std::clamp(path.ahead.y(), -1.0f, 1.0f));

  BirdPose s;
  float show, turning = 0;
  if (m.close) {
    // กางปีกได้เฉพาะตอนหันข้าง ปีกจึงชี้ไปหน้าและหลัง ไม่ถึงแก้ม
    const float inward = std::max(1 - smooth(kFly + 0.25f, kFly + 0.75f, t), during(t, 5.4f, 7.7f, 0.45f)), outward = smooth(leave - 0.05f, leave + 0.50f, t);
    const float ahead = m.turned() - m.side * 0.25f, sideways = m.side * kPi / 2;
    s.facing = turn_y(mix(mix(ahead, -sideways, inward), sideways, outward)) * turn_x(climb * prone);
    s.open = std::max(1 - smooth(kFly, kFly + 0.25f, t), smooth(leave + 0.25f, leave + 0.60f, t));
    show = during(t, 6.0f, 7.1f, 0.2f);
    turning = 4 * inward * (1 - inward) * (t > kFly);
  } else {
    const float air = 1 - during(t, kFly - 0.1f, leave + 0.1f, 0.22f);
    const Matrix3f heading = turn_y(std::atan2(path.ahead.x(), path.ahead.z())) * turn_x(climb);
    s.facing = Quaternionf(turn_y(m.turned() + 0.45f * jerk(t, 2.7f, 5))).slerp(flying ? smooth(0.05f, 0.8f, air) : 0, Quaternionf(heading)).toRotationMatrix();
    s.open = air;
    show = during(t, 6.0f, 7.0f, 0.18f);
  }
  const float air = s.open;
  // กระโดดเบาๆ ตอนหมุนตัวบนบ่า และตอนอยู่บนหัว
  const float hop = m.close ? 0.010f * turning : 0.012f * std::max(0.0f, std::sin(2 * kPi * during(t, 4.2f, 4.9f, 0.3f)));
  s.at = flying ? path.at : Vector3f(perch + Vector3f(0, hop, 0));
  s.lean = mix(0.12f + 0.05f * std::sin(1.1f * t), 1.0f, prone * flying) - 0.22f * air * (1 - prone);
  // กระพือปีกโชว์กลางทางหนึ่งครั้ง
  s.open = std::max(air, show);
  const float beat = 2 * kPi * 7.5f * t;
  s.beat = 0.25f + mix(0.55f, 0.95f, air) * std::sin(beat);
  s.beat_tip = 0.45f * std::sin(beat - 1.0f);
  const float preen = during(t, 3.0f, 4.1f, 0.2f), calm = 1 - s.open;
  s.yaw = calm * (0.75f * jerk(t, 0.9f, 41) + preen * (m.close ? -m.side * 0.6f : 0));
  s.pitch = calm * (0.22f * jerk(t, 0.7f, 83) + preen * (0.75f + 0.25f * std::sin(2 * kPi * 4 * t)));
  s.roll = calm * 0.45f * jerk(t, 1.3f, 121);
  s.blink = blink_at(t, 1.7f, 0);
  s.tail = 0.10f * std::sin(2.3f * t) - 0.25f * s.open;
  return s;
}

std::array<Matrix4f, kLimbMatrices> butterfly(const Moment& m) {
  // บินวนรอบหน้าหนึ่งรอบ เกาะบ่า แล้ววนอีกรอบก่อนกลับออกข้างเดิม
  constexpr float kNear = 4.5f;
  const float t = m.t, leave = m.length - kNear, h = m.half_height(0.15f);
  const Vector3f perch = on_shoulder(m) + Vector3f(0, 0.020f, 0.010f), face = m.face();
  const auto wander = [&](float at) {
    const float apart = std::max({kNear - at, at - leave, 0.0f});  // วินาทีที่ห่างจากช่วงเกาะ
    const float loose = smooth(0, 1.2f, apart), far = smooth(kNear - 1.4f, kNear, apart);
    // วงโคจรกว้างพอที่ปีกไม่บังจมูก เริ่มและจบทางข้างที่เกาะ
    const float angle = 2 * kPi * apart / (kNear - 0.4f);
    const Vector3f roam(m.side * (std::max(0.60f * h, 0.105f) * std::cos(angle) + far * m.outside(0.15f, 0.06f)),
                        std::max(0.52f * h, 0.090f) * std::sin(angle) + 0.05f * h * std::sin(11 * at) + 0.03f * h * std::sin(5.3f * at), 0.06f + 0.03f * std::sin(1.3f * at));
    // อ้อมออกข้างก่อนลง จะได้ไม่มุดผ่านผม
    const Vector3f around_hair = m.front({m.side * 0.09f * std::sin(kPi * loose), 0, 0.04f * std::sin(kPi * loose)});
    return Vector3f(perch + loose * (face + m.front(roam) - perch) + around_hair);
  };
  const Vector3f at = wander(t), ahead = wander(t + 0.05f) - wander(t - 0.05f);
  const float resting = during(t, kNear - 0.35f, leave + 0.35f, 0.4f);
  const float heading = ahead.norm() > 1e-4f ? std::atan2(ahead.x(), ahead.z()) : 0;
  const Matrix3f flying = turn_y(heading) * turn_x(-0.35f);
  // เกาะเฉียงบนบ่า หัวชี้ขึ้น หลังปีกหันหากล้อง
  const Matrix3f landed = turn_y(kPi + m.turned() + m.side * 0.35f) * turn_x(-0.85f);
  const Matrix3f facing = Quaternionf(flying).slerp(resting, Quaternionf(landed)).toRotationMatrix();
  const float beat = mix(0.35f + 1.05f * std::sin(2 * kPi * 9 * t), 0.75f + 0.60f * std::sin(2 * kPi * 0.55f * t), resting);
  const float size = mix(1.0f, 1.7f, m.around.rise);
  const Matrix4f body = placed(at, facing, size);
  std::array<Matrix4f, kLimbMatrices> result;
  result.fill(Matrix4f::Identity());
  const auto wing = [&](float sign) {
    const Vector3f hinge(sign * 0.0015f, 0.0075f, 0);
    return Matrix4f(body * placed(hinge, turn_z(sign * beat)) * placed(-hinge, Matrix3f::Identity()));
  };
  result[kButterflyBody] = body;
  result[kButterflyLeft] = wing(1);
  result[kButterflyRight] = wing(-1);
  return result;
}

float visit_length(Species species, bool close) {
  switch (species) {
    case Species::kCat: return close ? 14.0f : 16.0f;
    case Species::kDog: return close ? 10.0f : 13.5f;
    case Species::kBird: return 11.0f;
    default: return 14.0f;
  }
}

}  // namespace

void Critters::begin(std::size_t lane, Species species, double seconds, const Surroundings& around) {
  const bool close = around.rise < 0.35f;
  // มาคนละข้างกับอีกตัวที่ยังอยู่
  const auto& other = visits_[1 - lane];
  const float side = other ? -other->side : random_at(turn_ * 97u + 13u) < 0.5f ? 1.0f : -1.0f;
  visits_[lane] = Visit{species, seconds, visit_length(species, close), side, close};
  ++turn_;
}

void Critters::call(Species species, double seconds) {
  const std::size_t lane = species == Species::kCat || species == Species::kDog ? 0 : 1;
  called_[lane] = species;
  visits_[lane].reset();
  next_[lane] = seconds;
  started_ = true;
}

std::vector<CritterFrame> Critters::step(const Surroundings& around) {
  const double now = around.seconds;
  if (!started_) {
    started_ = true;
    next_ = {now + 1.0, now + 7.0};
  }
  std::vector<CritterFrame> result;
  for (std::size_t lane = 0; lane < visits_.size(); ++lane) {
    std::optional<Visit>& visit = visits_[lane];
    if (visit && now >= visit->start + visit->length) {
      visit.reset();
      next_[lane] = now + 4 + 6 * random_at(turn_ * 53u + 5u);
    }
    if (!visit && now >= next_[lane]) {
      const Species usual = lane == 0 ? (turn_ / 2 % 2 == 0 ? Species::kCat : Species::kDog) : (turn_ / 2 % 2 == 0 ? Species::kBird : Species::kButterfly);
      begin(lane, called_[lane].value_or(usual), now, around);
      called_[lane].reset();
    }
    if (!visit) continue;
    const Moment moment{around, static_cast<float>(now - visit->start), visit->length, visit->side, visit->close};
    CritterFrame frame{visit->species, {}};
    switch (visit->species) {
      case Species::kCat: frame.bones = bones_of(Species::kCat, cat(moment)); break;
      case Species::kDog: frame.bones = bones_of(Species::kDog, dog(moment)); break;
      case Species::kBird: frame.bones = bones_of(bird(moment)); break;
      default: frame.bones = butterfly(moment); break;
    }
    result.push_back(std::move(frame));
  }
  return result;
}

}  // namespace cloneface
