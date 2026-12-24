#include "live_face/performer.h"

#include <Eigen/Geometry>
#include <Eigen/LU>
#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string_view>

#include "live_face/noise.h"

namespace cloneface {
namespace {

constexpr float kPi = std::numbers::pi_v<float>;
constexpr float kDegree = kPi / 180;

// ตำแหน่งในชุดค่าที่วัดจากหนึ่งภาพ ส่วนต้นคือ blendshape เรียงตาม kBlendshapeNames
constexpr int kShapes = static_cast<int>(kBlendshapeCount);
constexpr int kTongue = kShapes;
constexpr int kLipGap = kTongue + 1;
constexpr int kSoft = kLipGap + 1;    // จำนวนค่าต้นแถวที่กรองแบบสีหน้า
constexpr int kTurn = kSoft;          // มุมหัว 3 ค่า
constexpr int kPlace = kTurn + 3;     // ตำแหน่งหัว (เมตร) 3 ค่า
constexpr int kOpening = kPlace + 3;  // ความกว้างเปลือกตา ตาขวา, ตาซ้าย
constexpr int kIris = kOpening + 2;   // ตาดำในกรอบหัว ตาขวา (x, y), ตาซ้าย (x, y)
constexpr int kMeasures = kIris + 4;
using Measure = Eigen::Array<float, kMeasures, 1>;

// เฟรมของตัวละคร: สีหน้า ตามด้วยค่าเหล่านี้ เก็บเป็นแถวเดียวเพื่อผสมระหว่างเฟรมได้ตรงๆ
constexpr int kFrameTurn = 0, kFrameYaw = 3, kFramePitch = 4, kFrameSway = 5, kFrameExtra = 8;

constexpr std::size_t kPoints = 478;
struct EyeMesh {
  int outer, inner, iris;
  std::array<std::array<int, 2>, 3> lids;  // (บน, ล่าง)
};
// ลำดับตาทุกที่ในไฟล์นี้: 0 ขวา, 1 ซ้าย ของเจ้าของหน้า
constexpr std::array<EyeMesh, 2> kEyes = {{{33, 133, 468, {{{159, 145}, {158, 153}, {160, 144}}}},
                                           {263, 362, 473, {{{386, 374}, {385, 380}, {387, 373}}}}}};

struct Retarget {
  std::string_view shape, channel;
  float range;  // ค่าดิบที่ถือว่าทำสุดแล้ว ต่ำกว่า 1 เพราะ MediaPipe แทบไม่ให้ค่าถึง 1
};
constexpr Retarget kRetargets[] = {
    {"browDownLeft", "brow_lowerer_l", 0.5f},          {"browDownRight", "brow_lowerer_r", 0.5f},
    {"browInnerUp", "inner_brow_raiser_l", 0.7f},      {"browInnerUp", "inner_brow_raiser_r", 0.7f},
    {"browOuterUpLeft", "outer_brow_raiser_l", 0.7f},  {"browOuterUpRight", "outer_brow_raiser_r", 0.7f},
    {"cheekPuff", "cheek_puff_l", 0.5f},               {"cheekPuff", "cheek_puff_r", 0.5f},
    {"cheekSquintLeft", "cheek_raiser_l", 0.5f},       {"cheekSquintRight", "cheek_raiser_r", 0.5f},
    {"eyeSquintLeft", "lid_tightener_l", 0.7f},        {"eyeSquintRight", "lid_tightener_r", 0.7f},
    {"eyeWideLeft", "upper_lid_raiser_l", 0.5f},       {"eyeWideRight", "upper_lid_raiser_r", 0.5f},
    {"jawForward", "jaw_thrust", 0.5f},                {"jawOpen", "jaw_drop", 0.7f},
    {"jawLeft", "jaw_sideways_left", 0.5f},            {"jawRight", "jaw_sideways_right", 0.5f},
    {"mouthClose", "lips_toward", 1.0f},               {"mouthDimpleLeft", "dimpler_l", 0.5f},
    {"mouthDimpleRight", "dimpler_r", 0.5f},           {"mouthFrownLeft", "lip_corner_depressor_l", 0.5f},
    {"mouthFrownRight", "lip_corner_depressor_r", 0.5f}, {"mouthFunnel", "lip_funneler_lb", 0.5f},
    {"mouthFunnel", "lip_funneler_lt", 0.5f},          {"mouthFunnel", "lip_funneler_rb", 0.5f},
    {"mouthFunnel", "lip_funneler_rt", 0.5f},          {"mouthLeft", "mouth_left", 0.5f},
    {"mouthRight", "mouth_right", 0.5f},               {"mouthLowerDownLeft", "lower_lip_depressor_l", 0.7f},
    {"mouthLowerDownRight", "lower_lip_depressor_r", 0.7f}, {"mouthPressLeft", "lip_pressor_l", 0.5f},
    {"mouthPressRight", "lip_pressor_r", 0.5f},        {"mouthPucker", "lip_pucker_l", 0.7f},
    {"mouthPucker", "lip_pucker_r", 0.7f},             {"mouthRollLower", "lip_suck_lb", 0.5f},
    {"mouthRollLower", "lip_suck_rb", 0.5f},           {"mouthRollUpper", "lip_suck_lt", 0.5f},
    {"mouthRollUpper", "lip_suck_rt", 0.5f},           {"mouthShrugLower", "chin_raiser_b", 0.7f},
    {"mouthShrugUpper", "chin_raiser_t", 0.7f},        {"mouthSmileLeft", "lip_corner_puller_l", 0.7f},
    {"mouthSmileRight", "lip_corner_puller_r", 0.7f},  {"mouthStretchLeft", "lip_stretcher_l", 0.5f},
    {"mouthStretchRight", "lip_stretcher_r", 0.5f},    {"mouthUpperUpLeft", "upper_lip_raiser_l", 0.7f},
    {"mouthUpperUpRight", "upper_lip_raiser_r", 0.7f}, {"noseSneerLeft", "nose_wrinkler_l", 0.5f},
    {"noseSneerRight", "nose_wrinkler_r", 0.5f}};
// ช่องที่แยกริมฝีปากออกจากกัน (หรือต้องมีปากเปิดจึงเกิดได้) ต้องปิดเมื่อปากในกล้องปิดสนิท
constexpr std::string_view kParting[] = {"lower_lip_depressor_l", "lower_lip_depressor_r", "upper_lip_raiser_l",
                                         "upper_lip_raiser_r",    "lip_funneler_lb",       "lip_funneler_lt",
                                         "lip_funneler_rb",       "lip_funneler_rt",       "tongue_out"};

// หน้านิ่ง: เวลาที่ต้องเห็นหน้า และเวลาค่อยๆ เปลี่ยนมาใช้ค่าที่จำได้ (กันภาพกระตุก)
constexpr float kCalibrateTime = 1.0f, kAdaptTime = 0.4f;
constexpr std::size_t kCalibrateSamples = 10;
constexpr float kDead = 0.04f;  // การสั่นของโมเดลสีหน้าตอนหน้านิ่ง
constexpr float kTongueDead = 0.1f, kTongueFull = 0.8f;
// หลับตา: ตัวจับหน้าอ่านเปลือกตาปิดไม่สุด (ภาพจริงที่ทำให้ตาปิดสนิท ช่องตายังเหลือ 0.44-0.78)
// จึงรวมหลักฐานสองทาง (ช่องตาที่แคบลง + คะแนน eyeBlink ที่เพิ่ม) แล้วเทียบกับตาอีกข้างเพื่อจับการขยิบ
constexpr float kUsualOpening = 0.29f, kMinOpening = 0.15f, kBlinkRest = 0.3f;
constexpr float kShutStart = 0.27f, kShutFull = 0.62f, kWinkStart = 0.12f, kWinkSpan = 0.14f;
// มองลงหรือหยีตา (ยิ้ม) ช่องตาก็แคบลง มีช่องสีหน้าของมันเองแล้ว ห้ามนับซ้ำเป็นหลับตา
constexpr float kLidDown = 0.5f, kLidSquint = 0.3f, kMostNarrowed = 0.35f;
constexpr float kReopenTime = 0.035f;
// สายตา: ความกว้างตา 30 มม. ต่อรัศมีลูกตา 12 มม.
constexpr float kEyeRatio = 30.0f / 12.0f;
constexpr float kIrisForward = 0.11f;  // ต่อความกว้างตา
constexpr float kMaxYaw = 30 * kDegree, kMaxPitch = 22 * kDegree;
constexpr float kLookFull = 0.65f, kIrisPitch = 0.4f;
constexpr float kIrisRest = 0.115f;  // ตาดำสูงกว่าแนวหัวตา-หางตาเท่านี้เมื่อมองตรง ต่อความกว้างตา
// มองกล้องคือสบตาคนดู: เต็มที่เมื่อห่างกล้องไม่เกินค่าแรก และหมดผลที่ค่าหลัง
constexpr float kContactFull = 5 * kDegree, kContactNone = 10 * kDegree;
// จุดที่มองประจำ (ตัวละครบนจอ) ค่อยๆ เรียนเฉพาะตอนหันหน้าตรง ช่วงแรกเรียนเร็ว
constexpr float kFacing = 20 * kDegree, kStraight = 10 * kDegree, kFront = 25 * kDegree;
constexpr float kLearnFast = 3, kLearnSlow = 20;
constexpr float kFixed = 5 * kDegree, kGlance = 1;  // เหลือบสั้นกว่านี้ (วินาที) ไม่ใช่จุดที่มองประจำ
constexpr float kPatience = 6;  // หันข้างนานเกินนี้ถือว่านั่งแบบนั้นจริง
constexpr float kLipShut = 0.02f, kLipOpen = 0.08f;  // ช่องปากด้านในต่อความกว้างปาก
// หัวและไหล่
constexpr float kNeckShare = 0.4f, kSwayScale = 0.6f;
const Eigen::Array3f kTurnLow(-30 * kDegree, -55 * kDegree, -35 * kDegree);
const Eigen::Array3f kTurnHigh(35 * kDegree, 55 * kDegree, 35 * kDegree);
const Eigen::Array3f kSwayLimit(0.12f, 0.03f, 0.08f);
// จังหวะเวลา (วินาที)
constexpr float kHold = 0.4f, kRelax = 0.6f, kEnter = 0.15f, kBreathRate = 0.25f, kBlinkEvery = 4.0f;
constexpr float kCameraFrame = 1.0f / 30, kShortFrame = 1.0f / 120, kLongFrame = 1.0f / 15;
constexpr float kSpeedCutoff = 1.0f;

// One Euro filter: นิ่งเมื่อค่าแทบไม่เปลี่ยน ตามทันเมื่อขยับเร็ว
struct OneEuro {
  float min_cutoff, beta;
  Eigen::ArrayXf value{}, speed{};

  const Eigen::ArrayXf& operator()(const Eigen::ArrayXf& x, float dt) {
    if (value.size() != x.size()) {
      value = x;
      speed = Eigen::ArrayXf::Zero(x.size());
      return value;
    }
    const float turn = 2 * kPi * dt;
    speed += turn * kSpeedCutoff / (turn * kSpeedCutoff + 1) * ((x - value) / dt - speed);
    const Eigen::ArrayXf rate = turn * (min_cutoff + beta * speed.abs());
    value += rate / (rate + 1) * (x - value);
    return value;
  }
  void reset() { value.resize(0); }
};

int shape_index(std::string_view name) {
  const auto found = std::find(kBlendshapeNames.begin(), kBlendshapeNames.end(), name);
  if (found == kBlendshapeNames.end()) throw std::logic_error("ไม่มี blendshape ชื่อ " + std::string(name));
  return static_cast<int>(found - kBlendshapeNames.begin());
}

int channel_index(const std::vector<std::string>& names, std::string_view name) {
  const auto found = std::find(names.begin(), names.end(), name);
  if (found == names.end()) throw std::runtime_error("โมเดลหัวไม่มีช่องสีหน้า " + std::string(name));
  return static_cast<int>(found - names.begin());
}

struct Direct {
  int shape, channel;
  float usual, range;  // range โตตามที่ผู้ใช้ทำได้จริง จึงไม่ล้นในคนที่แสดงสีหน้าแรง
};

struct EyeChannels {
  int blink, squint, look_down, look_up;                // blendshape
  int closed, turn_left, turn_right, up, down, raiser;  // ช่องของตัวละคร
};

struct Channels {
  std::vector<Direct> direct;
  std::vector<int> parting;
  std::array<EyeChannels, 2> eyes;
  int jaw, toward, tongue;

  explicit Channels(const std::vector<std::string>& names)
      : eyes{eye(names, "Right", "_r"), eye(names, "Left", "_l")},
        jaw(channel_index(names, "jaw_drop")),
        toward(channel_index(names, "lips_toward")),
        tongue(channel_index(names, "tongue_out")) {
    for (const Retarget& r : kRetargets) {
      direct.push_back({shape_index(r.shape), channel_index(names, r.channel), r.range, r.range});
    }
    for (const std::string_view name : kParting) parting.push_back(channel_index(names, name));
  }

  static EyeChannels eye(const std::vector<std::string>& names, const std::string& side, const std::string& end) {
    const auto at = [&](const char* name) { return channel_index(names, name + end); };
    return {shape_index("eyeBlink" + side),    shape_index("eyeSquint" + side),  shape_index("eyeLookDown" + side),
            shape_index("eyeLookUp" + side),   at("eyes_closed"),                at("eyes_look_left"),
            at("eyes_look_right"),             at("eyes_look_up"),               at("eyes_look_down"),
            at("upper_lid_raiser")};
  }
};

Measure measure(const FaceObservation& face) {
  if (face.points.size() < kPoints) throw std::invalid_argument("จุดบนหน้าไม่ครบ");
  Measure m;
  m.head<kShapes>() = Eigen::Map<const Eigen::Array<float, kShapes, 1>>(face.blendshapes.data());
  m[kTongue] = face.tongue_out;

  const Eigen::Matrix3f scaled = face.pose.topLeftCorner<3, 3>();
  const Eigen::Matrix3f head = scaled / scaled.col(0).norm();
  const Eigen::AngleAxisf turn(head);
  m.segment<3>(kTurn) = turn.angle() * turn.axis().array();
  m.segment<3>(kPlace) = face.pose.topRightCorner<3, 1>().array() * 0.01f;  // ซม. -> ม.

  // พิกัดภาพ (y ลง, z ออกจากกล้อง) -> แกนเดียวกับท่าหัว
  const auto at = [&](int i) {
    const cv::Point3f& p = face.points[static_cast<std::size_t>(i)];
    return Eigen::Vector3f(p.x, -p.y, -p.z);
  };
  const auto span = [&](int a, int b) { return (at(a) - at(b)).norm(); };
  m[kLipGap] = span(13, 14) / std::max(span(61, 291), 1e-3f);
  for (int e = 0; e < 2; ++e) {
    const EyeMesh& eye = kEyes[static_cast<std::size_t>(e)];
    const float width = std::max(span(eye.outer, eye.inner), 1e-3f);
    float opening = 0;
    for (const auto& lid : eye.lids) opening += span(lid[0], lid[1]);
    m[kOpening + e] = opening / (3 * width);
    // หมุนกลับตามหัว เหลือเฉพาะการกลอกตา ความลึกของตาดำจาก MediaPipe ใช้ไม่ได้ (สองข้างต่างกันหลายเท่า)
    // จึงหาตำแหน่งบนระนาบหน้าที่ฉายลงภาพแล้วตรงกับที่เห็น โดยถือว่าตาดำยื่นพ้นแนวหัวตา-หางตาเท่าคนทั่วไป
    const Eigen::Vector2f seen = (at(eye.iris) - (at(eye.outer) + at(eye.inner)) / 2).head<2>() / width;
    const Eigen::Vector2f flat = seen - kIrisForward * head.topRightCorner<2, 1>();
    m.segment<2>(kIris + 2 * e) = (head.topLeftCorner<2, 2>().inverse() * flat).array();
  }
  return m;
}

// (yaw, pitch) ของทิศทาง บวกคือซ้ายของเจ้าของหน้า และลง
Eigen::Array2f direction_angles(const Eigen::Vector3f& v) {
  return {std::atan2(v.x(), v.z()), -std::atan2(v.y(), std::hypot(v.x(), v.z()))};
}
// หัวหันห่างจากทิศที่ชี้เข้ากล้องแค่ไหน ไม่ขึ้นกับหน้านิ่งที่จำไว้
Eigen::Array2f head_off_camera(const Measure& raw) {
  const Eigen::Matrix3f head = rotation_matrix<float>(raw.segment<3>(kTurn).matrix());
  return direction_angles(head.col(2)) - direction_angles(-raw.segment<3>(kPlace).matrix());
}
// สายตาห่างจากกล้องแค่ไหน
Eigen::Array2f gaze_off_camera(const Measure& raw) {
  const Eigen::Array2f iris = (raw.segment<2>(kIris) + raw.segment<2>(kIris + 2)) / 2;
  const Eigen::Array2f eye = (Eigen::Array2f(iris.x(), kIrisRest - iris.y()) * kEyeRatio).max(-1.0f).min(1.0f).asin();
  return head_off_camera(raw) + eye;
}

// กระพริบตาเองตอนไม่เห็นหน้า จังหวะไม่เท่ากันแต่ให้ผลเดิมที่เวลาเดิม
float idle_blink(double seconds) {
  const double cycle = std::floor(seconds / kBlinkEvery);
  const float offset = 0.1f + 0.7f * random_at(static_cast<std::uint32_t>(static_cast<std::int64_t>(cycle)));
  const float since = static_cast<float>(seconds - (cycle + offset) * kBlinkEvery);
  return smooth(0.0f, 0.07f, since) * (1 - smooth(0.1f, 0.23f, since));
}

}  // namespace

struct Performer::State {
  Channels channels;
  Eigen::Index count;  // จำนวนช่องสีหน้า

  bool calibrating = true;
  std::vector<Measure> samples;
  float sampled = 0, waited = 0;
  Measure neutral = Measure::Zero();
  float adapt = 0;  // 0 = ค่าดิบ, 1 = เทียบกับหน้านิ่ง

  OneEuro soft{2.0f, 3.0f}, turn{1.5f, 3.0f}, place{1.0f, 1.0f}, gaze{1.5f, 6.0f};
  Eigen::Array2f closed = Eigen::Array2f::Zero();
  Eigen::Array2f look = Eigen::Array2f::Zero();  // (yaw, pitch) ค้างไว้ขณะหลับตา
  Eigen::Array2f center = Eigen::Array2f::Zero();  // มุมตาเมื่อมองจุดที่มองประจำ
  Eigen::Array2f fixed = Eigen::Array2f::Zero();   // จุดที่กำลังจ้อง
  float held = 0, learned = 0;                     // เวลาที่จ้องจุดนี้ และเวลาที่เรียน center มาแล้ว

  Eigen::ArrayXf from, to, enter_from;
  double observed = -1e9, seen = -1e9, entered = -1e9;
  float period = kCameraFrame;
  bool visible = false;

  explicit State(const std::vector<std::string>& names)
      : channels(names), count(static_cast<Eigen::Index>(names.size())) {
    from = to = enter_from = Eigen::ArrayXf::Zero(count + kFrameExtra);
  }

  void learn(const Measure& now, float dt);
  void finish_calibration();
  void forget();
  Eigen::ArrayXf target(const Measure& raw, float dt);
  void shapes(const Measure& now, Eigen::ArrayXf& out);
  float shut_evidence(const Measure& raw, int e) const;
  Eigen::Array2f closure(const Measure& raw) const;
  Eigen::Array2f eye_angles(const Measure& raw, int e) const;
  Eigen::Array2f aim(const Measure& raw, const Eigen::Array2f& eye, const Eigen::Array2f& turned, float dt);
  void eyes(const Measure& raw, float dt, Eigen::ArrayXf& out);
  void mouth(const Measure& now, Eigen::ArrayXf& out) const;
  void body(const Measure& now, Eigen::ArrayXf& out) const;
  Eigen::ArrayXf live_at(double seconds) const;
  Eigen::ArrayXf frame_at(double seconds) const;
};

void Performer::State::learn(const Measure& now, float dt) {
  if (calibrating) {
    const float step = std::min(dt, 0.1f);  // ภาพที่ขาดช่วงไม่นับเป็นเวลาที่เห็นหน้า
    waited += step;
    // ตอนเพิ่งเปิดโปรแกรมมักยังหันไปจออื่น ห้ามจำท่านั้นเป็นหน้าตรง
    if (waited < kPatience && std::abs(head_off_camera(now).x()) > kFacing) return;
    samples.push_back(now);
    sampled += step;
    if (sampled >= kCalibrateTime && samples.size() >= kCalibrateSamples) finish_calibration();
  }
  adapt = std::clamp(adapt + (calibrating ? -dt : dt) / kAdaptTime, 0.0f, 1.0f);
}

// ใช้ค่ากลาง (median) ต่อช่อง การกระพริบตาหรือขยับชั่วครู่ระหว่างจำจึงไม่ติดมา
void Performer::State::finish_calibration() {
  std::vector<float> column(samples.size());
  for (int i = 0; i < kMeasures; ++i) {
    for (std::size_t s = 0; s < samples.size(); ++s) column[s] = samples[s][i];
    const auto middle = column.begin() + static_cast<std::ptrdiff_t>(column.size() / 2);
    std::nth_element(column.begin(), middle, column.end());
    neutral[i] = *middle;
  }
  // หลับตาตลอดช่วงจำ ต้องไม่ทำให้ตาปิดถูกนับเป็นตาปกติ
  neutral.segment<2>(kOpening) = neutral.segment<2>(kOpening).max(kMinOpening);
  for (Direct& d : channels.direct) d.range = d.usual;
  center.setZero();
  held = learned = 0;
  calibrating = false;
  samples.clear();
}

void Performer::State::forget() {
  soft.reset();
  turn.reset();
  place.reset();
  gaze.reset();
  closed.setZero();
  look.setZero();
}

Eigen::ArrayXf Performer::State::target(const Measure& raw, float dt) {
  learn(raw, dt);
  Measure now = raw;
  now.head<kSoft>() = soft(raw.head<kSoft>(), dt);
  now.segment<3>(kTurn) = turn(raw.segment<3>(kTurn), dt);
  now.segment<3>(kPlace) = place(raw.segment<3>(kPlace), dt);

  Eigen::ArrayXf out = Eigen::ArrayXf::Zero(count + kFrameExtra);
  shapes(now, out);
  mouth(now, out);
  body(now, out);
  eyes(raw, dt, out);  // ตาใช้ค่าดิบ การกระพริบต้องไม่ช้า และต้องรู้มุมหัวของตัวละครก่อน
  return out;
}

void Performer::State::shapes(const Measure& now, Eigen::ArrayXf& out) {
  const float dead = adapt * kDead;
  for (Direct& d : channels.direct) {
    const float rise = now[d.shape] - adapt * neutral[d.shape];
    if (adapt >= 1) d.range = std::max(d.range, rise);
    const float top = 1 + adapt * (d.range - 1);
    out[d.channel] = std::clamp((rise - dead) / (top - dead), 0.0f, 1.0f);
  }
  const float tongue = now[kTongue] - adapt * neutral[kTongue];
  out[channels.tongue] = std::clamp((tongue - kTongueDead) / (kTongueFull - kTongueDead), 0.0f, 1.0f);
}

// ปิดแค่ไหน: เอาค่าที่มากกว่าระหว่างช่องเปลือกตาจากจุดบนหน้า กับคะแนนกระพริบของโมเดล
float Performer::State::shut_evidence(const Measure& raw, int e) const {
  const EyeChannels& eye = channels.eyes[static_cast<std::size_t>(e)];
  const auto risen = [&](int i) { return std::max(0.0f, raw[i] - adapt * neutral[i]); };
  const float usual = kUsualOpening + adapt * (neutral[kOpening + e] - kUsualOpening);
  const float narrowed = std::max(0.0f, 1 - raw[kOpening + e] / usual);
  const float blink = std::max(0.0f, raw[eye.blink] - adapt * std::min(neutral[eye.blink], kBlinkRest));
  const float explained = kLidDown * risen(eye.look_down) + kLidSquint * risen(eye.squint);
  return narrowed + blink - std::min(explained, kMostNarrowed);
}
Eigen::Array2f Performer::State::closure(const Measure& raw) const {
  const Eigen::Array2f evidence(shut_evidence(raw, 0), shut_evidence(raw, 1));
  const Eigen::Array2f both = (evidence - kShutStart) / (kShutFull - kShutStart);
  const Eigen::Array2f wink = (evidence - evidence.reverse() - kWinkStart) / kWinkSpan;
  // เทียบข้างต่อข้างใช้ได้เมื่อรู้หน้านิ่งของคนนี้แล้ว (ตาสองข้างไม่เท่ากันแต่กำเนิด)
  return both.max(adapt * wink).max(0.0f).min(1.0f);
}

// (yaw, pitch) ของตาข้างเดียวเทียบกับหัว บวกคือซ้ายของเจ้าของหน้า และลง
Eigen::Array2f Performer::State::eye_angles(const Measure& raw, int e) const {
  const EyeChannels& eye = channels.eyes[static_cast<std::size_t>(e)];
  const Eigen::Array2f iris = raw.segment<2>(kIris + 2 * e);
  const Eigen::Array2f rest = neutral.segment<2>(kIris + 2 * e);
  const float yaw = std::asin(std::clamp((iris.x() - adapt * rest.x()) * kEyeRatio, -1.0f, 1.0f));
  const float lifted = std::asin(std::clamp((rest.y() - iris.y()) * kEyeRatio, -1.0f, 1.0f));
  const float scored = raw[eye.look_down] - raw[eye.look_up] - adapt * (neutral[eye.look_down] - neutral[eye.look_up]);
  const float shaped = std::clamp(scored / kLookFull, -1.0f, 1.0f) * kMaxPitch;
  // แนวตั้งตาดำมีอคติจากเปลือกตา จึงใช้ร่วมได้เมื่อรู้ค่าหน้านิ่งแล้วเท่านั้น
  return {yaw, shaped + adapt * kIrisPitch * (lifted - shaped)};
}

// มุมตาของตัวละคร: มองจุดที่มองประจำหรือมองกล้อง ตัวละครต้องสบตาคนดู
Eigen::Array2f Performer::State::aim(const Measure& raw, const Eigen::Array2f& eye, const Eigen::Array2f& turned,
                                     float dt) {
  const Eigen::Array2f off = gaze_off_camera(raw);
  const float contact = adapt * (1 - smooth(kContactFull, kContactNone, off.matrix().norm()));
  const Eigen::Array2f toward = eye + turned;
  if ((toward - fixed).abs().maxCoeff() > kFixed) {
    fixed = toward;
    held = 0;
  }
  held += dt;
  if (adapt >= 1 && held > kGlance && turned.abs().maxCoeff() < kStraight && off.abs().maxCoeff() < kFront) {
    learned += dt;
    center += (1 - contact) * dt / std::clamp(learned, kLearnFast, kLearnSlow) * (toward - center);
  }
  const Eigen::Array2f moved = eye - center;
  return moved + contact * (-turned - moved);
}

void Performer::State::eyes(const Measure& raw, float dt, Eigen::ArrayXf& out) {
  Eigen::Array2f seen_by;
  const Eigen::Array2f shut = closure(raw);
  for (int e = 0; e < 2; ++e) {
    const float now = shut[e];
    // ตอนปิดตามทันที ตอนเปิดหน่วงเล็กน้อยกันกระพือ
    closed[e] = now >= closed[e] ? now : closed[e] + (now - closed[e]) * (1 - std::exp(-dt / kReopenTime));
    seen_by[e] = 1 - smooth(0.3f, 0.7f, closed[e]);
  }
  // เฉลี่ยสองตากันตาเหล่ ตาที่หลับไม่นับ หลับทั้งคู่ค้างสายตาเดิม
  if (seen_by.sum() > 0.2f) {
    Eigen::Array2f now = (eye_angles(raw, 0) * seen_by[0] + eye_angles(raw, 1) * seen_by[1]) / seen_by.sum();
    now = aim(raw, now, {out[count + kFrameTurn + 1], out[count + kFrameTurn]}, dt);
    now = {std::clamp(now.x(), -kMaxYaw, kMaxYaw), std::clamp(now.y(), -kMaxPitch, kMaxPitch)};
    look = gaze(now, dt);
  }
  out[count + kFrameYaw] = look.x();
  out[count + kFramePitch] = look.y();
  for (int e = 0; e < 2; ++e) {
    const EyeChannels& eye = channels.eyes[static_cast<std::size_t>(e)];
    const float open = 1 - closed[e];
    out[eye.closed] = closed[e];
    out[eye.raiser] *= open;
    out[eye.turn_left] = std::max(0.0f, look.x()) / kMaxYaw;
    out[eye.turn_right] = std::max(0.0f, -look.x()) / kMaxYaw;
    out[eye.up] = std::max(0.0f, -look.y()) / kMaxPitch;
    out[eye.down] = std::max(0.0f, look.y()) / kMaxPitch * open;  // ซ้อนกับหลับตาแล้วเปลือกตาทะลุ
  }
}

// ปากในกล้องปิด ตัวละครต้องปิดสนิทด้วย (เสียง ป บ ม) แม้ขากรรไกรเปิดอยู่
void Performer::State::mouth(const Measure& now, Eigen::ArrayXf& out) const {
  const float shut = 1 - smooth(kLipShut, kLipOpen, now[kLipGap]);
  for (const int c : channels.parting) out[c] *= 1 - shut;
  // lips_toward เกิน jaw_drop แล้วริมฝีปากโมเดลทะลุกัน
  const float jaw = out[channels.jaw];
  out[channels.toward] = std::min(jaw, std::max(out[channels.toward], shut * jaw));
}

void Performer::State::body(const Measure& now, Eigen::ArrayXf& out) const {
  const Eigen::Matrix3f head = rotation_matrix<float>(now.segment<3>(kTurn).matrix());
  const Eigen::Matrix3f rest = rotation_matrix<float>(adapt * neutral.segment<3>(kTurn).matrix());
  const Eigen::AngleAxisf relative(Eigen::Matrix3f(head * rest.transpose()));
  out.segment<3>(count + kFrameTurn) =
      (relative.angle() * relative.axis().array()).max(kTurnLow).min(kTurnHigh);
  const Eigen::Array3f moved = now.segment<3>(kPlace) - neutral.segment<3>(kPlace);
  out.segment<3>(count + kFrameSway) = (moved * (kSwayScale * adapt)).max(-kSwayLimit).min(kSwayLimit);
}

// ไล่ถึงค่าใหม่ในครึ่งเฟรมกล้อง จอที่วาดถี่กว่าจึงลื่นโดยหน่วงไม่เกินนั้น
Eigen::ArrayXf Performer::State::live_at(double seconds) const {
  const float t = std::clamp(static_cast<float>(seconds - observed) / (0.5f * period), 0.0f, 1.0f);
  return from + t * (to - from);
}

Eigen::ArrayXf Performer::State::frame_at(double seconds) const {
  Eigen::ArrayXf frame = live_at(seconds);
  const float gone = smooth(kHold, kHold + kRelax, static_cast<float>(seconds - seen));
  if (gone > 0) {
    Eigen::ArrayXf resting = Eigen::ArrayXf::Zero(frame.size());
    for (const EyeChannels& eye : channels.eyes) resting[eye.closed] = idle_blink(seconds);
    frame += gone * (resting - frame);
  }
  const float in = smooth(0.0f, kEnter, static_cast<float>(seconds - entered));
  if (in < 1) frame = enter_from + in * (frame - enter_from);
  return frame;
}

Performer::Performer(const std::vector<std::string>& expression_names)
    : state_(std::make_unique<State>(expression_names)) {}

Performer::~Performer() = default;

void Performer::calibrate() {
  state_->calibrating = true;
  state_->samples.clear();
  state_->sampled = 0;
  state_->waited = kPatience;  // สั่งเองแล้ว ทิศที่หันอยู่ตอนนี้คือหน้าตรง
}

bool Performer::calibrating() const { return state_->calibrating; }

void Performer::observe(const std::optional<FaceObservation>& face, cv::Size, double seconds) {
  State& s = *state_;
  if (!face) {
    s.visible = false;
    return;
  }
  const bool lost = seconds - s.seen > kHold;
  const bool back = lost || !s.visible;
  const float dt = lost ? kCameraFrame : std::max(static_cast<float>(seconds - s.seen), kShortFrame);
  if (back) {  // เริ่มจากภาพที่แสดงอยู่ จะได้ไม่กระโดด
    s.enter_from = s.frame_at(seconds);
    s.entered = seconds;
  }
  if (lost) s.forget();
  const Eigen::ArrayXf shown = s.live_at(seconds);
  s.to = s.target(measure(*face), dt);
  s.from = back ? s.to : shown;
  s.period = std::min(dt, kLongFrame);
  s.observed = s.seen = seconds;
  s.visible = true;
}

ActorPose Performer::pose(double seconds) {
  const State& s = *state_;
  const Eigen::ArrayXf frame = s.frame_at(seconds);
  ActorPose result;
  result.expression.assign(frame.data(), frame.data() + s.count);
  const Eigen::Vector3f turn = frame.segment<3>(s.count + kFrameTurn).matrix();
  result.rotations.col(kNeck) = kNeckShare * turn;  // แกนเดียวกัน สองข้อต่อรวมกันได้มุมหัวพอดี
  result.rotations.col(kHead) = (1 - kNeckShare) * turn;
  const Eigen::AngleAxisf eye(Eigen::AngleAxisf(frame[s.count + kFrameYaw], Eigen::Vector3f::UnitY()) *
                              Eigen::AngleAxisf(frame[s.count + kFramePitch], Eigen::Vector3f::UnitX()));
  result.rotations.col(kLeftEye) = eye.angle() * eye.axis();
  result.rotations.col(kRightEye) = result.rotations.col(kLeftEye);
  result.sway = frame.segment<3>(s.count + kFrameSway).matrix();
  result.breath = static_cast<float>(std::sin(2 * std::numbers::pi * kBreathRate * seconds));
  return result;
}

}  // namespace cloneface
