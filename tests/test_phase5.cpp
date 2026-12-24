// ตัวแปลงหน้าจากกล้องเป็นท่าตัวละคร (live_face/performer)
// ส่วนแรกใช้ผลจับหน้าจริงของ tests/data/face_01.jpg แล้วแก้ blendshape/จุดบนหน้าเพื่อคุมสิ่งที่ "กล้องเห็น"
// ส่วนหลังใช้ตัวจับหน้าจริงกับภาพทดสอบและภาพกลับซ้ายขวา
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <iostream>
#include <numbers>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <random>

#include <Eigen/Geometry>

#include "core/gnm_model.h"
#include "live_face/gaze.h"
#include "live_face/performer.h"

namespace fs = std::filesystem;
using cloneface::ActorPose;
using cloneface::FaceObservation;
using cloneface::Performer;

namespace {

constexpr double kCamera = 1.0 / 30;
constexpr float kDegree = std::numbers::pi_v<float> / 180;
int failures = 0;
std::vector<std::string> names;

void report(const std::string& name, bool passed, double value, const char* relation, double limit) {
  failures += !passed;
  std::cout << (passed ? "ผ่าน  " : "ไม่ผ่าน  ") << name << std::format(": {:.4f} (เกณฑ์ {} {})\n", value, relation, limit);
}
void at_most(const std::string& name, double value, double limit) { report(name, value <= limit, value, "<=", limit); }
void at_least(const std::string& name, double value, double limit) { report(name, value >= limit, value, ">=", limit); }

float value(const ActorPose& pose, const std::string& name) {
  const auto found = std::find(names.begin(), names.end(), name);
  if (found == names.end()) throw std::runtime_error("ไม่มีช่อง " + name);
  return pose.expression.at(static_cast<std::size_t>(found - names.begin()));
}
// มุมหัวรวมคอ+หัว เป็น axis-angle หน่วยองศา
Eigen::Vector3f head_of(const ActorPose& pose) {
  const Eigen::Matrix3f total = cloneface::rotation_matrix<float>(pose.rotations.col(cloneface::kNeck)) *
                                cloneface::rotation_matrix<float>(pose.rotations.col(cloneface::kHead));
  const Eigen::AngleAxisf turn(total);
  return turn.angle() * turn.axis() / kDegree;
}
float eye_yaw(const ActorPose& pose) { return pose.rotations(1, cloneface::kLeftEye) / kDegree; }
float eye_pitch(const ActorPose& pose) { return pose.rotations(0, cloneface::kLeftEye) / kDegree; }

// ---------- แก้สิ่งที่กล้องเห็น ----------

void set(FaceObservation& face, std::string_view name, float score) {
  const auto found = std::find(cloneface::kBlendshapeNames.begin(), cloneface::kBlendshapeNames.end(), name);
  if (found == cloneface::kBlendshapeNames.end()) throw std::runtime_error("ไม่มี blendshape");
  face.blendshapes[static_cast<std::size_t>(found - cloneface::kBlendshapeNames.begin())] = score;
}
FaceObservation with(FaceObservation face, std::initializer_list<std::pair<const char*, float>> scores) {
  for (const auto& [name, score] : scores) set(face, name, score);
  return face;
}
Eigen::Vector3f camera(const cv::Point3f& p) { return {p.x, -p.y, -p.z}; }
cv::Point3f pixel(const Eigen::Vector3f& v) { return {v.x(), -v.y(), -v.z()}; }

// หรี่เปลือกตา: ดึงจุดเปลือกบนเข้าหาเปลือกล่างจนเหลือช่องเปิดตามสัดส่วน
FaceObservation lid(FaceObservation face, bool left, float aperture) {
  const int pairs[2][3][2] = {{{159, 145}, {158, 153}, {160, 144}}, {{386, 374}, {385, 380}, {387, 373}}};
  for (const auto& pair : pairs[left]) {
    const cv::Point3f low = face.points[static_cast<std::size_t>(pair[1])];
    cv::Point3f& up = face.points[static_cast<std::size_t>(pair[0])];
    up = low + aperture * (up - low);
  }
  return face;
}
// เลื่อนตาดำข้างหนึ่งตามแกนของหัว หน่วยเป็นสัดส่วนของความกว้างตา x บวกคือซ้ายของเจ้าของหน้า y บวกคือขึ้น
FaceObservation iris(FaceObservation face, bool left, float x, float y) {
  const Eigen::Matrix3f head = face.pose.topLeftCorner<3, 3>().normalized() * std::sqrt(3.0f);
  const std::size_t outer = left ? 263 : 33, inner = left ? 362 : 133, first = left ? 473 : 468;
  const float width = (camera(face.points[outer]) - camera(face.points[inner])).norm();
  const Eigen::Vector3f move = head * Eigen::Vector3f(x, y, 0) * width;
  for (std::size_t i = first; i < first + 5; ++i) face.points[i] = pixel(camera(face.points[i]) + move);
  return face;
}
FaceObservation look(const FaceObservation& face, float x, float y) { return iris(iris(face, false, x, y), true, x, y); }

// หมุนทั้งหัวในแกนกล้อง ท่าที่ได้เทียบกับภาพเดิมคือ q พอดี
FaceObservation turned(FaceObservation face, const Eigen::Vector3f& axis, float degrees) {
  const Eigen::Matrix3f q = Eigen::AngleAxisf(degrees * kDegree, axis).toRotationMatrix();
  Eigen::Vector3f center = Eigen::Vector3f::Zero();
  for (const cv::Point3f& p : face.points) center += camera(p) / static_cast<float>(face.points.size());
  for (cv::Point3f& p : face.points) p = pixel(q * (camera(p) - center) + center);
  face.pose.topLeftCorner<3, 3>() = q * face.pose.topLeftCorner<3, 3>();
  return face;
}

// ตาดำมองตรงตามกายวิภาค แล้วหันหัว แต่ความลึกของตาดำผิดแบบที่ MediaPipe ให้มาจริง (สองข้างไม่เท่ากัน)
FaceObservation bad_iris_depth(FaceObservation face, float yaw) {
  const Eigen::Matrix3f head = face.pose.topLeftCorner<3, 3>().normalized() * std::sqrt(3.0f);
  for (const auto& [outer, inner, center] : {std::array<std::size_t, 3>{33, 133, 468}, {263, 362, 473}}) {
    const Eigen::Vector3f a = camera(face.points[outer]), b = camera(face.points[inner]);
    face.points[center] = pixel((a + b) / 2 + head * Eigen::Vector3f(0, 0.1f, 0.11f) * (a - b).norm());
  }
  face = turned(std::move(face), Eigen::Vector3f::UnitY(), yaw);
  const float width = (camera(face.points[33]) - camera(face.points[133])).norm();
  face.points[468].z -= 0.1f * width;
  face.points[473].z -= 0.5f * width;
  return face;
}

// ---------- ตัวป้อนภาพ ----------

struct Rig {
  Performer performer{names};
  double now = 0;

  // หนึ่งภาพจากกล้อง แล้ววาดครึ่งเฟรมถัดมา
  ActorPose step(const std::optional<FaceObservation>& face) {
    now += kCamera;
    performer.observe(face, {384, 480}, now);
    return performer.pose(now + kCamera / 2);
  }
  ActorPose run(const std::optional<FaceObservation>& face, double seconds) {
    ActorPose pose;
    for (int i = 0; i < std::lround(seconds / kCamera); ++i) pose = step(face);
    return pose;
  }
};
// จำหน้านิ่งจากภาพนี้เสร็จและเลื่อนมาใช้เต็มที่แล้ว
std::unique_ptr<Rig> settled(const FaceObservation& neutral) {
  auto rig = std::make_unique<Rig>();
  rig->run(neutral, 2.0);
  return rig;
}

float largest(const ActorPose& pose) {
  float result = 0;
  for (std::size_t i = 0; i < pose.expression.size(); ++i) {
    if (names[i].starts_with("upper_lid_raiser")) continue;  // หน้านิ่งยกเปลือกตาไว้เสมอ ไม่ให้ดูเหม่อ
    result = std::max(result, std::abs(pose.expression[i]));
  }
  return result;
}

// ---------- กรณีทดสอบ ----------

void test_names() {
  std::vector<std::string> extra = names;
  extra.emplace_back("no_such_channel");
  Performer performer(extra);
  performer.observe({}, {384, 480}, kCamera);
  at_most("ช่องที่ไม่รู้จักต้องเป็น 0", std::abs(performer.pose(kCamera).expression.back()), 0);
  std::erase(extra, "jaw_drop");
  bool threw = false;
  try {
    Performer broken(extra);
  } catch (const std::exception&) {
    threw = true;
  }
  at_least("ขาด jaw_drop ต้อง throw", threw, 1);
}

void test_calibration(const FaceObservation& base) {
  Rig rig;
  const ActorPose raw = rig.run(base, 0.5);
  at_least("ระหว่างจำหน้านิ่งยังรายงานว่ากำลังจำ", rig.performer.calibrating(), 1);
  at_least("ระหว่างจำ ยิ้มออกตามค่าดิบ", value(raw, "lip_corner_puller_l"), 0.5);
  rig.run(base, 0.7);
  at_most("เห็นหน้า 1.2 วินาทีแล้วจำเสร็จ", rig.performer.calibrating(), 0);
  const ActorPose still = rig.run(base, 1.0);
  at_most("หน้านิ่ง: ช่องสีหน้ามากสุด", largest(still), 0.02);
  at_least("หน้านิ่ง: เปลือกตาบนพ้นรูม่านตา", value(still, "upper_lid_raiser_l"), 0.35);
  at_most("หน้านิ่ง: มุมหัว (องศา)", head_of(still).norm(), 0.5);
  at_most("หน้านิ่ง: มุมตา (องศา)", std::hypot(eye_yaw(still), eye_pitch(still)), 0.5);
  at_most("หน้านิ่ง: ไหล่เอน (เมตร)", still.sway.norm(), 0.001);
  rig.performer.calibrate();
  at_least("สั่งจำใหม่แล้วกลับมากำลังจำ", rig.performer.calibrating(), 1);
}

void test_gain(const FaceObservation& base) {
  auto rig = settled(with(base, {{"browDownLeft", 0.0f}}));
  const float small = value(rig->run(with(base, {{"browDownLeft", 0.25f}}), 0.5), "brow_lowerer_l");
  // (0.25 - dead 0.04) / (0.5 - 0.04) = 0.457
  at_least("ขมวดคิ้วเบา 0.25 อ่านได้ชัด", small, 0.40);
  at_most("กำลังขยายไม่เกิน 2.2 เท่า", small / 0.25, 2.2);
  at_most("สั่น 0.03 รอบหน้านิ่งไม่ขยับ", value(rig->run(with(base, {{"browDownLeft", 0.03f}}), 1.0), "brow_lowerer_l"), 0.001);
  at_most("ข้างขวาไม่ขยับตาม", value(rig->run(with(base, {{"browDownLeft", 0.25f}}), 0.5), "brow_lowerer_r"), 0.02);
  at_least("ทำแรงสุด 0.9 ได้ 1", value(rig->run(with(base, {{"browDownLeft", 0.9f}}), 0.5), "brow_lowerer_l"), 0.99);
  const float after = value(rig->run(with(base, {{"browDownLeft", 0.25f}}), 1.0), "brow_lowerer_l");
  at_most("หลังเห็นค่าแรงสุด ช่วงปรับตามผู้ใช้ (0.25 เบาลง)", after, small - 0.1);
}

void test_wink(const FaceObservation& base) {
  for (const bool left : {true, false}) {
    auto rig = settled(base);
    FaceObservation wink = lid(base, left, 0.15f);
    set(wink, left ? "eyeBlinkLeft" : "eyeBlinkRight", 0.75f);
    set(wink, left ? "eyeBlinkRight" : "eyeBlinkLeft", 0.3f);  // โมเดลมักรั่วไปอีกข้าง
    const ActorPose pose = rig->run(wink, 0.3);
    const std::string side = left ? "ซ้าย" : "ขวา";
    at_least("ขยิบตา" + side + ": ข้างที่ขยิบ", value(pose, left ? "eyes_closed_l" : "eyes_closed_r"), 0.99);
    at_most("ขยิบตา" + side + ": อีกข้าง", value(pose, left ? "eyes_closed_r" : "eyes_closed_l"), 0.05);
  }
  auto rig = settled(base);
  at_least("หลับจากรูปเปลือกตาอย่างเดียว", value(rig->run(lid(base, true, 0.15f), 0.3), "eyes_closed_l"), 0.9);
  rig->run(base, 0.5);
  at_least("หลับจากคะแนนโมเดลอย่างเดียว", value(rig->run(with(base, {{"eyeBlinkLeft", 0.75f}}), 0.3), "eyes_closed_l"), 0.9);
}

void test_blink_latency(const FaceObservation& base) {
  auto rig = settled(base);
  const FaceObservation shut = with(lid(lid(base, false, 0.15f), true, 0.15f), {{"eyeBlinkLeft", 0.75f}, {"eyeBlinkRight", 0.75f}});
  const ActorPose first = rig->step(shut);
  at_least("กระพริบ: ปิดภายในภาพเดียว (ครึ่งเฟรมหลังภาพ)", value(first, "eyes_closed_l"), 0.9);
  at_least("จอวาดระหว่างนั้นเห็นตาปิดครึ่งทาง", value(rig->performer.pose(rig->now + kCamera / 4), "eyes_closed_l"), 0.3);
  at_most("ลืมตาแล้วเปิดภายใน 3 ภาพ", value(rig->run(base, 3 * kCamera), "eyes_closed_l"), 0.1);
}

void test_look_down(const FaceObservation& base) {
  auto rig = settled(base);
  FaceObservation down = lid(lid(base, false, 0.65f), true, 0.65f);
  down = with(down, {{"eyeLookDownLeft", 0.75f}, {"eyeLookDownRight", 0.75f}, {"eyeBlinkLeft", 0.45f}, {"eyeBlinkRight", 0.45f}});
  const ActorPose pose = rig->run(down, 0.5);
  at_most("มองลงไม่นับเป็นหลับตา", value(pose, "eyes_closed_l"), 0.4);
  at_least("มองลง: ตาก้ม (องศา)", eye_pitch(pose), 8);
  at_least("มองลง: เปลือกตาตาม", value(pose, "eyes_look_down_r"), 0.3);
  // ยิ้มจนตาหยี: ช่องตาแคบลงเท่ากันแต่ lid_tightener รับไปแล้ว
  rig->run(base, 1.0);
  const FaceObservation squint = with(lid(lid(base, false, 0.65f), true, 0.65f), {{"eyeSquintLeft", 0.8f}, {"eyeSquintRight", 0.8f}});
  const ActorPose smiling = rig->run(squint, 0.5);
  at_most("ยิ้มตาหยีไม่กลายเป็นหลับตา", std::max(value(smiling, "eyes_closed_l"), value(smiling, "eyes_closed_r")), 0.15);
  at_least("ยิ้มตาหยี: เปลือกตาล่างดันขึ้น", value(smiling, "lid_tightener_l"), 0.4);
}

void test_gaze(const FaceObservation& base) {
  auto rig = settled(base);
  const ActorPose left = rig->run(look(base, 0.1f, 0), 0.5);  // asin(0.1 * 2.5) = 14.5 องศา
  at_least("มองซ้ายของตัวเอง: yaw เป็นบวก", eye_yaw(left), 12);
  at_most("มองซ้าย: yaw ไม่เกินจริง", eye_yaw(left), 17);
  at_least("เปลือกตาตามไปซ้าย", std::min(value(left, "eyes_look_left_l"), value(left, "eyes_look_left_r")), 0.3);
  at_most("ไม่มีช่องมองขวา", std::max(value(left, "eyes_look_right_l"), value(left, "eyes_look_right_r")), 0);
  at_most("มองขวา: yaw เป็นลบ", eye_yaw(rig->run(look(base, -0.1f, 0), 0.5)), -12);
  at_least("ตาดำลง: pitch บวก", eye_pitch(rig->run(look(base, 0, -0.1f), 0.5)), 3);
  at_most("ตาดำขึ้น: pitch ลบ", eye_pitch(rig->run(look(base, 0, 0.2f), 0.5)), -3);

  auto depth = settled(bad_iris_depth(base, 0));
  for (const float yaw : {-35.0f, 35.0f}) {
    const ActorPose turning = depth->run(bad_iris_depth(base, yaw), 1.0);
    at_most("หันหัวขณะความลึกตาดำผิด: สายตาไม่เหลือก (องศา)", std::hypot(eye_yaw(turning), eye_pitch(turning)), 3);
  }

  const float held = eye_yaw(rig->run(look(base, 0.1f, 0), 0.5));
  const FaceObservation shut = look(lid(lid(base, false, 0.1f), true, 0.1f), -0.2f, 0);
  at_most("หลับตาแล้วสายตาค้างที่เดิม (องศา)", std::abs(eye_yaw(rig->run(shut, 0.5)) - held), 1);
  const FaceObservation wink = iris(lid(look(base, 0.1f, 0), true, 0.1f), true, -0.3f, 0);
  at_least("ขยิบซ้าย: สายตาตามตาที่ลืม", eye_yaw(rig->run(wink, 0.5)), 12);

  rig->run(base, 1.0);
  rig->run(look(base, 0.15f, 0), 2 * kCamera);
  const float fast = eye_yaw(rig->performer.pose(rig->now + kCamera / 2));
  const float settled_yaw = eye_yaw(rig->run(look(base, 0.15f, 0), 1.0));
  at_least("กวาดตาเร็ว: ถึง 85% ใน 2 ภาพ", fast / settled_yaw, 0.85);
}

float off_center(const ActorPose& pose) { return std::hypot(eye_yaw(pose), eye_pitch(pose)); }

// มองกล้องพอดี: ตาดำอยู่ตำแหน่งกลางของตา แล้วกลอกชดเชยมุมหัวที่ห่างจากทิศเข้ากล้อง
FaceObservation at_camera(FaceObservation face) {
  const Eigen::Matrix3f head = face.pose.topLeftCorner<3, 3>().normalized() * std::sqrt(3.0f);
  const Eigen::Vector3f aim = head.transpose() * -face.pose.topRightCorner<3, 1>().normalized();
  for (const auto& [outer, inner, first] : {std::array<std::size_t, 3>{33, 133, 468}, {263, 362, 473}}) {
    const Eigen::Vector3f a = camera(face.points[outer]), b = camera(face.points[inner]);
    const Eigen::Vector3f local(aim.x() * 0.4f, 0.115f + aim.y() * 0.4f, 0.11f);
    face.points[first] = pixel((a + b) / 2 + head * local * (a - b).norm());
  }
  return face;
}

// base มองต่ำกว่ากล้องราว 14 องศา เหมือนคนที่มองตัวละครบนจอ
void test_eye_contact(const FaceObservation& base) {
  const FaceObservation contact = at_camera(base);
  auto rig = settled(base);
  at_most("จำตอนมองจอ แล้วมองกล้อง: ตัวละครสบตา (องศา)", off_center(rig->run(contact, 0.5)), 2);
  at_most("กลับมามองจอ: ยังสบตา (องศา)", off_center(rig->run(base, 0.5)), 2);

  // จำไปตอนตามองที่อื่น แล้วกลับมามองจอ
  rig = settled(look(base, -0.1f, 0));
  at_least("จำผิดจุด: ตาเบี้ยวจริงก่อนแก้ตัว (องศา)", off_center(rig->run(base, 0.5)), 8);
  at_most("จำผิดจุด: มองจอ 15 วินาทีแล้วตาตรง (องศา)", off_center(rig->run(base, 15)), 3);
  at_least("เหลือบค้าง 3 วินาทีตายังไม่ถูกดึงกลับ (องศา)", eye_yaw(rig->run(look(base, 0.1f, 0), 3)), 10);

  // ตอนเปิดโปรแกรมหันไปจออื่น
  rig = std::make_unique<Rig>();
  rig->run(turned(base, Eigen::Vector3f::UnitY(), -30), 2);
  at_least("เปิดตอนหันไปจออื่น: ยังไม่จำท่านั้น", rig->performer.calibrating() ? 1 : 0, 1);
  const ActorPose back = rig->run(base, 2);
  at_most("หันกลับมา: หัวตรง (องศา)", std::abs(head_of(back).y()), 1);
  at_most("หันกลับมา: ตาตรง (องศา)", off_center(back), 1);
  rig->run(turned(base, Eigen::Vector3f::UnitY(), -30), 0.5);
  rig->performer.calibrate();
  rig->run(turned(base, Eigen::Vector3f::UnitY(), -30), 2);
  at_most("กด Space ขณะหัน: จำทันที", rig->performer.calibrating() ? 1 : 0, 0);
}

// ตาสองข้างต้องเล็งมาที่คนดู ไม่ใช่มองขนานกันทะลุคนดูไป
void test_focus() {
  Eigen::Matrix<float, 3, cloneface::kJointCount> joints;
  joints << 0, 0, 0.032f, -0.032f, 0.18f, 0.26f, 0.303f, 0.303f, 0, 0.02f, 0.099f, 0.099f;
  const std::vector<std::int32_t> parents = {-1, 0, 1, 1};
  // ระยะที่แนวสายตาผ่านห่างจากจุดหมาย (เมตร) ข้างที่แย่กว่า
  const auto miss = [&](const ActorPose& pose, const Eigen::Vector3f& at) {
    const auto transforms = cloneface::joint_transforms<float>(joints, pose.rotations, parents);
    float worst = 0;
    for (const std::size_t eye : {2, 3}) {
      const Eigen::Vector3f from = transforms[eye].leftCols<3>() * joints.col(static_cast<Eigen::Index>(eye)) + transforms[eye].col(3) + pose.sway;
      worst = std::max(worst, (at - from).cross(transforms[eye].col(2).normalized()).norm());
    }
    return worst;
  };
  const Eigen::Vector3f viewer(0, 0.29f, 0.82f);
  ActorPose pose;
  at_least("ก่อนปรับ: ตาขนานกัน พลาดคนดู (ม.)", miss(pose, viewer), 0.03);
  cloneface::focus_eyes(pose, joints, parents, viewer);
  at_most("มองคนดู: สองตาเล็งจุดเดียวกัน (ม.)", miss(pose, viewer), 0.002);
  pose = {};
  pose.rotations(1, cloneface::kHead) = 20 * kDegree;
  pose.rotations(1, cloneface::kLeftEye) = pose.rotations(1, cloneface::kRightEye) = -20 * kDegree;
  pose.sway = {0.05f, 0, 0.02f};
  cloneface::focus_eyes(pose, joints, parents, viewer);
  at_most("หันหน้าและเอนตัวแต่ยังมองคนดู (ม.)", miss(pose, viewer), 0.002);
  pose = {};
  cloneface::focus_eyes(pose, joints, parents, {0, -0.4f, 4.6f});
  at_most("ดูเต็มตัวจากระยะไกล (ม.)", miss(pose, {0, -0.4f, 4.6f}), 0.01);
  pose = {};
  cloneface::focus_eyes(pose, joints, parents, {0.8f, 0.3f, 0});
  at_most("หมุนไปดูด้านข้าง: ตาไม่เหลือกตาม (องศา)", std::abs((eye_yaw(pose) + pose.rotations(1, cloneface::kRightEye) / kDegree) / 2), 1);
}

void test_head(const FaceObservation& base) {
  auto rig = settled(base);
  const ActorPose left = rig->run(turned(base, Eigen::Vector3f::UnitY(), 20), 1.0);
  at_most("หันซ้าย 20 องศา: คลาดจากจริง", (head_of(left) - Eigen::Vector3f(0, 20, 0)).norm(), 0.5);
  at_most("คอรับ 0.4", std::abs(left.rotations(1, cloneface::kNeck) / kDegree - 8), 0.3);
  at_most("หันหัวอย่างเดียว ตาไม่ถูกนับว่ากลอก (องศา)", std::hypot(eye_yaw(left), eye_pitch(left)), 1.5);
  const ActorPose down = rig->run(turned(base, Eigen::Vector3f::UnitX(), 15), 1.0);
  at_most("ก้ม 15 องศา (x บวก)", (head_of(down) - Eigen::Vector3f(15, 0, 0)).norm(), 0.5);
  const ActorPose roll = rig->run(turned(base, Eigen::Vector3f::UnitZ(), 10), 1.0);
  at_most("เอียงคอ 10 องศา (z บวก)", (head_of(roll) - Eigen::Vector3f(0, 0, 10)).norm(), 0.5);
  const ActorPose far = rig->run(turned(base, Eigen::Vector3f::UnitY(), 80), 1.0);
  at_most("หัน 80 องศาถูกจำกัด", head_of(far).y(), 55.1);
}

void test_sway(const FaceObservation& base) {
  auto rig = settled(base);
  FaceObservation moved = base;
  moved.pose(0, 3) += 10;  // ซม.
  moved.pose(2, 3) += 10;
  const ActorPose near = rig->run(moved, 2.0);
  at_most("ขยับ 10 ซม. ไหล่เอน x 0.06 ม.", std::abs(near.sway.x() - 0.06f), 0.003);
  at_most("เข้าใกล้ 10 ซม. z 0.06 ม.", std::abs(near.sway.z() - 0.06f), 0.003);
  moved.pose(0, 3) += 90;
  at_most("ขยับ 1 ม. จำกัดที่ 0.12", std::abs(rig->run(moved, 2.0).sway.x() - 0.12f), 0.001);
  float low = 1, high = -1;
  for (int i = 0; i < 480; ++i) {
    const float breath = rig->performer.pose(rig->now + i / 60.0).breath;
    low = std::min(low, breath), high = std::max(high, breath);
  }
  at_least("การหายใจแกว่งครบช่วง", high - low, 1.99);
}

// วาด 60 เฟรมต่อวินาที กล้อง 30 ภาพ คืนการเปลี่ยนแปลงมากสุดต่อเฟรมจอของมุมหัวและช่องสีหน้าที่ไม่ใช่ตา
std::pair<float, float> biggest_jump(Rig& rig, const std::optional<FaceObservation>& face, double seconds) {
  ActorPose previous = rig.performer.pose(rig.now);
  float head = 0, shape = 0;
  for (int i = 1; i <= std::lround(seconds * 60); ++i) {
    if (i % 2 == 0) {
      rig.now += kCamera;
      rig.performer.observe(face, {384, 480}, rig.now);
    }
    const ActorPose pose = rig.performer.pose(rig.now + (i % 2) * kCamera / 2);
    head = std::max(head, (head_of(pose) - head_of(previous)).norm());
    for (std::size_t c = 0; c < pose.expression.size(); ++c) {
      if (names[c].starts_with("eyes_closed")) continue;
      shape = std::max(shape, std::abs(pose.expression[c] - previous.expression[c]));
    }
    previous = pose;
  }
  return {head, shape};
}

void test_lost(const FaceObservation& base) {
  auto rig = settled(base);
  const FaceObservation raised = turned(with(base, {{"browInnerUp", 0.8f}}), Eigen::Vector3f::UnitY(), 20);
  const float shown = value(rig->run(raised, 1.0), "inner_brow_raiser_l");
  at_least("หน้าหาย 0.3 วินาที ยังค้างท่าเดิม", value(rig->run({}, 0.3), "inner_brow_raiser_l"), 0.95 * shown);
  const auto [head, shape] = biggest_jump(*rig, {}, 1.2);
  at_most("กลับหน้าพักไม่กระตุก: หัว (องศา/เฟรมจอ)", head, 2);
  at_most("กลับหน้าพักไม่กระตุก: สีหน้า", shape, 0.1);
  const ActorPose rest = rig->step({});
  at_most("หายนานแล้วกลับหน้าพัก: คิ้ว", value(rest, "inner_brow_raiser_l"), 0.001);
  at_most("หายนานแล้วกลับหน้าพัก: หัว", head_of(rest).norm(), 0.01);
  int blinks = 0, shut = 0;
  bool closed = false;
  for (int i = 0; i < 1200; ++i) {  // 20 วินาที ที่ 60 เฟรม
    const float lid_now = value(rig->performer.pose(rig->now + i / 60.0), "eyes_closed_l");
    blinks += !closed && lid_now > 0.9f;
    closed = lid_now > 0.9f;
    shut += lid_now > 0.5f;
  }
  at_least("กระพริบเองขณะไม่เห็นหน้า (ครั้ง/20 วินาที)", blinks, 3);
  at_most("กระพริบเองไม่ถี่เกิน", blinks, 7);
  at_most("ส่วนใหญ่ลืมตา", shut / 1200.0, 0.1);
  rig->now += 20;
  const auto [back_head, back_shape] = biggest_jump(*rig, raised, 0.25);
  at_most("หน้ากลับมาไม่กระโดด: หัว (องศา/เฟรมจอ)", back_head, 4);
  at_most("หน้ากลับมาไม่กระโดด: สีหน้า", back_shape, 0.2);
  at_least("กลับถึงท่าจริงใน 0.25 วินาที (หัว องศา)", head_of(rig->performer.pose(rig->now + kCamera)).y(), 19);
}

FaceObservation noisy(FaceObservation face, std::mt19937& random) {
  std::normal_distribution<float> unit(0, 1);
  for (cv::Point3f& p : face.points) p += 0.5f * cv::Point3f(unit(random), unit(random), unit(random));
  for (float& score : face.blendshapes) score = std::clamp(score + 0.02f * unit(random), 0.0f, 1.0f);
  const Eigen::Vector3f axis = Eigen::Vector3f(unit(random), unit(random), unit(random));
  const Eigen::Matrix3f wobble = Eigen::AngleAxisf(0.5f * kDegree * axis.norm(), axis.normalized()).toRotationMatrix();
  face.pose.topLeftCorner<3, 3>() = wobble * face.pose.topLeftCorner<3, 3>();
  for (int i = 0; i < 3; ++i) face.pose(i, 3) += 0.2f * unit(random);
  return face;
}

float deviation(const std::vector<float>& values) {
  double mean = 0, sum = 0;
  for (const float v : values) mean += v / static_cast<double>(values.size());
  for (const float v : values) sum += (v - mean) * (v - mean);
  return static_cast<float>(std::sqrt(sum / static_cast<double>(values.size())));
}

void test_noise(const FaceObservation& base) {
  std::mt19937 random(5);
  Rig rig;
  for (int i = 0; i < 60; ++i) rig.step(noisy(base, random));
  std::vector<std::vector<float>> series(names.size() + 4);
  float closed = 0;
  for (int i = 0; i < 300; ++i) {
    const ActorPose pose = rig.step(noisy(base, random));
    for (std::size_t c = 0; c < names.size(); ++c) series[c].push_back(pose.expression[c]);
    series[names.size()].push_back(head_of(pose).y());
    series[names.size() + 1].push_back(eye_yaw(pose));
    series[names.size() + 2].push_back(eye_pitch(pose));
    series[names.size() + 3].push_back(pose.sway.x() * 1000);
    closed = std::max({closed, value(pose, "eyes_closed_l"), value(pose, "eyes_closed_r")});
  }
  float shape = 0;
  for (std::size_t c = 0; c < names.size(); ++c) shape = std::max(shape, deviation(series[c]));
  at_most("สั่น: ช่องสีหน้าแย่สุด (ส่วนเบี่ยงเบน)", shape, 0.05);
  at_most("สั่น: หัว yaw (องศา, อินพุต 0.5)", deviation(series[names.size()]), 0.3);
  at_most("สั่น: ตา yaw (องศา)", deviation(series[names.size() + 1]), 1.5);
  at_most("สั่น: ตา pitch (องศา)", deviation(series[names.size() + 2]), 1.5);
  at_most("สั่น: ไหล่ x (มม., อินพุต 2)", deviation(series[names.size() + 3]), 1);
  at_most("สั่น: ไม่กระพริบเอง", closed, 0.2);
}

void test_mouth_speed(const FaceObservation& base) {
  auto rig = settled(base);
  FaceObservation open = with(base, {{"jawOpen", 0.6f}});
  open.points[14].y += 25;
  const float first = value(rig->step(open), "jaw_drop");
  const float second = value(rig->step(open), "jaw_drop");
  const float final = value(rig->run(open, 1.0), "jaw_drop");
  at_least("อ้าปาก: ภาพแรกถึงสัดส่วน", first / final, 0.6);
  at_least("อ้าปาก: ภาพที่สองถึงสัดส่วน", second / final, 0.9);
}

// ช่องว่างริมฝีปากกลางปากของหัว GNM (มม.) ค่าติดลบคือแตะกัน
float model_lip_gap(const cloneface::GnmModel& model, const std::vector<float>& expression) {
  cloneface::GnmParameters head = model.neutral();
  head.expression = Eigen::Map<const Eigen::VectorXf>(expression.data(), static_cast<Eigen::Index>(expression.size()));
  const cloneface::Points rest = model.vertices(model.neutral()), moved = model.vertices(head);
  float upper = 1e9f, lower = -1e9f;
  for (const int v : model.group("upper_lip")) {
    if (std::abs(rest(v, 0)) < 0.004f) upper = std::min(upper, moved(v, 1));
  }
  for (const int v : model.group("lower_lip")) {
    if (std::abs(rest(v, 0)) < 0.004f) lower = std::max(lower, moved(v, 1));
  }
  return (upper - lower) * 1000;
}

void test_lips(const FaceObservation& base, const cloneface::GnmModel& model) {
  auto rig = settled(base);
  const FaceObservation closed = with(base, {{"jawOpen", 0.3f}, {"mouthLowerDownLeft", 0.5f}});
  const ActorPose shut = rig->run(closed, 1.0);
  at_least("ปากในกล้องปิด ขากรรไกรยังอ้าตามจริง", value(shut, "jaw_drop"), 0.2);
  at_most("lips_toward เท่ากับ jaw_drop", std::abs(value(shut, "lips_toward") - value(shut, "jaw_drop")), 0.001);
  at_most("ช่องแยกปากถูกปิด", value(shut, "lower_lip_depressor_l"), 0.001);
  FaceObservation licked = closed;
  licked.tongue_out = 0.9f;
  at_most("ปากปิดสนิท ลิ้นไม่ทะลุออกมา", value(rig->run(licked, 0.5), "tongue_out"), 0.001);
  at_most("หัว GNM: ริมฝีปากแตะกัน (มม.)", model_lip_gap(model, shut.expression), 0);
  const ActorPose over = rig->run(with(base, {{"mouthClose", 0.9f}}), 1.0);
  at_most("lips_toward ไม่เกิน jaw_drop แม้โมเดลบอกปิดมาก", value(over, "lips_toward") - value(over, "jaw_drop"), 0.001);
  FaceObservation open = closed;
  open.points[14].y += 25;
  const ActorPose parted = rig->run(open, 1.0);
  at_most("ปากในกล้องเปิด ไม่บังคับปิด", value(parted, "lips_toward"), 0.05);
  at_least("หัว GNM: ปากเปิดจริง (มม.)", model_lip_gap(model, parted.expression), 3);
}

// ---------- ตัวจับหน้าจริง ----------

FaceObservation track(cloneface::FaceTracker& tracker, const cv::Mat& image, const std::string& name) {
  tracker.reset();
  std::optional<FaceObservation> face;
  for (int i = 0; i < 3; ++i) face = tracker.track(image);
  if (!face) throw std::runtime_error("ไม่เห็นหน้าใน " + name);
  return *face;
}
float shape(const FaceObservation& face, std::string_view name) {
  const auto found = std::find(cloneface::kBlendshapeNames.begin(), cloneface::kBlendshapeNames.end(), name);
  return face.blendshapes.at(static_cast<std::size_t>(found - cloneface::kBlendshapeNames.begin()));
}
// ท่าดิบ (ยังไม่จำหน้านิ่ง) จากภาพนิ่ง
ActorPose raw_pose(const FaceObservation& face) {
  Rig rig;
  const ActorPose pose = rig.run(face, 0.5);
  const Eigen::Vector3f head = head_of(pose);
  std::cout << std::format(
      "        หลับ L/R {:.2f}/{:.2f} ยิ้ม L/R {:.2f}/{:.2f} jaw {:.2f} ลิ้น {:.2f} (ตัวจับ {:.2f}) ตา yaw/pitch {:.1f}/{:.1f} หัว {:.1f}/{:.1f}/{:.1f}\n",
      value(pose, "eyes_closed_l"), value(pose, "eyes_closed_r"), value(pose, "lip_corner_puller_l"),
      value(pose, "lip_corner_puller_r"), value(pose, "jaw_drop"), value(pose, "tongue_out"), face.tongue_out,
      eye_yaw(pose), eye_pitch(pose), head.x(), head.y(), head.z());
  return pose;
}
// ค่าดิบที่ส่งตรงจาก blendshape ต้องออกข้างเดียวกับที่ตัวจับรายงาน
float side_error(const FaceObservation& face, const ActorPose& pose) {
  const std::pair<const char*, const char*> pairs[] = {
      {"mouthSmile", "lip_corner_puller"}, {"browOuterUp", "outer_brow_raiser"}, {"eyeSquint", "lid_tightener"}};
  float worst = 0;
  for (const auto& [from, to] : pairs) {
    worst = std::max(worst, std::abs(value(pose, std::string(to) + "_l") - shape(face, std::string(from) + "Left")));
    worst = std::max(worst, std::abs(value(pose, std::string(to) + "_r") - shape(face, std::string(from) + "Right")));
  }
  return worst;
}

// กลับภาพ: ของที่คิดจากจุดบนหน้าต้องกลับด้าน ส่วนค่าจากโมเดลสีหน้าเองไม่สมมาตรเป๊ะ จึงตรวจข้างเทียบตัวจับ
void test_mirror(cloneface::FaceTracker& tracker, const cv::Mat& image, const std::string& name) {
  cv::Mat flipped;
  cv::flip(image, flipped, 1);
  std::cout << "    " << name << " และภาพกลับซ้ายขวา\n";
  const FaceObservation seen = track(tracker, image, name), mirror = track(tracker, flipped, name);
  const ActorPose a = raw_pose(seen), b = raw_pose(mirror);
  at_most(name + ": ซ้ายขวาตรงกับตัวจับ", std::max(side_error(seen, a), side_error(mirror, b)), 0.02);
  const Eigen::Vector3f expected = head_of(a).cwiseProduct(Eigen::Vector3f(1, -1, -1));
  at_most(name + " กลับภาพ: มุมหัวกลับด้าน (องศา)", (expected - head_of(b)).norm(), 3);
  at_most(name + " กลับภาพ: สายตากลับด้าน (องศา)", std::abs(eye_yaw(a) + eye_yaw(b)), 6);
  const float skew = value(a, "lip_corner_puller_l") - value(a, "lip_corner_puller_r");
  if (std::abs(skew) > 0.1f) {  // ยิ้มเบี้ยวชัด ด้านที่ยิ้มมากต้องย้ายข้าง
    at_most(name + " กลับภาพ: มุมปากข้างที่ยิ้มมากสลับข้าง",
            skew * (value(b, "lip_corner_puller_l") - value(b, "lip_corner_puller_r")), 0);
  }
}

// ทำภาพขยิบตาจากภาพจริง: ยืดเปลือกตาบนลงมาปิดถึงขอบล่าง
cv::Mat winked(const cv::Mat& image, const FaceObservation& face, bool left) {
  const std::size_t outer = left ? 263 : 33, inner = left ? 362 : 133;
  const std::size_t upper = left ? 386 : 159, lower = left ? 374 : 145;
  const cv::Point2f a(face.points[outer].x, face.points[outer].y), b(face.points[inner].x, face.points[inner].y);
  const float middle = (a.x + b.x) / 2, half = std::abs(a.x - b.x) * 0.65f;
  const float open = face.points[lower].y - face.points[upper].y;
  cv::Mat map_x(image.size(), CV_32F), map_y(image.size(), CV_32F);
  for (int y = 0; y < image.rows; ++y) {
    for (int x = 0; x < image.cols; ++x) {
      float source = static_cast<float>(y);
      const float across = (static_cast<float>(x) - middle) / half;
      if (std::abs(across) < 1) {
        const float bulge = 1 - across * across;  // ช่องตาเป็นรูปโค้ง แคบลงที่หัวตาหางตา
        const float line = a.y + (b.y - a.y) * (static_cast<float>(x) - a.x) / (b.x - a.x);
        const float top = line - 0.75f * open * bulge, bottom = line + 0.55f * open * bulge;
        const float start = top - 1.2f * open;
        if (source > start && source < bottom) source = start + (source - start) * (top - start) / (bottom - start);
      }
      map_x.at<float>(y, x) = static_cast<float>(x);
      map_y.at<float>(y, x) = source;
    }
  }
  cv::Mat result;
  cv::remap(image, result, map_x, map_y, cv::INTER_LINEAR);
  return result;
}

// จำหน้านิ่งจากภาพจริง แล้วให้ตัวจับดูภาพขยิบตาต่อเนื่องแบบวิดีโอ
void test_real_wink(cloneface::FaceTracker& tracker, const cv::Mat& image) {
  const FaceObservation open = track(tracker, image, "face_01.jpg");
  for (const bool left : {true, false}) {
    auto rig = settled(open);
    const cv::Mat shut = winked(image, open, left);
    ActorPose pose;
    for (int i = 0; i < 6; ++i) pose = rig->step(tracker.track(shut));
    const std::string side = left ? "ซ้าย" : "ขวา";
    at_least("ภาพจริงขยิบ" + side + ": ข้างที่ขยิบ", value(pose, left ? "eyes_closed_l" : "eyes_closed_r"), 0.9);
    at_most("ภาพจริงขยิบ" + side + ": อีกข้าง", value(pose, left ? "eyes_closed_r" : "eyes_closed_l"), 0.15);
    for (int i = 0; i < 6; ++i) pose = rig->step(tracker.track(image));
    at_most("ภาพจริงลืมตา" + side + "กลับ", value(pose, left ? "eyes_closed_l" : "eyes_closed_r"), 0.05);
  }
  auto rig = settled(open);
  const cv::Mat blink = winked(winked(image, open, true), open, false);
  ActorPose pose;
  for (int i = 0; i < 6; ++i) pose = rig->step(tracker.track(blink));
  at_least("ภาพจริงหลับสองตา: ปิดสนิททั้งคู่", std::min(value(pose, "eyes_closed_l"), value(pose, "eyes_closed_r")), 0.9);
}

// กล้องจริงมีเม็ดรบกวน: ป้อนภาพเดิมที่เติม noise ทุกเฟรมผ่านตัวจับจริง
void test_real_noise(cloneface::FaceTracker& tracker, const cv::Mat& image) {
  cv::RNG random(7);
  Rig rig;
  tracker.reset();
  std::vector<std::vector<float>> series(names.size() + 3);
  float closed = 0;
  for (int i = 0; i < 180; ++i) {
    cv::Mat grain(image.size(), CV_16SC3), dirty;
    random.fill(grain, cv::RNG::NORMAL, 0, 4);  // ส่วนเบี่ยงเบน 4 ระดับสี
    cv::add(image, grain, dirty, cv::noArray(), CV_8U);
    const ActorPose pose = rig.step(tracker.track(dirty));
    if (i < 60) continue;  // ช่วงจำหน้านิ่ง
    for (std::size_t c = 0; c < names.size(); ++c) series[c].push_back(pose.expression[c]);
    series[names.size()].push_back(head_of(pose).norm());
    series[names.size() + 1].push_back(eye_yaw(pose));
    series[names.size() + 2].push_back(eye_pitch(pose));
    closed = std::max({closed, value(pose, "eyes_closed_l"), value(pose, "eyes_closed_r")});
  }
  std::size_t worst = 0;
  for (std::size_t c = 1; c < names.size(); ++c) {
    if (deviation(series[c]) > deviation(series[worst])) worst = c;
  }
  at_most("ภาพจริง+noise: ช่องสีหน้าแย่สุด " + names[worst], deviation(series[worst]), 0.05);
  at_most("ภาพจริง+noise: หัว (องศา)", deviation(series[names.size()]), 0.5);
  at_most("ภาพจริง+noise: ตา yaw (องศา)", deviation(series[names.size() + 1]), 1.5);
  at_most("ภาพจริง+noise: ตา pitch (องศา)", deviation(series[names.size() + 2]), 1.5);
  at_most("ภาพจริง+noise: ไม่กระพริบเอง", closed, 0.2);
}

void test_real(cloneface::FaceTracker& tracker, const fs::path& data) {
  const auto load = [&](const char* name) { return cv::imread((data / name).string()); };
  for (const char* name : {"face_01.jpg", "face_02.jpg", "face_03.jpg"}) test_mirror(tracker, load(name), name);
  const ActorPose smile = raw_pose(track(tracker, load("face_01.jpg"), "face_01.jpg"));
  at_most("face_01 (ยิ้มปิดปาก) ไม่แลบลิ้น", value(smile, "tongue_out"), 0.05);
  at_least("face_01 ยิ้ม", value(smile, "lip_corner_puller_l"), 0.5);
  at_most("face_01 ตาลืม", value(smile, "eyes_closed_l"), 0.15);
  // ภาพต้นฉบับของ face_02 ตัวจับให้คะแนนลิ้นแค่ราว 0.1 ภาพกลับด้านให้ 0.9 จึงตรวจลิ้นจากภาพกลับด้าน
  cv::Mat flipped;
  cv::flip(load("face_02.jpg"), flipped, 1);
  at_least("face_02 (กลับภาพ) แลบลิ้น", value(raw_pose(track(tracker, flipped, "face_02")), "tongue_out"), 0.9);
  const ActorPose turned_away = raw_pose(track(tracker, load("face_02.jpg"), "face_02.jpg"));
  at_least("face_02 หัวหันขวาแต่ตามองกล้อง: ตา yaw ไปซ้าย", eye_yaw(turned_away), 5);
  at_most("face_02 หัวหันขวาของตัวเอง", head_of(turned_away).y(), -5);
  const ActorPose yawn = raw_pose(track(tracker, load("face_03.jpg"), "face_03.jpg"));
  at_least("face_03 หลับตา", std::min(value(yawn, "eyes_closed_l"), value(yawn, "eyes_closed_r")), 0.9);
  at_least("face_03 หาว อ้าปาก", value(yawn, "jaw_drop"), 0.5);
  test_real_wink(tracker, load("face_01.jpg"));
  test_real_noise(tracker, load("face_01.jpg"));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const fs::path root = argv[1];
  try {
    const cloneface::GnmModel model((root / "models/gnm/gnm_openxr_head.npz").string());
    names = model.expression_names();
    cloneface::FaceTracker tracker((root / "models/mediapipe/face_landmarker.task").string());
    const FaceObservation base = track(tracker, cv::imread((root / "tests/data/face_01.jpg").string()), "face_01.jpg");
    test_names();
    test_calibration(base);
    test_gain(base);
    test_wink(base);
    test_blink_latency(base);
    test_look_down(base);
    test_gaze(base);
    test_eye_contact(base);
    test_head(base);
    test_sway(base);
    test_lost(base);
    test_noise(base);
    test_mouth_speed(base);
    test_lips(base, model);
    test_real(tracker, root / "tests/data");
  } catch (const std::exception& error) {
    std::cerr << "ผิดพลาด: " << error.what() << '\n';
    return 1;
  }
  std::cout << "ไม่ผ่านรวม " << failures << " ข้อ\n";
  return failures == 0 ? 0 : 1;
}
