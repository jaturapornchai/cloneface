// ตรวจแขน มือ และนิ้ว: ท่าที่วัดได้ต้องกลับมาเป็นท่าเดิม และตัวจับมือต้องอ่านมือที่วาดออกมาได้ถูกข้างถูกนิ้ว
// ใช้: test_phase6 <โฟลเดอร์โปรเจกต์> [โฟลเดอร์เก็บภาพ]

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "build_head/gpu.h"
#include "live_face/arms.h"
#include "live_face/hand_tracker.h"
#include "live_face/outfit.h"
#include "live_face/stage.h"

namespace fs = std::filesystem;
using namespace cloneface;
using Eigen::Vector3f;

namespace {

int failures = 0;

void at_most(const std::string& name, double value, double limit) {
  const bool passed = value <= limit;
  failures += !passed;
  std::printf("%s %s: %.4f (เกณฑ์ <= %.4g)\n", passed ? "ผ่าน" : "ไม่ผ่าน", name.c_str(), value, limit);
}
void at_least(const std::string& name, double value, double limit) {
  const bool passed = value >= limit;
  failures += !passed;
  std::printf("%s %s: %.4f (เกณฑ์ >= %.4g)\n", passed ? "ผ่าน" : "ไม่ผ่าน", name.c_str(), value, limit);
}

constexpr float kOpen = 0.0f, kClosed = 1.3f;
struct Gesture {
  const char* name;
  Vector3f wrist, up, across;             // across ของมือซ้าย มือขวาได้จากการกลับ x
  std::array<float, kFingers> curl;       // มุมงอต่อข้อ
};

// เรียงแบบเดียวกับ measure_hand()
Eigen::ArrayXf measured(const Gesture& gesture, Side side) {
  const float mirror = side == kLeftSide ? 1.0f : -1.0f;
  const auto flip = [&](const Vector3f& p) { return Vector3f(mirror * p.x(), p.y(), p.z()); };
  const ArmSkeleton& rest = arm_skeleton(side);
  Eigen::ArrayXf result(3 + 6 + 3 * kFingers * kFingerBones);
  result.head<3>() = flip(gesture.wrist);
  result.segment<3>(3) = flip(gesture.up);
  result.segment<3>(6) = flip(gesture.across);
  for (std::size_t f = 0; f < kFingers; ++f) {
    for (std::size_t b = 0; b < kFingerBones; ++b) {
      Vector3f bone = rest.hand_axes.transpose() * (rest.fingers[f][b + 1] - rest.fingers[f][b]).normalized();
      if (f > 0) bone.y() *= std::max(0.0f, 1 - gesture.curl[f]);  // นิ้วที่งอเรียงชิดกัน กางออกไม่ได้
      // งอจากแกน 0 (ปลายนิ้ว) ไปแกน 2 (ฝ่ามือ)
      const float share = f == 0 ? 0.45f * static_cast<float>(b) : static_cast<float>(b + 1);
      bone = Eigen::AngleAxisf(-gesture.curl[f] * share, Vector3f::UnitY()) * bone;
      result.segment<3>(9 + 3 * static_cast<Eigen::Index>(f * kFingerBones + b)) = bone;
    }
  }
  return result;
}

// ข้อต่อเรียงแบบ MediaPipe
std::array<Vector3f, kHandPoints> joints_of(const ArmSkeleton& arm) {
  std::array<Vector3f, kHandPoints> result;
  result[0] = arm.wrist;
  for (std::size_t f = 0; f < kFingers; ++f) {
    for (std::size_t j = 0; j <= kFingerBones; ++j) result[1 + 4 * f + j] = arm.fingers[f][j];
  }
  return result;
}

const std::vector<Gesture> kGestures = {
    {"แบมือโบก", {0.33f, 0.18f, 0.24f}, {0.10f, 1, 0.05f}, {-1, 0.1f, 0}, {kOpen, kOpen, kOpen, kOpen, kOpen}},
    {"ชูสองนิ้ว", {0.24f, 0.14f, 0.30f}, {0, 1, 0.1f}, {-1, 0, 0}, {0.9f, kOpen, kOpen, kClosed, kClosed}},
    {"กำมือ", {0.28f, 0.05f, 0.30f}, {0, 1, 0.15f}, {-1, 0, 0}, {0.7f, kClosed, kClosed, kClosed, kClosed}},
    {"ชี้นิ้ว", {0.26f, 0.12f, 0.28f}, {-0.1f, 1, 0.1f}, {-1, 0, 0}, {0.8f, kOpen, kClosed, kClosed, kClosed}},
};

// กล้องของผู้ใช้เห็นมือท่านี้ แล้วแปลงกลับเป็นท่าแขน
void test_round_trip() {
  const cv::Size image(1280, 720);
  const float focal = 360 / std::tan(kVerticalFov / 2);
  const Vector3f neck(0.03f, -0.05f, -0.62f);  // ในแกนกล้อง
  for (const Side side : {kLeftSide, kRightSide}) {
    for (const Gesture& gesture : kGestures) {
      const ArmSkeleton arm = posed(side, reach(side, measured(gesture, side)));
      const auto joints = joints_of(arm);
      Vector3f center = Vector3f::Zero();
      for (const Vector3f& joint : joints) center += joint / static_cast<float>(joints.size());
      HandObservation seen;
      for (std::size_t i = 0; i < kHandPoints; ++i) {
        const Vector3f offset = joints[i] - center;
        seen.world[i] = {offset.x(), -offset.y(), -offset.z()};
        const Vector3f at = joints[i] - Vector3f(0, 0.233f, 0.009f) + neck;
        seen.points[i] = {640 + focal * at.x() / -at.z(), 360 + focal * at.y() / at.z()};
      }
      const auto back = joints_of(posed(side, reach(side, measure_hand(seen, side, neck, image))));
      double worst = 0;
      for (std::size_t i = 0; i < kHandPoints; ++i) worst = std::max(worst, static_cast<double>((back[i] - joints[i]).norm()));
      at_most(std::string("ไปกลับ ") + gesture.name + (side == kLeftSide ? " ซ้าย" : " ขวา") + " (เมตร)", worst, 0.004);
    }
  }
}

void test_limits() {
  for (const Side side : {kLeftSide, kRightSide}) {
    const float mirror = side == kLeftSide ? 1.0f : -1.0f;
    Gesture inside = kGestures[0];
    inside.wrist = {0.0f, 0.12f, 0.0f};  // มือที่วัดได้อยู่ในหัว
    const ArmSkeleton arm = posed(side, reach(side, measured(inside, side)));
    double deepest = 1e9;
    for (const Vector3f& p : joints_of(arm)) {
      const Vector3f q = p - Vector3f(0, 0.300f, 0.005f);
      deepest = std::min(deepest, static_cast<double>((q.array() / Eigen::Array3f(0.092f, 0.135f, 0.128f)).matrix().norm()));
    }
    at_least("มือไม่ทะลุหัว", deepest, 0.93);
    Gesture far = kGestures[0];
    far.wrist = {1.5f, 1.0f, 0.5f};
    const ArmSkeleton stretched = posed(side, reach(side, measured(far, side)));
    const ArmSkeleton& rest = arm_skeleton(side);
    at_most("มือไกลเกินเอื้อม แขนยาวเท่าเดิม (เมตร)",
            std::abs((stretched.wrist - stretched.elbow).norm() - (rest.wrist - rest.elbow).norm()), 1e-4);
    at_least("มือไกลเกินเอื้อม แขนเหยียดไปทางนั้น", (stretched.wrist - stretched.shoulder).normalized().dot(Vector3f(mirror * 1.34f, 0.918f, 0.514f).normalized()), 0.98);
  }
}

void test_following() {
  const cv::Size image(1280, 720);
  FaceObservation face;
  face.pose = Eigen::Matrix4f::Identity();
  face.pose(2, 3) = -60;
  HandObservation hand;
  hand.left = true;
  hand.confidence = 1;
  const auto joints = joints_of(posed(kLeftSide, reach(kLeftSide, measured(kGestures[0], kLeftSide))));
  const float focal = 360 / std::tan(kVerticalFov / 2);
  const Vector3f neck(0, -0.044f, -0.655f);
  for (std::size_t i = 0; i < kHandPoints; ++i) {
    const Vector3f at = joints[i] - Vector3f(0, 0.233f, 0.009f) + neck;
    hand.world[i] = {at.x(), -at.y(), -at.z()};
    hand.points[i] = {640 + focal * at.x() / -at.z(), 360 + focal * at.y() / at.z()};
  }
  ArmPerformer performer;
  const ArmSkeleton rest = posed(kLeftSide, resting_arm(kLeftSide));
  const auto run = [&](double from, double to, bool visible) {
    ArmSkeleton arm = rest;
    for (double t = from; t < to; t += 1.0 / 60) {
      if (static_cast<int>(std::lround(t * 60)) % 2 == 0) {
        performer.observe(visible ? std::vector{hand} : std::vector<HandObservation>{}, face, image, t);
      }
      arm = posed(kLeftSide, performer.pose(t)[kLeftSide]);
    }
    return arm;
  };
  at_most("เห็นมือ 0.6 วินาที แขนยกถึงที่ (เมตร)", (run(0, 0.6, true).wrist - joints[0]).norm(), 0.01);
  at_most("มือหาย 0.2 วินาที ค้างท่าเดิม (เมตร)", (run(0.6, 0.8, false).wrist - joints[0]).norm(), 0.01);
  at_most("มือหาย 2.5 วินาที แขนห้อยลง (เมตร)", (run(0.8, 3.1, false).wrist - rest.wrist).norm(), 0.01);
}

// วาดตัวละครยกมือ แล้วให้ตัวจับมืออ่านจากภาพ
void test_seen(const fs::path& root, const std::string& output) {
  Gpu gpu;
  Stage stage;
  const GnmModel model((root / "models/gnm/gnm_head.npz").string());
  const GnmModel expressions((root / "models/gnm/gnm_openxr_head.npz").string());
  const Face face = FaceBuilder(model, expressions).build(0);
  stage.set_face(face, std::make_shared<GpuModel>(face.parts));
  const auto wear = [&stage](std::size_t outfit) { stage.set_outfit(std::make_shared<GpuModel>(build_outfit(outfit).parts)); };
  wear(0);
  stage.set_scene(0, 0);
  const cv::Size size(1280, 960);
  const GpuTexture color(GL_RGBA8, size, 1);
  const GpuTarget target({&color});
  HandTracker tracker((root / "models/mediapipe/hand_landmarker.task").string());
  const auto draw = [&](const ActorPose& pose, const StageView& view, const std::string& name) {
    for (int i = 0; i < 40; ++i) stage.draw(pose, view, target.id(), size);
    cv::Mat image = color.read(CV_8UC3);
    cv::flip(image, image, 0);  // OpenGL เรียงแถวจากล่างขึ้นบน
    if (!output.empty()) cv::imwrite(output + "/" + name + ".png", image);
    cv::flip(image, image, 1);  // ฉากวาดแบบกระจก กล้องจริงไม่กลับ
    return image;
  };
  draw({}, {1.0f, 0, 0, 0}, "rest");
  draw({}, {0.5f, 0.6f, 0, 0}, "rest_side");
  for (std::size_t outfit = 1; outfit < outfit_count() && !output.empty(); ++outfit) {
    wear(outfit);
    ActorPose pose;
    pose.limbs[kLeftSide] = reach(kLeftSide, measured(kGestures[0], kLeftSide));
    draw({}, {1.0f, 0, 0, 0}, "outfit_rest" + std::to_string(outfit));
    draw(pose, {0.5f, 0, 0, 0}, "outfit" + std::to_string(outfit));
  }
  wear(0);
  for (std::size_t g = 0; g < kGestures.size(); ++g) {
    ActorPose pose;
    for (const Side side : {kLeftSide, kRightSide}) pose.limbs[side] = reach(side, measured(kGestures[g], side));
    const cv::Mat image = draw(pose, {0.42f, 0, 0, 0}, "gesture" + std::to_string(g));
    tracker.reset();
    tracker.track(image);
    const std::vector<HandObservation> hands = tracker.track(image);
    const std::string name = kGestures[g].name;
    at_least(name + ": เห็นสองมือ", static_cast<double>(hands.size()), 2);
    for (const HandObservation& hand : hands) {
      const bool is_left = hand.points[0].x > static_cast<float>(size.width) / 2;
      at_most(name + ": ซ้ายขวาถูก", hand.left != is_left, 0);
      const Side side = is_left ? kLeftSide : kRightSide;
      const Eigen::ArrayXf seen = measure_hand(hand, side, Vector3f::Zero(), size);
      const Eigen::ArrayXf wanted = measured(kGestures[g], side);
      const auto agree = [&](Eigen::Index at) { return seen.segment<3>(at).matrix().normalized().dot(wanted.segment<3>(at).matrix().normalized()); };
      at_least(name + ": ทิศปลายนิ้ว", agree(3), 0.85);
      at_least(name + ": ฝ่ามือหันถูกด้าน", agree(6), 0.85);
      for (std::size_t f = 1; f < kFingers; ++f) {
        const auto tip = [&](const Eigen::ArrayXf& m) { return m[9 + 3 * static_cast<Eigen::Index>(f * kFingerBones + 1)]; };
        // เหยียดกับงอห่างกันราว 1.8 ครึ่งหนึ่งจึงยังแยกออก นิ้วก้อยที่พับอยู่ตัวจับมืออ่านว่างอน้อยกว่าจริงเสมอ
        at_most(name + ": นิ้ว " + std::to_string(f) + " เหยียด/งอ", std::abs(tip(seen) - std::clamp(tip(wanted), -1.0f, 1.0f)), 0.9);
      }
    }
    if (!output.empty()) {
      cv::Mat marked = image.clone();
      for (const HandObservation& hand : hands) {
        for (const cv::Point2f& p : hand.points) cv::circle(marked, p, 4, hand.left ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 128, 255), -1, cv::LINE_AA);
      }
      cv::imwrite(output + "/marked" + std::to_string(g) + ".png", marked);
    }
  }
}

}  // namespace

int main(int argc, char** argv) try {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 2) throw std::invalid_argument("ใช้: test_phase6 <โฟลเดอร์โปรเจกต์> [โฟลเดอร์เก็บภาพ]");
  test_round_trip();
  test_limits();
  test_following();
  test_seen(argv[1], argc > 2 ? argv[2] : "");
  std::printf("ไม่ผ่านรวม %d ข้อ\n", failures);
  return failures == 0 ? 0 : 1;
} catch (const std::exception& error) {
  std::fprintf(stderr, "ผิดพลาด: %s\n", error.what());
  return 2;
}
