#include "live_face/face_tracker.h"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "core/zip.h"

namespace cloneface {

const std::array<std::string_view, kBlendshapeCount> kBlendshapeNames = {
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft",
    "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthFrownLeft", "mouthFrownRight", "mouthFunnel", "mouthLeft", "mouthLowerDownLeft",
    "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft",
    "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight"};

namespace {

constexpr int kThreads = 4;
constexpr int kDetectorSize = 128;
constexpr int kLandmarkerSize = 256;
constexpr std::size_t kPoints = 478;
constexpr float kMinConfidence = 0.5f;
constexpr float kMinOverlap = 0.3f;    // กรอบที่ซ้อนกันเกินนี้คือหน้าเดียวกัน
constexpr float kRegionScale = 1.5f;   // เผื่อขอบรอบหน้า
constexpr std::size_t kBoxValues = 16;  // กรอบ 4 ค่า ตามด้วยจุด 6 จุด (จุดแรกคือตาทั้งสอง)
constexpr std::size_t kRightEyeCorner = 33;
constexpr std::size_t kLeftEyeCorner = 263;

// จุดที่โมเดลสีหน้าใช้ (kLandmarksSubsetIdxs ใน face_blendshapes_graph.cc)
constexpr std::array<std::size_t, 146> kBlendshapePoints = {
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61, 63, 65, 66, 67, 70,
    78, 80, 81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133, 136, 144, 145, 146, 148, 149,
    150, 152, 153, 154, 155, 157, 158, 159, 160, 161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195,
    197, 234, 246, 249, 251, 263, 267, 269, 270, 276, 282, 283, 284, 285, 288, 291, 293, 295, 296, 297, 300,
    308, 310, 311, 312, 314, 317, 318, 321, 323, 324, 332, 334, 336, 338, 356, 361, 362, 365, 373, 374, 375,
    377, 378, 379, 380, 381, 382, 384, 385, 386, 387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454,
    466, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477};

float sigmoid(float value) { return 1 / (1 + std::exp(-value)); }

std::vector<char> take(std::map<std::string, std::vector<char>>& files, const std::string& name) {
  const auto file = files.find(name);
  if (file == files.end()) throw std::runtime_error("ไฟล์โมเดล MediaPipe ไม่มี " + name);
  return std::move(file->second);
}

// ตัดภาพตามกรอบเอียงแล้วย่อขยายให้เต็มสี่เหลี่ยมจัตุรัส
cv::Mat crop(const cv::Mat& rgb, const cv::RotatedRect& region, int size, int border) {
  cv::Point2f corners[4];  // ล่างซ้าย, บนซ้าย, บนขวา, ล่างขวา
  region.points(corners);
  const auto side = static_cast<float>(size);
  const cv::Point2f target[3] = {{0, side}, {0, 0}, {side, 0}};
  cv::Mat result;
  cv::warpAffine(rgb, result, cv::getAffineTransform(corners, target), {size, size}, cv::INTER_LINEAR, border);
  return result;
}

void set_image(TfliteModel& model, const cv::Mat& rgb, double scale, double offset) {
  cv::Mat values;
  rgb.convertTo(values, CV_32F, scale, offset);
  model.set_input(values.ptr<float>(), values.total() * 3);
}

float tilt_degrees(cv::Point2f right_eye, cv::Point2f left_eye) {
  return cv::fastAtan2(left_eye.y - right_eye.y, left_eye.x - right_eye.x);
}

// จุดกลางช่องของตาราง 16x16 ช่องละ 2 กรอบ แล้วตาราง 8x8 ช่องละ 6 กรอบ
std::vector<cv::Point2f> make_anchors() {
  std::vector<cv::Point2f> anchors;
  for (const auto& [cells, repeat] : {std::pair{16, 2}, std::pair{8, 6}}) {
    for (int y = 0; y < cells; ++y) {
      for (int x = 0; x < cells; ++x) {
        const cv::Point2f center((static_cast<float>(x) + 0.5f) / static_cast<float>(cells),
                                 (static_cast<float>(y) + 0.5f) / static_cast<float>(cells));
        anchors.insert(anchors.end(), static_cast<std::size_t>(repeat), center);
      }
    }
  }
  return anchors;
}

struct Candidate {
  float score;
  cv::Rect2f box;  // สัดส่วน 0-1 ของภาพที่ส่งเข้าโมเดล
  cv::Point2f eyes[2];
};

float overlap(const cv::Rect2f& a, const cv::Rect2f& b) {
  const float shared = (a & b).area();
  return shared / (a.area() + b.area() - shared);
}

// เฉลี่ยกรอบที่ทับกับกรอบที่มั่นใจที่สุด ถ่วงด้วยความมั่นใจ
Candidate merge_best(const std::vector<Candidate>& candidates) {
  const Candidate& best = *std::max_element(candidates.begin(), candidates.end(),
                                            [](const Candidate& a, const Candidate& b) { return a.score < b.score; });
  Candidate sum{0, {}, {}};
  cv::Point2f low, high;
  for (const Candidate& candidate : candidates) {
    if (overlap(candidate.box, best.box) <= kMinOverlap) continue;
    sum.score += candidate.score;
    low += candidate.score * candidate.box.tl();
    high += candidate.score * candidate.box.br();
    for (int i = 0; i < 2; ++i) sum.eyes[i] += candidate.score * candidate.eyes[i];
  }
  return {best.score, cv::Rect2f(low / sum.score, high / sum.score), {sum.eyes[0] / sum.score, sum.eyes[1] / sum.score}};
}

}  // namespace

FaceTracker::FaceTracker(const std::string& task_path) : FaceTracker(read_zip(task_path)) {}

FaceTracker::FaceTracker(std::map<std::string, std::vector<char>> files)
    : detector_(take(files, "face_detector.tflite"), kThreads),
      landmarker_(take(files, "face_landmarks_detector.tflite"), kThreads),
      blendshapes_(take(files, "face_blendshapes.tflite"), kThreads),
      geometry_(take(files, "geometry_pipeline_metadata_landmarks.binarypb")) {}

std::optional<FaceObservation> FaceTracker::track(const cv::Mat& bgr) {
  cv::Mat rgb;
  cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
  std::optional<FaceObservation> face;
  if (region_) face = landmarks(rgb, *region_);
  if (!face) {
    const std::optional<cv::RotatedRect> found = detect(rgb);
    if (found) face = landmarks(rgb, *found);
  }
  region_.reset();
  if (!face) return {};

  cv::Point2f low(face->points[0].x, face->points[0].y);
  cv::Point2f high = low;
  for (const cv::Point3f& p : face->points) {
    low = {std::min(low.x, p.x), std::min(low.y, p.y)};
    high = {std::max(high.x, p.x), std::max(high.y, p.y)};
  }
  const float side = kRegionScale * std::max(high.x - low.x, high.y - low.y);
  const cv::Point3f& right = face->points[kRightEyeCorner];
  const cv::Point3f& left = face->points[kLeftEyeCorner];
  region_ = cv::RotatedRect((low + high) / 2, {side, side}, tilt_degrees({right.x, right.y}, {left.x, left.y}));
  return face;
}

std::optional<cv::RotatedRect> FaceTracker::detect(const cv::Mat& rgb) {
  // เติมขอบดำให้เป็นสี่เหลี่ยมจัตุรัส ภาพจึงไม่ยืด
  const auto side = static_cast<float>(std::max(rgb.cols, rgb.rows));
  const cv::Point2f center(static_cast<float>(rgb.cols) / 2, static_cast<float>(rgb.rows) / 2);
  set_image(detector_, crop(rgb, {center, {side, side}, 0}, kDetectorSize, cv::BORDER_CONSTANT), 1 / 127.5, -1);
  detector_.run();
  const std::vector<float> boxes = detector_.output("regressors");
  const std::vector<float> scores = detector_.output("classificators");

  static const std::vector<cv::Point2f> anchors = make_anchors();
  std::vector<Candidate> candidates;
  for (std::size_t i = 0; i < anchors.size(); ++i) {
    const float score = sigmoid(std::clamp(scores[i], -100.0f, 100.0f));
    if (score < kMinConfidence) continue;
    const float* raw = &boxes[i * kBoxValues];
    const auto point = [&](int at) { return cv::Point2f(raw[at], raw[at + 1]) / kDetectorSize + anchors[i]; };
    const cv::Point2f half = cv::Point2f(raw[2], raw[3]) / (2 * kDetectorSize);
    candidates.push_back({score, cv::Rect2f(point(0) - half, point(0) + half), {point(4), point(6)}});
  }
  if (candidates.empty()) return {};
  const Candidate face = merge_best(candidates);
  const cv::Point2f origin = center - cv::Point2f(side, side) / 2;
  const cv::Point2f middle = (face.box.tl() + face.box.br()) / 2;
  return cv::RotatedRect(origin + side * middle, face.box.size() * (side * kRegionScale),
                         tilt_degrees(face.eyes[0], face.eyes[1]));
}

std::optional<FaceObservation> FaceTracker::landmarks(const cv::Mat& rgb, const cv::RotatedRect& region) {
  set_image(landmarker_, crop(rgb, region, kLandmarkerSize, cv::BORDER_REPLICATE), 1 / 255.0, 0);
  landmarker_.run();
  if (sigmoid(landmarker_.output("Identity_1").at(0)) < kMinConfidence) return {};
  const std::vector<float> raw = landmarker_.output("Identity");

  FaceObservation face;
  face.tongue_out = landmarker_.output("Identity_2").at(0);
  const double angle = region.angle * CV_PI / 180;
  const auto cosine = static_cast<float>(std::cos(angle));
  const auto sine = static_cast<float>(std::sin(angle));
  face.points.reserve(kPoints);
  for (std::size_t i = 0; i < kPoints; ++i) {
    const float x = (raw[3 * i] / kLandmarkerSize - 0.5f) * region.size.width;
    const float y = (raw[3 * i + 1] / kLandmarkerSize - 0.5f) * region.size.height;
    face.points.emplace_back(region.center.x + cosine * x - sine * y, region.center.y + sine * x + cosine * y,
                             raw[3 * i + 2] / kLandmarkerSize * region.size.width);
  }

  std::vector<float> chosen;
  chosen.reserve(2 * kBlendshapePoints.size());
  for (const std::size_t i : kBlendshapePoints) chosen.insert(chosen.end(), {face.points[i].x, face.points[i].y});
  blendshapes_.set_input(chosen.data(), chosen.size());
  blendshapes_.run();
  const std::vector<float> weights = blendshapes_.output("tf.__operators__.getitem_3");
  std::copy_n(weights.begin(), kBlendshapeCount, face.blendshapes.begin());
  face.pose = geometry_.pose(face.points, rgb.size());
  return face;
}

}  // namespace cloneface
