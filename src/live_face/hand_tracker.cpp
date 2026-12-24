#include "live_face/hand_tracker.h"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

#include "core/zip.h"
#include "live_face/model_image.h"

namespace cloneface {
namespace {

constexpr int kThreads = 2;
constexpr std::size_t kMaxHands = 2;
constexpr int kDetectorSize = 192;
constexpr int kLandmarkerSize = 224;
constexpr float kMinConfidence = 0.5f;
constexpr float kMinOverlap = 0.3f;     // กรอบฝ่ามือที่ซ้อนกันเกินนี้คือมือเดียวกัน
constexpr std::size_t kBoxValues = 18;  // กรอบ 4 ค่า ตามด้วยจุด 7 จุด (0 ข้อมือ, 2 โคนนิ้วกลาง)
constexpr float kPalmScale = 2.6f;      // จากกรอบฝ่ามือเป็นกรอบทั้งมือ
constexpr float kPalmShift = 0.5f;
constexpr float kHandScale = 2.0f;      // จากกรอบของจุดในภาพก่อนเป็นกรอบภาพนี้
constexpr float kHandShift = 0.1f;
constexpr int kSearchEvery = 4;         // เห็นมือเดียวอยู่แล้ว ค้นหาอีกมือทุกกี่ภาพ
constexpr float kSameHand = 0.25f;      // กึ่งกลางมือห่างกันไม่ถึงสัดส่วนนี้ของกรอบคือมือเดียวกัน

// จุดที่ใช้ตีกรอบภาพถัดไป (ไม่รวมปลายนิ้ว กรอบจึงไม่แกว่งตามนิ้ว)
constexpr std::array<std::size_t, 12> kStablePoints = {0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18};

// จุดกลางช่องของตาราง 24x24 ช่องละ 2 กรอบ แล้วตาราง 12x12 ช่องละ 6 กรอบ
std::vector<cv::Point2f> make_anchors() {
  std::vector<cv::Point2f> anchors;
  for (const auto& [cells, repeat] : {std::pair{24, 2}, std::pair{12, 6}}) {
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

struct Palm {
  float score;
  cv::Rect2f box;  // สัดส่วน 0-1 ของภาพที่ส่งเข้าโมเดล
  cv::Point2f wrist, middle;
};

cv::Point2f turn(cv::Point2f p, float degrees) {
  const float angle = degrees * static_cast<float>(CV_PI) / 180;
  return {std::cos(angle) * p.x - std::sin(angle) * p.y, std::sin(angle) * p.x + std::cos(angle) * p.y};
}

// มุมที่หมุนกรอบแล้วนิ้วชี้ขึ้นด้านบนของภาพที่ตัด
float upright(cv::Point2f wrist, cv::Point2f fingers) {
  const cv::Point2f d = fingers - wrist;
  return std::atan2(d.x, -d.y) * 180 / static_cast<float>(CV_PI);
}

cv::RotatedRect expand(cv::Point2f center, cv::Size2f size, float degrees, float shift, float scale) {
  const float side = scale * std::max(size.width, size.height);
  return {center + turn({0, -shift * size.height}, degrees), {side, side}, degrees};
}

cv::RotatedRect follow(const HandObservation& hand) {
  const auto& p = hand.points;
  const float degrees = upright(p[0], ((p[5] + p[13]) / 2 + p[9]) / 2);
  cv::Point2f low = turn(p[0], -degrees);
  cv::Point2f high = low;
  for (const std::size_t i : kStablePoints) {
    const cv::Point2f q = turn(p[i], -degrees);
    low = {std::min(low.x, q.x), std::min(low.y, q.y)};
    high = {std::max(high.x, q.x), std::max(high.y, q.y)};
  }
  return expand(turn((low + high) / 2, degrees), cv::Size2f(high.x - low.x, high.y - low.y), degrees, kHandShift, kHandScale);
}

bool same_hand(const cv::RotatedRect& a, const cv::RotatedRect& b) {
  return cv::norm(a.center - b.center) < kSameHand * std::max(a.size.width, b.size.width);
}

}  // namespace

HandTracker::HandTracker(const std::string& task_path) : HandTracker(read_zip(task_path)) {}

HandTracker::HandTracker(std::map<std::string, std::vector<char>> files)
    : detector_(take(files, "hand_detector.tflite"), kThreads),
      landmarker_(take(files, "hand_landmarks_detector.tflite"), kThreads) {}

void HandTracker::reset() {
  regions_.clear();
  since_search_ = 0;
}

std::vector<HandObservation> HandTracker::track(const cv::Mat& bgr) {
  cv::Mat rgb;
  cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
  std::vector<HandObservation> hands;
  for (const cv::RotatedRect& region : regions_) read(rgb, region, hands);
  if (hands.empty() || (hands.size() < kMaxHands && ++since_search_ >= kSearchEvery)) {
    since_search_ = 0;
    for (const cv::RotatedRect& region : detect(rgb)) {
      if (hands.size() < kMaxHands) read(rgb, region, hands);
    }
  }
  regions_.clear();
  for (const HandObservation& hand : hands) regions_.push_back(follow(hand));
  return hands;
}

std::vector<cv::RotatedRect> HandTracker::detect(const cv::Mat& rgb) {
  const auto side = static_cast<float>(std::max(rgb.cols, rgb.rows));
  const cv::Point2f center(static_cast<float>(rgb.cols) / 2, static_cast<float>(rgb.rows) / 2);
  set_image(detector_, crop(rgb, {center, {side, side}, 0}, kDetectorSize, cv::BORDER_CONSTANT), 1 / 255.0, 0);
  detector_.run();
  const std::vector<float> boxes = detector_.output("Identity");
  const std::vector<float> scores = detector_.output("Identity_1");

  static const std::vector<cv::Point2f> anchors = make_anchors();
  std::vector<Palm> palms;
  for (std::size_t i = 0; i < anchors.size(); ++i) {
    const float score = sigmoid(std::clamp(scores[i], -100.0f, 100.0f));
    if (score < kMinConfidence) continue;
    const float* raw = &boxes[i * kBoxValues];
    const auto point = [&](int at) { return cv::Point2f(raw[at], raw[at + 1]) / kDetectorSize + anchors[i]; };
    const cv::Point2f half = cv::Point2f(raw[2], raw[3]) / (2 * kDetectorSize);
    palms.push_back({score, cv::Rect2f(point(0) - half, point(0) + half), point(4), point(8)});
  }
  std::sort(palms.begin(), palms.end(), [](const Palm& a, const Palm& b) { return a.score > b.score; });

  std::vector<cv::RotatedRect> result;
  const cv::Point2f origin = center - cv::Point2f(side, side) / 2;
  while (!palms.empty() && result.size() < kMaxHands) {
    const cv::Rect2f best = palms.front().box;
    Palm sum{0, {}, {}, {}};
    cv::Point2f low, high;
    std::erase_if(palms, [&](const Palm& palm) {
      if (overlap(palm.box, best) <= kMinOverlap) return false;
      sum.score += palm.score;
      low += palm.score * palm.box.tl();
      high += palm.score * palm.box.br();
      sum.wrist += palm.score * palm.wrist;
      sum.middle += palm.score * palm.middle;
      return true;
    });
    const float unit = side / sum.score;
    result.push_back(expand(origin + unit * (low + high) / 2, cv::Size2f(unit * (high.x - low.x), unit * (high.y - low.y)),
                            upright(sum.wrist, sum.middle), kPalmShift, kPalmScale));
  }
  return result;
}

// เพิ่มมือในกรอบนี้ลง hands ถ้าเป็นมือจริงและไม่ซ้ำกับที่มีแล้ว
void HandTracker::read(const cv::Mat& rgb, const cv::RotatedRect& region, std::vector<HandObservation>& hands) {
  set_image(landmarker_, crop(rgb, region, kLandmarkerSize, cv::BORDER_CONSTANT), 1 / 255.0, 0);
  landmarker_.run();
  HandObservation hand;
  hand.confidence = landmarker_.output("Identity_1").at(0);
  if (hand.confidence < kMinConfidence) return;
  hand.left = landmarker_.output("Identity_2").at(0) < 0.5f;
  const std::vector<float> raw = landmarker_.output("Identity");
  const std::vector<float> world = landmarker_.output("Identity_3");
  for (std::size_t i = 0; i < kHandPoints; ++i) {
    const cv::Point2f local(raw[3 * i] / kLandmarkerSize - 0.5f, raw[3 * i + 1] / kLandmarkerSize - 0.5f);
    hand.points[i] = region.center + turn(local * region.size.width, region.angle);
    const cv::Point2f flat = turn({world[3 * i], world[3 * i + 1]}, region.angle);
    hand.world[i] = {flat.x, flat.y, world[3 * i + 2]};
  }
  const cv::RotatedRect place = follow(hand);
  for (const HandObservation& other : hands) {
    if (same_hand(place, follow(other))) return;
  }
  hands.push_back(hand);
}

}  // namespace cloneface
