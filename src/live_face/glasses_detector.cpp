#include "live_face/glasses_detector.h"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

namespace cloneface {
namespace {

const cv::Size kPatch(256, 128);  // หางตาสองข้างห่างกัน 144 จุด
constexpr float kMostTurn = 0.22f, kMostNod = 0.30f;
// วัดจากภาพหน้าตรง: ไม่ใส่แว่นได้ไม่เกิน 0.07 ใส่กรอบโลหะบางได้ตั้งแต่ 0.3 กรอบหนาเกิน 1
constexpr float kWearing = 0.18f, kBare = 0.12f;
constexpr double kMemory = 0.6, kEnough = 0.7;  // วินาที

// เส้นแนวนอนที่มืดหรือสว่างกว่าทั้งเหนือและใต้มัน เทียบกับความสว่างรอบๆ
float line_contrast(const cv::Mat& gray, cv::Range columns, cv::Range rows) {
  cv::Mat profile;
  cv::reduce(gray.colRange(columns), profile, 1, cv::REDUCE_AVG);
  cv::GaussianBlur(profile, profile, {1, 3}, 0.8);
  float best = 0;
  for (int y = rows.start; y < rows.end; ++y) {
    for (const int reach : {4, 6, 8}) {
      if (y - reach < 0 || y + reach >= profile.rows) continue;
      const float above = profile.at<float>(y - reach), here = profile.at<float>(y), below = profile.at<float>(y + reach);
      const float line = std::max(std::min(above, below) - here, here - std::max(above, below));
      best = std::max(best, line / (0.5f * (above + below) + 10));
    }
  }
  return best;
}

}  // namespace

std::optional<float> glasses_evidence(const cv::Mat& bgr, const FaceObservation& face) {
  if (std::abs(face.pose(0, 2)) > kMostTurn || std::abs(face.pose(1, 2)) > kMostNod) return {};
  const auto at = [&face](std::size_t i) { return cv::Point2f(face.points[i].x, face.points[i].y); };
  const cv::Point2f from[] = {at(33), at(263), at(2)};  // หางตาสองข้างและใต้จมูก
  const cv::Point2f to[] = {{56, 40}, {200, 40}, {128, 126}};
  cv::Mat gray;
  cv::warpAffine(bgr, gray, cv::getAffineTransform(from, to), kPatch, cv::INTER_AREA, cv::BORDER_REPLICATE);
  cv::cvtColor(gray, gray, cv::COLOR_BGR2GRAY);
  gray.convertTo(gray, CV_32F);
  // สะพานแว่นพาดสันจมูก และขอบล่างใต้ตาทั้งสองข้าง
  const float bridge = line_contrast(gray, {121, 135}, {18, 50});
  const float under = std::min(line_contrast(gray, {70, 94}, {60, 92}), line_contrast(gray, {162, 186}, {60, 92}));
  return bridge + 0.5f * under;
}

void GlassesDetector::observe(std::optional<float> evidence, double seconds) {
  const double passed = std::clamp(seconds - last_, 0.0, 0.2);
  last_ = seconds;
  if (!evidence) return;
  average_ += (*evidence - average_) * static_cast<float>(1 - std::exp(-passed / kMemory));
  watched_ += passed;
  if (watched_ < kEnough) return;
  wearing_ = average_ > (wearing_ ? kBare : kWearing);
}

}  // namespace cloneface
