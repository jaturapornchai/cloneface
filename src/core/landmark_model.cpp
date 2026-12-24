#include "core/landmark_model.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace cloneface {
namespace {

// ค่าเดียวกับ IterativeDetector ของ Google
constexpr int kMaxDetectionSteps = 3;
constexpr float kConvergenceIou = 0.95f;
// ย่อรูปไว้ที่ 2 เท่าของช่องรับภาพก่อนตัด กันภาพแตกโดยไม่เบลอเกิน
constexpr double kPrescaleFactor = 2.0;
constexpr int kThreads = 8;

cv::Rect2f square_around(const cv::Rect2f& box, float expansion) {
  const float side = std::max(box.width, box.height) * (1.0f + expansion);
  const cv::Point2f center(box.x + box.width / 2, box.y + box.height / 2);
  return {center.x - side / 2, center.y - side / 2, side, side};
}

float overlap(const cv::Rect2f& a, const cv::Rect2f& b) {
  const float intersection = (a & b).area();
  return intersection / (a.area() + b.area() - intersection);
}

cv::Rect2f bounds(const std::vector<cv::Point2f>& points) {
  cv::Point2f low = points.front();
  cv::Point2f high = points.front();
  for (const cv::Point2f& p : points) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) throw std::runtime_error("หาใบหน้าไม่พบ");
    low = {std::min(low.x, p.x), std::min(low.y, p.y)};
    high = {std::max(high.x, p.x), std::max(high.y, p.y)};
  }
  return {low, high};
}

cv::Mat crop(const cv::Mat& image, const cv::Rect2f& region, int size) {
  cv::Mat source = image;
  double scale = size / static_cast<double>(region.width);
  const double prescale = scale * kPrescaleFactor;
  if (prescale < 1.0) {
    cv::resize(image, source, {}, prescale, prescale, cv::INTER_AREA);
    scale /= prescale;
  }
  const double source_ratio = std::min(prescale, 1.0);
  const cv::Matx23d transform(scale, 0, -region.x * source_ratio * scale,  //
                              0, scale, -region.y * source_ratio * scale);
  cv::Mat result;
  cv::warpAffine(source, result, transform, {size, size}, cv::INTER_LINEAR, cv::BORDER_CONSTANT);
  return result;
}

cv::Mat to_rgb(const cv::Mat& bgr_image) {
  if (bgr_image.empty() || bgr_image.type() != CV_8UC3) {
    throw std::invalid_argument("ต้องเป็นรูปสี 8 bit ที่ไม่ว่าง");
  }
  cv::Mat rgb;
  cv::cvtColor(bgr_image, rgb, cv::COLOR_BGR2RGB);
  return rgb;
}

// กรอบจุดต้องมีขนาดและอยู่ในรูป ไม่เช่นนั้นถือว่าไม่มีหน้า
cv::Rect2f face_box(const Landmarks& landmarks, const cv::Rect2f& image_box) {
  const cv::Rect2f box = bounds(landmarks.points);
  if (box.width < 1 || box.height < 1 || (box & image_box).empty()) {
    throw std::runtime_error("หาใบหน้าไม่พบ");
  }
  return box;
}

cv::Rect2f box_of(const cv::Mat& image) {
  return {0, 0, static_cast<float>(image.cols), static_cast<float>(image.rows)};
}

}  // namespace

LandmarkModel::LandmarkModel(const std::string& model_path, const std::string& metadata_path)
    : model_(model_path, kThreads) {
  std::ifstream file(metadata_path);
  if (!file) throw std::runtime_error("เปิด metadata ไม่ได้: " + metadata_path);
  const nlohmann::json metadata = nlohmann::json::parse(file);
  input_size_ = metadata.at("roi_info").at("roi_size").at("width").get<int>();
  expansion_ = metadata.at("roi_info").at("expansion_factor").get<float>();
  vertex_indices_ = metadata.at("signatures").at(0).at("tasks").at(0).at("landmarks")
                        .at("landmark_indices").get<std::vector<int>>();
}

Landmarks LandmarkModel::detect(const cv::Mat& bgr_image) {
  const cv::Mat rgb = to_rgb(bgr_image);
  const cv::Rect2f image_box = box_of(rgb);
  cv::Rect2f region = square_around(image_box, 0.0f);
  cv::Rect2f previous;
  for (int step = 0; step < kMaxDetectionSteps; ++step) {
    const cv::Rect2f box = face_box(predict(rgb, region), image_box);
    region = square_around(box, expansion_);
    if (step > 0 && overlap(previous, box) >= kConvergenceIou) break;
    previous = box;
  }
  return predict(rgb, region);
}

Landmarks LandmarkModel::refine(const cv::Mat& bgr_image, const Landmarks& rough) {
  const cv::Mat rgb = to_rgb(bgr_image);
  return predict(rgb, square_around(face_box(rough, box_of(rgb)), expansion_));
}

Landmarks LandmarkModel::predict(const cv::Mat& rgb_image, const cv::Rect2f& region) {
  const cv::Mat input = crop(rgb_image, region, input_size_);
  model_.set_input(input.data, input.total() * 3);
  model_.run();
  const std::size_t count = vertex_indices_.size();
  // ลำดับ output ในไฟล์โมเดลไม่ได้รับประกัน จึงอ่านด้วยชื่อ
  const std::vector<float> coordinates = model_.output("landmarks_pixel");
  const std::vector<float> variances = model_.output("landmarks_variances");

  const float to_image = region.width / static_cast<float>(input_size_);
  Landmarks result;
  result.points.reserve(count);
  result.sigmas.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    result.points.emplace_back(region.x + coordinates[2 * i] * to_image,
                               region.y + coordinates[2 * i + 1] * to_image);
    result.sigmas.push_back(std::sqrt(variances[i]) * to_image);
  }
  return result;
}

}  // namespace cloneface
