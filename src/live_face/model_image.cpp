#include "live_face/model_image.h"

#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <utility>

namespace cloneface {

float sigmoid(float value) { return 1 / (1 + std::exp(-value)); }

std::vector<char> take(std::map<std::string, std::vector<char>>& files, const std::string& name) {
  const auto file = files.find(name);
  if (file == files.end()) throw std::runtime_error("ไฟล์โมเดล MediaPipe ไม่มี " + name);
  return std::move(file->second);
}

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

float overlap(const cv::Rect2f& a, const cv::Rect2f& b) {
  const float shared = (a & b).area();
  return shared / (a.area() + b.area() - shared);
}

}  // namespace cloneface
