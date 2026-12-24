// เทียบตัวจับหน้าของเรากับ MediaPipe ต้นฉบับบนภาพเดียวกัน (tests/reference/mediapipe.json)
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#include "live_face/face_tracker.h"

namespace fs = std::filesystem;

namespace {

int failures = 0;

void check(const std::string& name, double value, double limit, const std::string& unit) {
  const bool passed = value <= limit;
  failures += !passed;
  std::cout << (passed ? "ผ่าน  " : "ไม่ผ่าน  ") << name << std::format(": {:.4f} {} (เกณฑ์ {})\n", value, unit, limit);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const fs::path root = argv[1];
  try {
    std::ifstream file(root / "tests/reference/mediapipe.json");
    const nlohmann::json reference = nlohmann::json::parse(file).at("images");
    cloneface::FaceTracker tracker((root / "models/mediapipe/face_landmarker.task").string());
    for (const auto& [name, expected] : reference.items()) {
      const cv::Mat image = cv::imread((root / "tests/data" / name).string());
      tracker.reset();
      const auto face = tracker.track(image);
      if (!face) throw std::runtime_error("ไม่เห็นหน้าใน " + name);

      double point_error = 0;
      const auto& points = expected.at("points");
      for (std::size_t i = 0; i < face->points.size(); ++i) {
        point_error = std::max(point_error, std::hypot(face->points[i].x - points[i][0].get<double>(),
                                                       face->points[i].y - points[i][1].get<double>()));
      }
      double shape_error = 0;
      for (std::size_t i = 0; i < cloneface::kBlendshapeCount; ++i) {
        const double score = expected.at("blendshapes").at(std::string(cloneface::kBlendshapeNames[i])).get<double>();
        shape_error = std::max(shape_error, std::abs(face->blendshapes[i] - score));
      }
      Eigen::Matrix4f pose;
      for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) pose(r, c) = expected.at("pose")[r][c].get<float>();
      }
      const double chord = (pose.topLeftCorner<3, 3>() - face->pose.topLeftCorner<3, 3>()).norm();
      const double angle = 2 * std::asin(std::min(1.0, chord / std::sqrt(8.0))) * 180 / CV_PI;
      check(name + " จุดที่คลาดมากสุด", point_error, 0.5, "px");
      check(name + " ช่องสีหน้าที่คลาดมากสุด", shape_error, 0.05, "");
      check(name + " มุมหัวคลาด", angle, 0.5, "องศา");

      // ภาพเดิมซ้ำๆ แทนหน้าที่อยู่นิ่ง: กรอบจากการค้นกับกรอบจากการตามต่างกันได้ในภาพแรก แต่หลังจากนั้นจุดต้องนิ่ง
      std::vector<cv::Point3f> previous = face->points;
      double drift = 0;
      for (int frame = 0; frame < 6; ++frame) {
        const auto again = tracker.track(image);
        if (!again) throw std::runtime_error("ตามหน้าต่อไม่ได้ใน " + name);
        drift = 0;
        for (std::size_t i = 0; i < previous.size(); ++i) {
          drift += std::hypot(again->points[i].x - previous[i].x, again->points[i].y - previous[i].y);
        }
        drift /= static_cast<double>(previous.size());
        std::cout << std::format("        เลื่อน {:.2f} px\n", drift);
        previous = again->points;
      }
      check(name + " จุดเลื่อนเมื่อหน้านิ่ง", drift, 0.5, "px");
    }
    tracker.reset();
    check("ภาพว่างไม่มีหน้า", tracker.track(cv::Mat(480, 640, CV_8UC3, cv::Scalar::all(90))).has_value(), 0, "");
  } catch (const std::exception& error) {
    std::cerr << "ผิดพลาด: " << error.what() << '\n';
    return 1;
  }
  return failures == 0 ? 0 : 1;
}
