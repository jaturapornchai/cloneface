#pragma once

#include <Eigen/Core>
#include <numbers>
#include <opencv2/core.hpp>
#include <vector>

namespace cloneface {

// กล้องสมมติของ MediaPipe: มุมรับภาพแนวตั้ง 63 องศา
inline constexpr float kVerticalFov = 63.0f * std::numbers::pi_v<float> / 180;

// หาท่าหัวจากจุดบนหน้าเทียบกับหน้ามาตรฐานของ MediaPipe
// ใช้วิธีเดียวกับ face_geometry/libs/geometry_pipeline.cc
class FaceGeometry {
 public:
  // metadata คือไฟล์ geometry_pipeline_metadata_landmarks.binarypb
  explicit FaceGeometry(const std::vector<char>& metadata);

  // points มี (x, y) เป็นพิกเซล และ z หน่วยเดียวกับ x
  // ผลย้ายหน้ามาตรฐาน (ซม.) ไปอยู่หน้ากล้อง แกน x ไปขวาของภาพ y ขึ้น z เข้าหากล้อง
  Eigen::Matrix4f pose(const std::vector<cv::Point3f>& points, cv::Size image) const;

 private:
  Eigen::Matrix4f align(const Eigen::Matrix3Xf& targets) const;

  Eigen::Matrix3Xf canonical_;
  Eigen::VectorXf weights_;
};

}  // namespace cloneface
