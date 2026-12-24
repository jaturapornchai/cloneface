#pragma once

#include <Eigen/Core>
#include <opencv2/core.hpp>
#include <optional>
#include <vector>

#include "core/gnm_model.h"
#include "core/landmark_model.h"

namespace cloneface {

// กล้องรูเข็ม จุดศูนย์กลางอยู่กลางรูป แกน y ขึ้น กล้องมองไปทาง -z
struct Camera {
  double focal = 0;  // พิกเซล
  cv::Point2d center;

  cv::Point2d project(const Eigen::Vector3d& p) const {
    return {center.x - focal * p.x() / p.z(), center.y + focal * p.y() / p.z()};
  }
};

// จุดบนหน้าที่หาได้จากรูปหนึ่งใบ
struct Observation {
  Landmarks landmarks;
  cv::Size image_size;
  std::optional<double> focal;  // พิกเซล จาก EXIF ถ้ามี
};

struct HeadPose {
  Eigen::Matrix3d rotation;
  Eigen::Vector3d translation;

  double yaw_degrees() const;    // บวก = หน้าหันไปทางขวาของรูป
  double pitch_degrees() const;  // บวก = เงย
};

struct FittedView {
  GnmParameters parameters;  // identity เหมือนกันทุกรูป
  Camera camera;
  double error_pixels = 0;  // ค่ากลางของระยะระหว่างจุดของหัวกับจุดในรูป
};

struct HeadFit {
  Eigen::VectorXf identity;
  std::vector<FittedView> views;
  int iterations = 0;
  double seconds = 0;
};

// หารูปหน้าชุดเดียวที่อธิบายจุดบนหน้าของทุกรูปพร้อมกัน
class HeadFitter {
 public:
  // vertex_indices คือเลขจุดบนหัวของแต่ละจุดใน Landmarks ส่วน model ต้องอยู่นานกว่าตัว fitter
  HeadFitter(const GnmModel& model, const std::vector<int>& vertex_indices);

  // ท่าหัวคร่าวๆ จากหัวค่าเฉลี่ย ใช้เริ่มการ fit และบอกมุมตอนถ่ายรูป
  HeadPose estimate_pose(const Observation& observation) const;

  HeadFit fit(const std::vector<Observation>& observations) const;

 private:
  const GnmModel& model_;
  std::vector<int> vertex_indices_;
  HeadRig rig_;
  Eigen::VectorXd identity_prior_;  // น้ำหนักต่อช่อง
};

// โฟกัสจาก EXIF หรือค่าเดาเท่ากับด้านยาวของรูป
double initial_focal(const Observation& observation);
Camera make_camera(const Observation& observation, double focal);

}  // namespace cloneface
