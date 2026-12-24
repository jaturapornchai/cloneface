#pragma once

#include <array>
#include <opencv2/core.hpp>
#include <optional>
#include <vector>

#include "live_face/face_tracker.h"
#include "live_face/hand_tracker.h"
#include "live_face/limbs.h"
#include "live_face/one_euro.h"

namespace cloneface {

// แปลงมือที่กล้องเห็นเป็นท่าแขน มือ และนิ้วของตัวละคร มือที่ไม่เห็นห้อยลงข้างตัว
class ArmPerformer {
 public:
  // เรียกหนึ่งครั้งต่อหนึ่งภาพจากกล้อง seconds ต้องเพิ่มขึ้นเรื่อยๆ
  void observe(const std::vector<HandObservation>& hands, const std::optional<FaceObservation>& face, cv::Size image,
               double seconds);
  // ท่า ณ เวลานี้ เรียกถี่กว่ากล้องได้
  LimbPose pose(double seconds);

 private:
  struct Arm {
    // เร็วตามมือที่ขยับจริง แต่นิ่งเมื่อมือนิ่ง
    OneEuro filter{1.6f, 6.0f};
    Eigen::ArrayXf target, shown;
    double seen = -1e9;
    float share = 0;  // 0 คือห้อยแขน 1 คือตามกล้อง
  };

  std::array<Arm, 2> arms_;
  std::optional<Eigen::Vector3f> neck_;  // จุดหลังคางของผู้ใช้ในแกนกล้อง
  double observed_ = -1e9, posed_ = -1e9;
};

// ท่าแขนที่พามือไปตำแหน่งและทิศที่วัดได้ measured เรียงแบบ measure_hand()
ArmPose reach(Side side, const Eigen::ArrayXf& measured);

// ข้อมือเทียบกับหัวของตัวละคร 3, แกนมือ 6, ทิศกระดูกนิ้วในแกนมือ 45
Eigen::ArrayXf measure_hand(const HandObservation& hand, Side side, const Eigen::Vector3f& neck, cv::Size image);

}  // namespace cloneface
