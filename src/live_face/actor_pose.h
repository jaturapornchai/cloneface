#pragma once

#include <Eigen/Core>
#include <vector>

#include "core/kinematics.h"
#include "live_face/limbs.h"
#include "live_face/model_part.h"

namespace cloneface {

// ท่าและสีหน้าของตัวละครในหนึ่งเฟรม
struct ActorPose {
  std::vector<float> expression;  // เรียงตาม Face::expression_names ว่างคือหน้านิ่ง
  JointColumns<float> rotations = JointColumns<float>::Zero(3, kJointCount);  // axis-angle
  LimbPose limbs = resting_limbs();
  Eigen::Vector3f sway = Eigen::Vector3f::Zero();  // ระยะที่ไหล่เอนจากเท้า (เมตร)
  float breath = 0;                                // -1 ถึง 1
};

}  // namespace cloneface
