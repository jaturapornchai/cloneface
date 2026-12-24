#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <functional>

#include "core/gnm_model.h"

namespace cloneface {

// แขนและมือของตัวละคร รูปร่างปั้นในท่ากางแขน แล้วข้อต่อพามาเป็นท่าที่ต้องการ
// ตำแหน่งและมุมทุกค่าเทียบกับท่าห้อยแขนข้างตัว หน่วยเมตร
inline constexpr int kFingers = 5;      // โป้ง ชี้ กลาง นาง ก้อย
inline constexpr int kFingerBones = 3;  // โคนไปปลาย
inline constexpr int kArmMatrices = 5 + kFingers * kFingerBones;
inline constexpr int kLimbMatrices = 2 * kArmMatrices;

enum Side { kLeftSide, kRightSide };

struct ArmSkeleton {
  Eigen::Vector3f shoulder, elbow, wrist;
  std::array<std::array<Eigen::Vector3f, kFingerBones + 1>, kFingers> fingers;  // ช่องสุดท้ายคือปลายนิ้ว
  // คอลัมน์: ทิศที่นิ้วชี้, ทิศไปทางนิ้วชี้, ทิศที่ฝ่ามือหัน
  Eigen::Matrix3f hand_axes;
};
const ArmSkeleton& arm_skeleton(Side side);

// แกนของมือจากข้อมือ โคนนิ้วกลาง โคนนิ้วชี้ และโคนนิ้วก้อย
Eigen::Matrix3f hand_axes(const Eigen::Vector3f& wrist, const Eigen::Vector3f& middle, const Eigen::Vector3f& index,
                          const Eigen::Vector3f& little, Side side);

// การหมุนที่เพิ่มจากท่าห้อยแขน เทียบกับข้อต่อก่อนหน้า
struct ArmPose {
  Eigen::Quaternionf upper = Eigen::Quaternionf::Identity();
  Eigen::Quaternionf forearm = Eigen::Quaternionf::Identity();
  Eigen::Quaternionf hand = Eigen::Quaternionf::Identity();
  std::array<Eigen::Quaternionf, kFingers * kFingerBones> fingers;

  ArmPose() { fingers.fill(Eigen::Quaternionf::Identity()); }
};
using LimbPose = std::array<ArmPose, 2>;

ArmPose resting_arm(Side side);
LimbPose resting_limbs();
ArmPose blend(const ArmPose& from, const ArmPose& to, float amount);

// ตำแหน่งข้อต่อเมื่ออยู่ในท่านี้
ArmSkeleton posed(Side side, const ArmPose& pose);

// พาจุดจากท่ากางแขนไปท่านี้ เรียงข้างซ้ายแล้วขวา
std::array<Eigen::Matrix4f, kLimbMatrices> limb_matrices(const LimbPose& pose);

// จุดบนซีกซ้าย: จากท่ากางแขนเป็นท่าห้อยแขน
Eigen::Vector3f hanging(const Eigen::Vector3f& p);
// กลับกัน: จากท่าห้อยแขนเป็นท่ากางแขน
Eigen::Vector3f lifted(const Eigen::Vector3f& p);

// ข้อต่อที่จุดนี้ตามไม่เกินสี่ข้อ ส่วนเต็มคือเลขข้อ เศษคือน้ำหนักคูณ kLimbShare ที่เหลืออยู่กับลำตัว
inline constexpr float kLimbShare = 0.9998f;
using LimbWeights = Eigen::Matrix<float, Eigen::Dynamic, 4, Eigen::RowMajor>;
// torso คือระยะจากจุดในท่ากางแขนถึงลำตัว
LimbWeights limb_weights(const Points& positions, const std::function<float(const Eigen::Vector3f&)>& torso);

}  // namespace cloneface
