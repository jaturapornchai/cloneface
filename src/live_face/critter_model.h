#pragma once

#include <Eigen/Core>
#include <array>
#include <vector>

#include "live_face/model_part.h"

namespace cloneface {

// สัตว์ที่มาก่อกวนในฉาก ปั้นหันไปทาง +z เท้าอยู่ที่ y = 0 หน่วยเมตร
enum class Species { kCat, kDog, kBird, kButterfly };
inline constexpr std::size_t kSpeciesCount = 4;

// ข้อต่อของแมวและหมา ขาหนึ่งข้างมีสามข้อ
enum QuadrupedBone { kPelvis, kChest, kCritterNeck, kCritterHead, kJaw, kLeftEar, kRightEar, kLids, kTail, kLegs = kTail + 5 };
inline constexpr int kQuadrupedBones = kLegs + 4 * 3;
// ข้อต่อของนก
enum BirdBone { kBirdBody, kBirdHead, kBirdLids, kFoldedWings, kLeftWing, kLeftWingTip, kRightWing, kRightWingTip, kBirdTail, kBirdLegs, kBirdBones };
// ข้อต่อของผีเสื้อ
enum ButterflyBone { kButterflyBody, kButterflyLeft, kButterflyRight, kButterflyBones };

// ตำแหน่งข้อต่อในท่ายืน
struct Quadruped {
  Eigen::Vector3f pelvis, spine, neck, head, jaw, ear, eye;  // ear และ eye เป็นข้างซ้าย
  std::array<Eigen::Vector3f, 6> tail;
  std::array<std::array<Eigen::Vector3f, 4>, 4> legs;  // หน้าซ้าย หน้าขวา หลังซ้าย หลังขวา โคนขาถึงปลายเท้า
};
const Quadruped& quadruped(Species species);

struct BirdJoints {
  Eigen::Vector3f body, neck, eye, wing, wing_tip, tail;  // ข้างซ้าย
};
const BirdJoints& bird_joints();

// เลขข้อต่ออยู่ใน limbs แบบเดียวกับแขนของตัวละคร
std::vector<ModelPart> build_critter(Species species);

}  // namespace cloneface
