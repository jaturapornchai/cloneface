#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

#include "core/gnm_model.h"
#include "live_face/limbs.h"

namespace cloneface {

// ข้อต่อของหัวทุกแบบ เรียงเหมือน GNM
inline constexpr int kJointCount = 4;
enum Joint { kNeck, kHead, kLeftEye, kRightEye };

// ลายละเอียดของผิวที่ shader สร้างให้ เลขต้องตรงกับใน stage.cpp
enum class Surface { kBaked, kSkin, kCloth, kDenim, kLeather, kMetal, kHair, kEye, kGlow, kWet, kFuzz, kLens, kNail, kGloss };

// ค่าเต็มของ relief เป็นเมตร ครึ่งหนึ่งคือผิวเรียบ
inline constexpr float kReliefRange = 0.0012f;

// สีที่คูณเพิ่มตอนวาด ตามหน้าและสีผมที่เลือกอยู่
enum class Tone { kOwn, kSkin, kHair };

using JointWeights = Eigen::Matrix<float, Eigen::Dynamic, kJointCount, Eigen::RowMajor>;

// ชิ้นส่วนของตัวละครที่ใช้วัสดุเดียวกัน หน่วยเมตร y ขึ้น หน้าหันไปทาง +z
struct ModelPart {
  std::string name;
  Points positions;
  Points normals;
  std::vector<Eigen::Vector2f> uvs;  // มุมซ้ายบนของภาพคือ (0, 0)
  JointWeights weights;              // ส่วนที่รวมกันไม่ถึง 1 คืออยู่กับลำตัว
  LimbWeights limbs;                 // ว่างเมื่อชิ้นนี้ไม่ขยับตามแขน
  std::vector<Eigen::Vector2f> flex;  // ระยะที่ลมพัดให้เอนได้ (เมตร) และเฟสของช่อ ว่างเมื่อแข็ง
  Points tints;                      // BGR 0-1 คูณกับ texture
  std::vector<std::uint32_t> triangles;
  // จำนวนดัชนีต่อเส้น เมื่อชิ้นนี้เป็นเส้นเล็กๆ ที่เรียงสลับทั่วทั้งชิ้น มองไกลจึงวาดแค่ส่วนต้นได้ 0 คือต้องวาดครบ
  int bundle = 0;
  // ระยะที่จุดและทิศผิวเปลี่ยนเมื่อช่องสีหน้าเป็น 1 หนึ่งชุดต่อหนึ่งช่อง ว่างเมื่อชิ้นนี้ไม่ขยับตามสีหน้า
  std::vector<Points> offsets;
  std::vector<Points> normal_offsets;

  cv::Mat texture;  // BGR
  cv::Mat relief;   // ความนูนของผิว CV_16UC1 ใช้ uv เดียวกัน ว่างได้
  Surface surface = Surface::kCloth;
  Tone tone = Tone::kOwn;
};

}  // namespace cloneface
