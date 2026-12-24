#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

#include "core/gnm_model.h"

namespace cloneface {

// ข้อต่อของหัวทุกแบบ เรียงเหมือน GNM
inline constexpr int kJointCount = 4;
enum Joint { kNeck, kHead, kLeftEye, kRightEye };

// ลายละเอียดของผิวที่ shader สร้างให้ เลขต้องตรงกับใน stage.cpp
enum class Surface { kBaked, kSkin, kCloth, kDenim, kLeather, kMetal, kHair, kEye, kGlow, kWet };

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
  Points tints;                      // BGR 0-1 คูณกับ texture
  std::vector<std::uint32_t> triangles;
  // ระยะที่จุดและทิศผิวเปลี่ยนเมื่อช่องสีหน้าเป็น 1 หนึ่งชุดต่อหนึ่งช่อง ว่างเมื่อชิ้นนี้ไม่ขยับตามสีหน้า
  std::vector<Points> offsets;
  std::vector<Points> normal_offsets;

  cv::Mat texture;  // BGR
  Surface surface = Surface::kCloth;
  Tone tone = Tone::kOwn;
};

}  // namespace cloneface
