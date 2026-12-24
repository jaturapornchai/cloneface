#pragma once

#include <Eigen/Core>

#include "live_face/model_part.h"

namespace cloneface {

// มือข้างซ้ายในท่าห้อยแขน (ดู hanging ใน limbs.h) ระยะถึงผิวเป็นเมตร
float hand_shape(const Eigen::Vector3f& p);
// ถุงมือหนา thick เมตร นิ้วแยกจากกันแม้ถุงมือหนากว่าช่องระหว่างนิ้ว
float glove_shape(const Eigen::Vector3f& p, float thick);
// ผิวเดียวกันพร้อมลายมือ รอยพับข้อ เอ็น และเส้นเลือด
float hand_skin(const Eigen::Vector3f& p);
// สีผิว BGR ที่คูณเพิ่ม: ปลายนิ้วและข้ออมชมพู ฝ่ามืออ่อน ร่องเข้ม
Eigen::Vector3f hand_tint(const Eigen::Vector3f& p);
// เล็บของทั้งสองมือรวมในชิ้นเดียว อยู่ในท่ากางแขนที่ใช้ปั้น ยังไม่มีน้ำหนักข้อต่อและสี
ModelPart hand_nails();

}  // namespace cloneface
