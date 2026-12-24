#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <functional>

#include "live_face/model_part.h"

namespace cloneface {

// ระยะจากจุดถึงผิว (เมตร) ติดลบเมื่ออยู่ข้างใน
using Sdf = std::function<float(const Eigen::Vector3f&)>;

namespace sdf {

// ตัดมุมเป็นค่าต่อเนื่องระหว่างสองผิว ยิ่ง k มาก รอยเชื่อมยิ่งมน
inline float join(float a, float b, float k) {
  const float h = std::max(k - std::abs(a - b), 0.0f) / k;
  return std::min(a, b) - h * h * k * 0.25f;
}
inline float cut(float a, float b, float k) { return -join(-a, -b, k); }

inline float ellipsoid(const Eigen::Vector3f& p, const Eigen::Vector3f& center, const Eigen::Vector3f& radii) {
  const Eigen::Vector3f q = p - center;
  const float a = (q.array() / radii.array()).matrix().norm();
  const float b = (q.array() / radii.array().square()).matrix().norm();
  return b < 1e-6f ? -radii.minCoeff() : a * (a - 1) / b;
}

// แท่งปลายมนที่รัศมีหัวท้ายต่างกันได้
inline float limb(const Eigen::Vector3f& p, const Eigen::Vector3f& a, const Eigen::Vector3f& b, float ra, float rb) {
  const Eigen::Vector3f axis = b - a;
  const float t = std::clamp((p - a).dot(axis) / axis.squaredNorm(), 0.0f, 1.0f);
  return (p - a - t * axis).norm() - (ra + (rb - ra) * t);
}

inline float box(const Eigen::Vector3f& p, const Eigen::Vector3f& center, const Eigen::Vector3f& half, float round) {
  const Eigen::Vector3f q = (p - center).cwiseAbs() - half + Eigen::Vector3f::Constant(round);
  return q.cwiseMax(0.0f).norm() + std::min(q.maxCoeff(), 0.0f) - round;
}

// วงแหวนรอบแกน y
inline float ring(const Eigen::Vector3f& p, const Eigen::Vector3f& center, float rx, float rz, float thickness) {
  const Eigen::Vector3f q = p - center;
  const float a = std::hypot(q.x() / rx, q.z() / rz);
  const float around = (a - 1) * std::min(rx, rz);
  return std::hypot(around, q.y()) - thickness;
}

}  // namespace sdf

// แปลงผิวเป็นสามเหลี่ยมภายในกล่อง low-high ช่องกว้าง cell เมตร ทิศผิวมาจากผิวจริงจึงเรียบ
// occluder ใช้คำนวณเงาในซอกของทุกจุด
ModelPart mesh_sdf(const Sdf& surface, const Sdf& occluder, const Eigen::Vector3f& low, const Eigen::Vector3f& high,
                   float cell);

}  // namespace cloneface
