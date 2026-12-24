#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace cloneface {

// ค่าสุ่ม 0-1 ที่เหมือนเดิมทุกครั้งสำหรับเลขเดิม
inline float random_at(std::uint32_t n) {
  n = (n ^ 61u) ^ (n >> 16);
  n *= 9u;
  n ^= n >> 4;
  n *= 0x27d4eb2du;
  n ^= n >> 15;
  return static_cast<float>(n & 0xffffffu) / 16777216.0f;
}

// ค่าสุ่มต่อเนื่อง -1 ถึง 1 เปลี่ยนหนึ่งรอบต่อหนึ่งหน่วย
inline float noise(const Eigen::Vector3f& p) {
  const Eigen::Vector3f cell = p.array().floor();
  const Eigen::Vector3f f = p - cell;
  const Eigen::Vector3f s = f.array() * f.array() * (3 - 2 * f.array());
  const Eigen::Vector3i c = cell.cast<int>();
  float sum = 0;
  for (int i = 0; i < 8; ++i) {
    const int x = i & 1, y = (i >> 1) & 1, z = i >> 2;
    const auto hash = static_cast<std::uint32_t>((c.x() + x) * 73856093) ^
                      static_cast<std::uint32_t>((c.y() + y) * 19349663) ^
                      static_cast<std::uint32_t>((c.z() + z) * 83492791);
    sum += random_at(hash) * (x ? s.x() : 1 - s.x()) * (y ? s.y() : 1 - s.y()) * (z ? s.z() : 1 - s.z());
  }
  return 2 * sum - 1;
}

inline float smooth(float from, float to, float value) {
  const float t = std::min(1.0f, std::max(0.0f, (value - from) / (to - from)));
  return t * t * (3 - 2 * t);
}

}  // namespace cloneface
