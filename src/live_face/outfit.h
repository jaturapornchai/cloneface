#pragma once

#include <string>
#include <vector>

#include "live_face/model_part.h"

namespace cloneface {

inline constexpr float kFloor = -1.232f;  // ความสูงของพื้นใต้รองเท้า

struct Outfit {
  std::wstring name;
  std::vector<ModelPart> parts;  // รวมมือและผิวส่วนที่เสื้อผ้าไม่ปิด
};

std::size_t outfit_count();
Outfit build_outfit(std::size_t index);

// ระยะจากจุดถึงลำตัวและไหล่ ใช้กันผมทะลุตัว
float body_distance(const Eigen::Vector3f& p);

}  // namespace cloneface
