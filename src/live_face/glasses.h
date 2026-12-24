#pragma once

#include <vector>

#include "live_face/face.h"
#include "live_face/model_part.h"

namespace cloneface {

struct Glasses {
  std::vector<ModelPart> parts;  // เลนส์อยู่ท้ายสุด เพราะต้องวาดทับของที่อยู่ข้างหลัง
};

std::size_t glasses_count();
const wchar_t* glasses_name(std::size_t index);
// แว่นวางบนสันจมูกและหูของหน้านี้ จึงต้องสร้างใหม่เมื่อเปลี่ยนหน้า
Glasses build_glasses(std::size_t index, const Face& face);

}  // namespace cloneface
