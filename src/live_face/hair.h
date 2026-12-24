#pragma once

#include <string>
#include <vector>

#include "live_face/face.h"
#include "live_face/model_part.h"

namespace cloneface {

struct Hair {
  std::vector<ModelPart> parts;  // ว่างเมื่อไม่มีผม
};

struct HairColor {
  const wchar_t* name;
  cv::Vec3f bgr;  // 0-1
};

std::size_t hair_count();
const wchar_t* hair_name(std::size_t index);
// ผมงอกจากหนังศีรษะของหน้านี้ จึงต้องสร้างใหม่เมื่อเปลี่ยนหน้า
Hair build_hair(std::size_t index, const Face& face);

const std::vector<HairColor>& hair_colors();

}  // namespace cloneface
