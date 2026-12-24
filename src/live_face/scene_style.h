#pragma once

#include "live_face/scene.h"

namespace cloneface {

// ฉากหนึ่งแบบ shader เขียน entrance(), map(), sky(), shade() โดยใช้ของร่วมใน scene.cpp
struct SceneStyle {
  const wchar_t* name;
  const char* shader;
  SceneLight light;
  Air air;            // สิ่งที่ฉากปล่อยให้ถึงตัวละคร คูณกับสภาพอากาศ
  float daylight;     // ส่วนของแสงที่มาจากฟ้า ซึ่งหายไปเมื่อฟ้าครึ้ม
};

const SceneStyle& future_scene();
const SceneStyle& dinosaur_scene();
const SceneStyle& roman_scene();
const SceneStyle& egypt_scene();
const SceneStyle& underwater_scene();
const SceneStyle& castle_scene();
const SceneStyle& japan_scene();
const SceneStyle& crystal_scene();
const SceneStyle& volcano_scene();
const SceneStyle& thai_scene();

}  // namespace cloneface
