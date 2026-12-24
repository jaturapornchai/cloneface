#pragma once

#include <filesystem>
#include <vector>

#include "build_head/head_mesh.h"
#include "core/gnm_model.h"

namespace cloneface {

// เขียนหัวเป็นไฟล์ .glb ไฟล์เดียว: ทุกชิ้นพร้อมวัสดุ ข้อต่อคอ/หัว/ตา และ blendshape ทุกช่องของ expressions
// expressions ต้องมีจุดเรียงเหมือน model (gnm_openxr_head.npz กับ gnm_head.npz ใช้ mesh เดียวกัน)
void save_glb(const std::filesystem::path& path, const GnmModel& model, const GnmModel& expressions,
              const Eigen::VectorXf& identity, const std::vector<HeadPart>& parts);

}  // namespace cloneface
