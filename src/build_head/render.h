#pragma once

#include <cstdint>
#include <opencv2/core.hpp>
#include <vector>

#include "build_head/head_fitter.h"

namespace cloneface {

// ทิศที่ผิวหันออกของแต่ละจุด เฉลี่ยจากสามเหลี่ยมรอบจุด
Points vertex_normals(const Points& vertices, const std::vector<std::int32_t>& triangles);

// วาดหัวแรเงาสีเดียวทับลงบน canvas (BGR) ตามกล้อง opacity 0-1
void draw_head(const Points& vertices, const std::vector<std::int32_t>& triangles, const Camera& camera,
               double opacity, cv::Mat& canvas);
// วาดด้วยสีรายจุด (BGR 0-255) ไม่แรเงา ใช้สร้างรูปทดสอบที่รู้สีจริง
void draw_colors(const Points& vertices, const std::vector<std::int32_t>& triangles,
                 const std::vector<cv::Vec3f>& colors, const Camera& camera, cv::Mat& canvas);

}  // namespace cloneface
