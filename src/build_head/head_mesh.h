#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

#include "core/gnm_model.h"

namespace cloneface {

// ชิ้นส่วนหนึ่งของหัวที่ใช้วัสดุเดียวกัน จุดเดิมที่มีหลาย uv ถูกแยกเป็นหลายจุดเพราะการ์ดจอเก็บได้จุดละ uv เดียว
struct MeshPart {
  std::vector<int> vertices;  // เลขจุดใน GNM ของแต่ละจุด
  std::vector<Eigen::Vector2f> uvs;  // มุมซ้ายบนของภาพคือ (0, 0)
  std::vector<std::uint32_t> triangles;
};

struct HeadPart {
  std::string name;
  MeshPart mesh;
  cv::Mat texture;                     // BGR ว่างได้
  cv::Vec3f color = {255, 255, 255};   // BGR 0-255 ใช้เมื่อไม่มี texture
  float roughness = 0.6f;
};

// สามเหลี่ยมที่ทั้งสามจุดอยู่ในกลุ่มชื่อนี้ของโมเดล
MeshPart select_part(const GnmModel& model, const std::string& group);

// ทุกชิ้นของหัว โดยตา ฟัน เหงือก ลิ้นใช้สีกลางเพราะรูปถ่ายเห็นไม่พอ
std::vector<HeadPart> head_parts(const GnmModel& model, const cv::Mat& skin_texture);

}  // namespace cloneface
