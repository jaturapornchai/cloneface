#pragma once

#include <opencv2/core.hpp>
#include <optional>
#include <string>
#include <vector>

#include "core/gnm_model.h"
#include "core/landmark_model.h"

namespace cloneface {

// ตรวจว่าหน้าอยู่ในภาพครบและใหญ่พอ ดูเฉพาะหน้าผากถึงคาง
// เพราะ 729 จุดรวมคอลงไปถึงคอเสื้อ ซึ่งพ้นขอบล่างของภาพได้โดยไม่เสียรูป
class FaceFraming {
 public:
  FaceFraming(const GnmModel& model, const std::vector<int>& vertex_indices);

  cv::Rect2f face_box(const Landmarks& landmarks) const;

 private:
  std::vector<std::size_t> face_points_;  // ลำดับใน 729 จุด
};

bool is_inside(const cv::Rect2f& face, const cv::Size& image);

// ข้อความบอกให้ขยับ ว่าง = อยู่ในตำแหน่งที่ถ่ายได้
std::wstring placement_problem(const std::optional<cv::Rect2f>& face, const cv::Size& image);

}  // namespace cloneface
