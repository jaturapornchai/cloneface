#include "capture/framing.h"

#include <algorithm>
#include <opencv2/imgproc.hpp>

namespace cloneface {
namespace {

constexpr float kMinFaceHeight = 0.16f;  // สัดส่วนหน้าผากถึงคางต่อความสูงภาพ

}  // namespace

FaceFraming::FaceFraming(const GnmModel& model, const std::vector<int>& vertex_indices) {
  const std::vector<int> face = model.group("hockey_mask");
  for (std::size_t i = 0; i < vertex_indices.size(); ++i) {
    if (std::find(face.begin(), face.end(), vertex_indices[i]) != face.end()) face_points_.push_back(i);
  }
}

cv::Rect2f FaceFraming::face_box(const Landmarks& landmarks) const {
  std::vector<cv::Point2f> points;
  points.reserve(face_points_.size());
  for (const std::size_t i : face_points_) points.push_back(landmarks.points[i]);
  return cv::boundingRect(points);
}

bool is_inside(const cv::Rect2f& face, const cv::Size& image) {
  return face.x >= 0 && face.y >= 0 && face.br().x <= static_cast<float>(image.width) &&
         face.br().y <= static_cast<float>(image.height);
}

std::wstring placement_problem(const std::optional<cv::Rect2f>& face, const cv::Size& image) {
  if (!face) return L"ไม่เห็นหน้า ให้หน้าอยู่ในกรอบ";
  if (!is_inside(*face, image)) return L"หน้าหลุดขอบภาพ ขยับมาอยู่ในกรอบ";
  if (face->height < kMinFaceHeight * static_cast<float>(image.height)) return L"เข้ามาใกล้กล้องอีกนิด";
  return L"";
}

}  // namespace cloneface
