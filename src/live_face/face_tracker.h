#pragma once

#include <Eigen/Core>
#include <array>
#include <map>
#include <opencv2/core.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/tflite_model.h"
#include "live_face/face_geometry.h"

namespace cloneface {

inline constexpr std::size_t kBlendshapeCount = 52;
// ชื่อช่องสีหน้าของ MediaPipe เรียงตาม output ของโมเดล ซ้ายขวาคือซ้ายขวาของเจ้าของหน้า
extern const std::array<std::string_view, kBlendshapeCount> kBlendshapeNames;

struct FaceObservation {
  std::vector<cv::Point3f> points;  // 478 จุด (x, y) เป็นพิกเซลในภาพ, z หน่วยเดียวกับ x
  std::array<float, kBlendshapeCount> blendshapes{};  // 0-1
  float tongue_out = 0;  // 0-1
  Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();  // ดู FaceGeometry::pose
};

// จับหน้าเดียวจากภาพต่อเนื่อง ขั้นตอนเดียวกับ MediaPipe Face Landmarker
class FaceTracker {
 public:
  explicit FaceTracker(const std::string& task_path);

  // ว่างเมื่อไม่เห็นหน้า ภาพถัดไปเริ่มหาจากตำแหน่งเดิมก่อน ถ้าหลุดจึงค้นทั้งภาพ
  std::optional<FaceObservation> track(const cv::Mat& bgr);
  // ลืมตำแหน่งเดิม ใช้เมื่อเปลี่ยนไปภาพที่ไม่ต่อเนื่องกัน
  void reset() { region_.reset(); }

 private:
  explicit FaceTracker(std::map<std::string, std::vector<char>> files);

  std::optional<cv::RotatedRect> detect(const cv::Mat& rgb);
  std::optional<FaceObservation> landmarks(const cv::Mat& rgb, const cv::RotatedRect& region);

  TfliteModel detector_;
  TfliteModel landmarker_;
  TfliteModel blendshapes_;
  FaceGeometry geometry_;
  std::optional<cv::RotatedRect> region_;
};

}  // namespace cloneface
