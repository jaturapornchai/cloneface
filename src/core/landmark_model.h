#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <vector>

#include "core/tflite_model.h"

namespace cloneface {

struct Landmarks {
  std::vector<cv::Point2f> points;  // พิกัดในรูปต้นฉบับ
  std::vector<float> sigmas;        // ค่าความไม่แน่นอน หน่วยพิกเซลในรูปต้นฉบับ
};

// ตัวหาจุดบนใบหน้า GLR ของ GNM (729 จุด: หน้า 663, ลิ้น 66)
class LandmarkModel {
 public:
  LandmarkModel(const std::string& model_path, const std::string& metadata_path);

  // รูปต้องมีใบหน้าเดียว เริ่มจากทั้งรูปแล้วซูมเข้าหาหน้าเอง
  Landmarks detect(const cv::Mat& bgr_image);
  // หาจุดรอบเดียวรอบหน้าที่รู้ตำแหน่งคร่าวๆ แล้ว
  Landmarks refine(const cv::Mat& bgr_image, const Landmarks& rough);

  // เลข vertex บนหัว GNM ของแต่ละจุด เรียงตรงกับ Landmarks::points
  const std::vector<int>& vertex_indices() const { return vertex_indices_; }

 private:
  Landmarks predict(const cv::Mat& rgb_image, const cv::Rect2f& region);

  TfliteModel model_;
  std::vector<int> vertex_indices_;
  int input_size_ = 0;
  float expansion_ = 0.0f;
};

}  // namespace cloneface
