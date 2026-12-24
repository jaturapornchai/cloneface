#pragma once

#include <Eigen/Core>
#include <array>
#include <map>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

#include "core/tflite_model.h"

namespace cloneface {

// ข้อมือ, นิ้วโป้ง 4, ชี้ 4, กลาง 4, นาง 4, ก้อย 4 (โคนไปปลาย)
inline constexpr std::size_t kHandPoints = 21;

struct HandObservation {
  std::array<cv::Point2f, kHandPoints> points;      // พิกเซลในภาพ
  std::array<Eigen::Vector3f, kHandPoints> world;   // เมตร แกนกล้อง: x ขวาภาพ, y ลง, z ออกจากกล้อง
  bool left = false;                                // มือซ้ายของเจ้าของมือ
  float confidence = 0;                             // 0-1
};

// จับมือได้ถึงสองข้างจากภาพต่อเนื่อง ขั้นตอนเดียวกับ MediaPipe Hand Landmarker
class HandTracker {
 public:
  explicit HandTracker(const std::string& task_path);

  std::vector<HandObservation> track(const cv::Mat& bgr);
  // ลืมตำแหน่งเดิม ใช้เมื่อเปลี่ยนไปภาพที่ไม่ต่อเนื่องกัน
  void reset();

 private:
  explicit HandTracker(std::map<std::string, std::vector<char>> files);

  std::vector<cv::RotatedRect> detect(const cv::Mat& rgb);
  void read(const cv::Mat& rgb, const cv::RotatedRect& region, std::vector<HandObservation>& hands);

  TfliteModel detector_;
  TfliteModel landmarker_;
  std::vector<cv::RotatedRect> regions_;
  int since_search_ = 0;
};

}  // namespace cloneface
