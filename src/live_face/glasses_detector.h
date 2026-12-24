#pragma once

#include <opencv2/core.hpp>
#include <optional>

#include "live_face/face_tracker.h"

namespace cloneface {

// ความชัดของเส้นกรอบแว่นบนหน้า 0 คือไม่มีเส้นเลย ว่างเมื่อหน้าหันหรือก้มเงยจนตัดสินไม่ได้
std::optional<float> glasses_evidence(const cv::Mat& bgr, const FaceObservation& face);

// สะสมหลักฐานจากหลายภาพก่อนตัดสินว่าใส่แว่น
class GlassesDetector {
 public:
  void observe(std::optional<float> evidence, double seconds);
  bool wearing() const { return wearing_; }
  float evidence() const { return average_; }

 private:
  float average_ = 0;
  double watched_ = 0, last_ = 0;  // เวลาที่เห็นหน้าตรงรวมกัน, เวลาของภาพล่าสุด
  bool wearing_ = false;
};

}  // namespace cloneface
