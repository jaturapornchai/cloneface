#pragma once

#include <memory>
#include <opencv2/core.hpp>
#include <optional>
#include <string>
#include <vector>

#include "live_face/actor_pose.h"
#include "live_face/face_tracker.h"

namespace cloneface {

// แปลงสิ่งที่กล้องเห็นเป็นสีหน้า สายตา และท่าของตัวละคร เทียบกับหน้านิ่งของคนที่นั่งอยู่
class Performer {
 public:
  explicit Performer(const std::vector<std::string>& expression_names);
  ~Performer();

  // เริ่มจำหน้านิ่งใหม่ ใช้เวลาราว 1 วินาทีที่เห็นหน้า
  void calibrate();
  bool calibrating() const;

  // เรียกหนึ่งครั้งต่อหนึ่งภาพจากกล้อง ว่างเมื่อไม่เห็นหน้า seconds ต้องเพิ่มขึ้นเรื่อยๆ
  void observe(const std::optional<FaceObservation>& face, cv::Size image, double seconds);
  // ท่า ณ เวลานี้ เรียกถี่กว่ากล้องได้
  ActorPose pose(double seconds);

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace cloneface
