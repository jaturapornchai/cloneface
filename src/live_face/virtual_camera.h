#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "build_head/gpu.h"

namespace cloneface {

// ส่งภาพให้โปรแกรมประชุมเลือกเป็นกล้อง ผ่านกล้องเสมือนที่มากับ OBS Studio (ไม่ต้องเปิด OBS)
// ใช้: ถ้า due() ให้วาดลง canvas() แล้วเรียก send() และเรียก pump() ทุกรอบ
class VirtualCamera {
 public:
  // มีกล้องเสมือนของ OBS ในเครื่องหรือไม่
  static bool installed();
  static cv::Size size() { return {1280, 720}; }

  VirtualCamera();  // โยน exception ถ้าโปรแกรมอื่นใช้กล้องเสมือนอยู่
  ~VirtualCamera();
  VirtualCamera(const VirtualCamera&) = delete;
  VirtualCamera& operator=(const VirtualCamera&) = delete;

  double next() const { return next_; }  // เวลาของภาพถัดไป (วินาที)
  // เผื่อ 2 ms เพราะจอ 60 Hz วาดเร็วช้าเล็กน้อย ไม่อย่างนั้นจะข้ามภาพเป็นระยะ
  bool due(double now) const { return now >= next_ - 0.002 && fence_ == nullptr; }
  GLuint canvas() const { return canvas_.id(); }
  void send(double now);
  // ส่งภาพที่การ์ดจอแปลงเสร็จแล้ว ไม่รอถ้ายังไม่เสร็จ
  void pump();

 private:
  class Channel;  // หน่วยความจำที่ใช้ร่วมกับกล้องเสมือน

  void keep_alive(std::stop_token stop);

  std::unique_ptr<Channel> channel_;
  GpuTexture color_, packed_;
  GpuTarget canvas_, packer_;
  GpuProgram pack_;
  GLuint empty_array_ = 0, buffer_ = 0;
  GLsync fence_ = nullptr;
  double next_ = 0;
  std::jthread thread_;  // อยู่ท้ายสุด จึงหยุดก่อนของที่มันใช้ถูกทำลาย
};

}  // namespace cloneface
