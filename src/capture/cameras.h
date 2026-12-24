#pragma once

#include <string>
#include <vector>

namespace cloneface {

struct CameraDevice {
  std::string name;
  bool is_usb;  // กล้องเสมือน เช่น DroidCam หรือ OBS ไม่ใช่ USB
};

// กล้องทั้งหมด เรียงตรงกับเลขกล้องของ OpenCV แบบ CAP_MSMF
std::vector<CameraDevice> list_cameras();

}  // namespace cloneface
