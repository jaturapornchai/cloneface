#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "build_head/gpu.h"

namespace cloneface {

inline constexpr std::size_t kPanelRows = 8;  // หน้าตา ทรงผม สีผม เสื้อผ้า แว่นตา ฉาก อากาศ สัตว์

// ปุ่มหนึ่งปุ่มบนแผง index คือแถว (ปุ่มลูกศร) หรือระยะซูม
struct Control {
  enum class Kind { kNone, kPrevious, kNext, kZoom, kCalibrate, kRandom, kSend };
  Kind kind = Kind::kNone;
  int index = 0;
  bool operator==(const Control&) const = default;
};

enum class Signal { kOff, kGood, kWait, kBad };  // สีจุดหน้าข้อความสถานะ

// สิ่งที่แผงแสดง ตัวอักษรวาดใหม่เฉพาะเมื่อค่าเหล่านี้เปลี่ยน
struct PanelContent {
  std::array<std::wstring, kPanelRows> values;
  int zoom = 0;  // ปุ่มซูมที่ตรงกับภาพ -1 คือไม่ตรงปุ่มไหน
  bool sending = false;  // กำลังส่งภาพเป็นกล้อง
  std::wstring status;
  Signal signal = Signal::kOff;
  std::wstring preview_note;  // ข้อความในกรอบกล้องเมื่อไม่มีภาพ
  bool operator==(const PanelContent&) const = default;
};

// แผงควบคุมด้านซ้าย วาดทับภาพบนหน้าต่าง พิกัดเป็นพิกเซลนับจากมุมซ้ายบน
class Panel {
 public:
  Panel();
  ~Panel();
  Panel(const Panel&) = delete;
  Panel& operator=(const Panel&) = delete;

  // จัดตำแหน่งตามขนาดหน้าต่างและการย่อขยายของจอ ย่อลงเองเมื่อหน้าต่างเตี้ย
  void layout(cv::Size window, float dpi_scale);
  // ภาพจากกล้อง (ยังไม่กลับซ้ายขวา) กับจุดบนหน้าในพิกัดของภาพนั้น ภาพว่างคือไม่แสดง
  void set_preview(const cv::Mat& bgr, const std::vector<cv::Point2f>& points);
  void draw(const PanelContent& content, Control hover, Control pressed);
  // หน้าจอรอ มีข้อความกลางหน้าต่าง
  void draw_message(cv::Size window, float dpi_scale, const std::wstring& text);

  Control hit(cv::Point2f at) const;
  bool covers(cv::Point2f at) const;
  float right() const;  // ขอบขวาของแผง

 private:
  struct Widget {
    Control control;
    cv::Rect2f area;
  };

  // จากพิกัดบนแผงที่จอ 100% เป็นพิกเซลในหน้าต่าง
  cv::Rect2f place(float x, float y, float width, float height) const;
  void begin(cv::Size window) const;
  void fill(const cv::Rect2f& area, float radius, const cv::Vec4f& rgba) const;
  void paint(const GpuTexture& texture, const cv::Rect2f& area, float radius) const;
  void draw_buttons(const PanelContent& content, Control hover, Control pressed) const;
  void compose(const PanelContent& content);

  GpuProgram program_;
  GLuint array_ = 0;
  cv::Size window_;
  float scale_ = 1;
  std::vector<Widget> widgets_;
  std::unique_ptr<GpuTexture> text_, preview_, message_;
  PanelContent shown_;
  std::wstring message_text_;
  bool stale_ = true;  // ต้องวาดตัวอักษรใหม่
  bool has_preview_ = false;
};

}  // namespace cloneface
