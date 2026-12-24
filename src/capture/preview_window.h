#pragma once

#include <windows.h>

#include <opencv2/core.hpp>
#include <string>

namespace cloneface {

// หน้าต่างแสดงภาพพร้อมข้อความไทย ใช้ GDI เพราะจัดสระและวรรณยุกต์ถูกตำแหน่ง ซึ่ง cv::putText ทำไม่ได้
class PreviewWindow {
 public:
  PreviewWindow(const std::wstring& title, cv::Size size);
  ~PreviewWindow();
  PreviewWindow(const PreviewWindow&) = delete;
  PreviewWindow& operator=(const PreviewWindow&) = delete;

  // วาดภาพ BGR แล้วทับด้วยหัวข้อด้านบนและคำแนะนำด้านล่าง
  void show(const cv::Mat& image, const std::wstring& heading, const std::wstring& note);
  // false เมื่อผู้ใช้ปิดหน้าต่างหรือกด Esc
  bool process_events();

 private:
  static LRESULT CALLBACK handle(HWND window, UINT message, WPARAM wide, LPARAM low);
  void draw_text(const std::wstring& text, RECT area, HFONT font);

  HWND window_ = nullptr;
  HDC memory_ = nullptr;
  HBITMAP bitmap_ = nullptr;
  HGDIOBJ old_bitmap_ = nullptr;
  HFONT large_font_ = nullptr;
  HFONT small_font_ = nullptr;
  cv::Mat canvas_;  // BGRA ใช้หน่วยความจำเดียวกับ bitmap_
  bool open_ = true;
};

}  // namespace cloneface
