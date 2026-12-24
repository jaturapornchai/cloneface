#include "capture/preview_window.h"

#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace cloneface {
namespace {

constexpr wchar_t kClassName[] = L"cloneface_preview";
constexpr int kHeadingHeight = 72;
constexpr int kNoteHeight = 52;

HFONT make_font(int height) {
  return CreateFontW(-height, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                     OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH,
                     L"Leelawadee UI");
}

void darken(cv::Mat area) { area.convertTo(area, -1, 0.35); }

}  // namespace

PreviewWindow::PreviewWindow(const std::wstring& title, cv::Size size) {
  WNDCLASSW window_class{};
  window_class.lpfnWndProc = &PreviewWindow::handle;
  window_class.hInstance = GetModuleHandleW(nullptr);
  window_class.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));  // IDC_ARROW
  window_class.lpszClassName = kClassName;
  RegisterClassW(&window_class);

  constexpr DWORD kStyle = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
  RECT frame{0, 0, size.width, size.height};
  AdjustWindowRect(&frame, kStyle, FALSE);
  const int width = frame.right - frame.left;
  const int height = frame.bottom - frame.top;
  // กลางจอด้านบน ให้ตาอยู่ใกล้กล้องที่มักติดบนจอ
  window_ = CreateWindowExW(0, kClassName, title.c_str(), kStyle,
                            (GetSystemMetrics(SM_CXSCREEN) - width) / 2, 0, width, height, nullptr,
                            nullptr, window_class.hInstance, this);
  if (window_ == nullptr) throw std::runtime_error("เปิดหน้าต่างไม่ได้");

  BITMAPINFO info{};
  info.bmiHeader.biSize = sizeof(info.bmiHeader);
  info.bmiHeader.biWidth = size.width;
  info.bmiHeader.biHeight = -size.height;  // แถวแรกอยู่บน เหมือน OpenCV
  info.bmiHeader.biPlanes = 1;
  info.bmiHeader.biBitCount = 32;
  void* pixels = nullptr;
  memory_ = CreateCompatibleDC(nullptr);
  bitmap_ = CreateDIBSection(memory_, &info, DIB_RGB_COLORS, &pixels, nullptr, 0);
  if (bitmap_ == nullptr) throw std::runtime_error("สร้างภาพสำหรับหน้าต่างไม่ได้");
  old_bitmap_ = SelectObject(memory_, bitmap_);
  canvas_ = cv::Mat(size, CV_8UC4, pixels);
  canvas_.setTo(cv::Scalar::all(0));
  large_font_ = make_font(38);
  small_font_ = make_font(24);
  ShowWindow(window_, SW_SHOW);
  SetForegroundWindow(window_);
}

PreviewWindow::~PreviewWindow() {
  if (window_ != nullptr) DestroyWindow(window_);
  if (old_bitmap_ != nullptr) SelectObject(memory_, old_bitmap_);
  DeleteObject(bitmap_);
  DeleteDC(memory_);
  DeleteObject(large_font_);
  DeleteObject(small_font_);
}

void PreviewWindow::draw_text(const std::wstring& text, RECT area, HFONT font) {
  const HGDIOBJ old_font = SelectObject(memory_, font);
  SetBkMode(memory_, TRANSPARENT);
  SetTextColor(memory_, RGB(255, 255, 255));
  DrawTextW(memory_, text.c_str(), -1, &area, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
  SelectObject(memory_, old_font);
}

void PreviewWindow::show(const cv::Mat& image, const std::wstring& heading, const std::wstring& note) {
  GdiFlush();
  cv::Mat resized;
  cv::resize(image, resized, canvas_.size(), 0, 0, cv::INTER_LINEAR);
  cv::cvtColor(resized, canvas_, cv::COLOR_BGR2BGRA);
  darken(canvas_.rowRange(0, kHeadingHeight));
  darken(canvas_.rowRange(canvas_.rows - kNoteHeight, canvas_.rows));
  draw_text(heading, {0, 0, canvas_.cols, kHeadingHeight}, large_font_);
  draw_text(note, {0, canvas_.rows - kNoteHeight, canvas_.cols, canvas_.rows}, small_font_);
  GdiFlush();
  InvalidateRect(window_, nullptr, FALSE);
  UpdateWindow(window_);
}

bool PreviewWindow::process_events() {
  MSG message;
  while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) {
    TranslateMessage(&message);
    DispatchMessageW(&message);
  }
  return open_;
}

LRESULT CALLBACK PreviewWindow::handle(HWND window, UINT message, WPARAM wide, LPARAM low) {
  if (message == WM_NCCREATE) {
    const auto* create = reinterpret_cast<const CREATESTRUCTW*>(low);
    SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(create->lpCreateParams));
  }
  auto* self = reinterpret_cast<PreviewWindow*>(GetWindowLongPtrW(window, GWLP_USERDATA));
  switch (self == nullptr ? WM_NULL : message) {
    case WM_PAINT: {
      PAINTSTRUCT paint;
      const HDC screen = BeginPaint(window, &paint);
      BitBlt(screen, 0, 0, self->canvas_.cols, self->canvas_.rows, self->memory_, 0, 0, SRCCOPY);
      EndPaint(window, &paint);
      return 0;
    }
    case WM_CLOSE:
      self->open_ = false;  // ให้วงหลักเป็นคนปิด
      return 0;
    case WM_KEYDOWN:
      if (wide == VK_ESCAPE) self->open_ = false;
      return 0;
    default:
      return DefWindowProcW(window, message, wide, low);
  }
}

}  // namespace cloneface
