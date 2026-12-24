#include "live_face/panel.h"

#include <windows.h>

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace cloneface {
namespace {

// ขนาดทั้งหมดเป็นพิกเซลที่จอ 100% ระยะห่างเป็นเท่าของ 8
constexpr float kMargin = 16, kWidth = 300, kHeight = 817, kPad = 16, kGap = 8;
constexpr float kInner = kWidth - 2 * kPad;
constexpr float kRowsTop = 56, kRow = 36, kLabel = 64, kArrow = 32;
constexpr float kZoomTop = 416, kActionTop = 460, kSendTop = 504, kPreviewTop = 556, kPreviewHeight = 151;
constexpr float kStatusTop = 715, kStatusHeight = 24, kHintTop = 747, kHintHeight = 18;

const cv::Vec4f kCard(0.055f, 0.060f, 0.085f, 0.82f);  // RGBA
const cv::Vec4f kIdle(1, 1, 1, 0.08f), kHover(1, 1, 1, 0.18f), kRowBack(1, 1, 1, 0.05f);
const cv::Vec4f kAccent(0.33f, 0.45f, 0.95f, 1), kAccentHover(0.42f, 0.54f, 1.0f, 1), kAccentPressed(0.25f, 0.35f, 0.78f, 1);
const cv::Scalar kText(248, 244, 242), kDim(184, 172, 166);  // BGR

constexpr char kVertex[] = R"(#version 450
uniform vec4 box;
uniform vec2 window;
out vec2 local;
void main() {
  local = vec2(gl_VertexID & 1, gl_VertexID >> 1) * box.zw;
  vec2 at = (box.xy + local) / window * 2.0 - 1.0;
  gl_Position = vec4(at.x, -at.y, 0, 1);
})";

// สี่เหลี่ยมมุมมน สีพื้นหรือภาพที่คูณ alpha แล้ว
constexpr char kFragment[] = R"(#version 450
in vec2 local;
uniform vec4 box, color;
uniform float radius;
uniform bool textured;
layout(binding = 0) uniform sampler2D image;
out vec4 result;
void main() {
  vec2 q = abs(local - box.zw * 0.5) - box.zw * 0.5 + radius;
  float edge = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;
  vec4 c = textured ? texture(image, local / box.zw) : vec4(color.rgb * color.a, color.a);
  result = c * clamp(0.5 - edge, 0.0, 1.0);
})";

enum class Style { kTitle, kBody, kStrong, kSmall, kHint };

// ตัวอักษรจาก GDI และเส้นสัญลักษณ์ ผสมลงภาพ BGRA ที่คูณ alpha แล้ว
class Ink {
 public:
  Ink(cv::Size size, float scale) : scale_(scale), layer_(size, CV_8UC4, cv::Scalar::all(0)) {
    BITMAPINFO info{};
    info.bmiHeader.biSize = sizeof(info.bmiHeader);
    info.bmiHeader.biWidth = size.width;
    info.bmiHeader.biHeight = -size.height;  // แถวแรกอยู่บน เหมือน OpenCV
    info.bmiHeader.biPlanes = 1;
    info.bmiHeader.biBitCount = 32;
    void* pixels = nullptr;
    dc_ = CreateCompatibleDC(nullptr);
    bitmap_ = CreateDIBSection(dc_, &info, DIB_RGB_COLORS, &pixels, nullptr, 0);
    if (bitmap_ == nullptr) throw std::runtime_error("สร้างภาพตัวอักษรไม่ได้");
    old_bitmap_ = SelectObject(dc_, bitmap_);
    mask_ = cv::Mat(size, CV_8UC4, pixels);
    SetBkMode(dc_, TRANSPARENT);
    SetTextColor(dc_, RGB(255, 255, 255));
    SetTextAlign(dc_, TA_LEFT | TA_BASELINE);
  }
  ~Ink() {
    SelectObject(dc_, old_bitmap_);
    DeleteObject(bitmap_);
    DeleteDC(dc_);
  }
  Ink(const Ink&) = delete;
  Ink& operator=(const Ink&) = delete;

  // กลางแนวตั้งคิดจากความสูงตัว ก ข้อความในแถวเดียวกันจึงใช้เส้นฐานเดียวกันพอดี
  void text(const std::wstring& value, Style style, const cv::Rect2f& area, bool centered, const cv::Scalar& color) {
    const HFONT font = make_font(style);
    const HGDIOBJ old_font = SelectObject(dc_, font);
    TEXTMETRICW metrics;
    GetTextMetricsW(dc_, &metrics);
    GLYPHMETRICS glyph{};
    const MAT2 identity{{0, 1}, {0, 0}, {0, 0}, {0, 1}};
    GetGlyphOutlineW(dc_, L'ก', GGO_METRICS, &glyph, 0, nullptr, &identity);
    SIZE extent;
    GetTextExtentPoint32W(dc_, value.c_str(), static_cast<int>(value.size()), &extent);
    const int x = cvRound(area.x + (centered ? (area.width - static_cast<float>(extent.cx)) / 2 : 0));
    const int baseline = cvRound(area.y + (area.height + static_cast<float>(glyph.gmptGlyphOrigin.y)) / 2);
    const cv::Rect used = cv::Rect(x - 2, baseline - metrics.tmAscent - 2, extent.cx + 4,
                                   metrics.tmHeight + 4) & cv::Rect({}, layer_.size());
    if (!used.empty()) {
      mask_(used).setTo(cv::Scalar::all(0));
      TextOutW(dc_, x, baseline, value.c_str(), static_cast<int>(value.size()));
      GdiFlush();
      cv::Mat coverage;
      cv::extractChannel(mask_(used), coverage, 1);
      stamp(coverage, used.tl(), color);
    }
    SelectObject(dc_, old_font);
    DeleteObject(font);
  }

  // หัวลูกศร direction -1 ชี้ซ้าย 1 ชี้ขวา
  void chevron(const cv::Rect2f& area, float direction, const cv::Scalar& color) {
    const cv::Point2f center = (area.tl() + area.br()) / 2;
    const std::vector<cv::Point2f> corners = {{-2.5f * direction, -5}, {2.5f * direction, 0}, {-2.5f * direction, 5}};
    std::vector<cv::Point> points;
    for (const cv::Point2f& corner : corners) points.emplace_back((center + corner * scale_) * 16);
    cv::Mat1b coverage(layer_.size(), static_cast<uchar>(0));
    cv::polylines(coverage, points, false, 255, std::max(1, cvRound(2 * scale_)), cv::LINE_AA, 4);
    stamp(coverage, {}, color);
  }

  void dot(cv::Point2f center, float radius, const cv::Scalar& color) {
    cv::Mat1b coverage(layer_.size(), static_cast<uchar>(0));
    cv::circle(coverage, cv::Point(center * 16), cvRound(radius * 16), 255, cv::FILLED, cv::LINE_AA, 4);
    stamp(coverage, {}, color);
  }

  std::unique_ptr<GpuTexture> upload() const {
    auto texture = std::make_unique<GpuTexture>(GL_RGBA8, layer_.size(), 1);
    glTextureSubImage2D(texture->id(), 0, 0, 0, layer_.cols, layer_.rows, GL_BGRA, GL_UNSIGNED_BYTE, layer_.data);
    return texture;
  }

 private:
  HFONT make_font(Style style) const {
    const float size = style == Style::kTitle ? 22.0f : style == Style::kSmall ? 14.0f : style == Style::kHint ? 12.0f : 15.0f;
    const int weight = style == Style::kTitle || style == Style::kStrong ? FW_SEMIBOLD : FW_NORMAL;
    return CreateFontW(-cvRound(size * scale_), 0, 0, 0, weight, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                       OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY, DEFAULT_PITCH, L"Leelawadee UI");
  }

  void stamp(const cv::Mat& coverage, cv::Point at, const cv::Scalar& color) {
    const cv::Vec4i source(static_cast<int>(color[0]), static_cast<int>(color[1]), static_cast<int>(color[2]), 255);
    for (int y = 0; y < coverage.rows; ++y) {
      for (int x = 0; x < coverage.cols; ++x) {
        const int alpha = coverage.at<uchar>(y, x);
        if (alpha == 0) continue;
        cv::Vec4b& pixel = layer_.at<cv::Vec4b>(at.y + y, at.x + x);
        for (int c = 0; c < 4; ++c) pixel[c] = static_cast<uchar>((source[c] * alpha + pixel[c] * (255 - alpha)) / 255);
      }
    }
  }

  float scale_;
  cv::Mat layer_, mask_;
  HDC dc_ = nullptr;
  HBITMAP bitmap_ = nullptr;
  HGDIOBJ old_bitmap_ = nullptr;
};

cv::Scalar signal_color(Signal signal) {
  switch (signal) {
    case Signal::kGood: return {138, 214, 91};
    case Signal::kWait: return {78, 193, 242};
    case Signal::kBad: return {107, 122, 255};
    default: return kDim;
  }
}

}  // namespace

Panel::Panel() : program_(kVertex, kFragment) { glCreateVertexArrays(1, &array_); }

Panel::~Panel() { glDeleteVertexArrays(1, &array_); }

cv::Rect2f Panel::place(float x, float y, float width, float height) const {
  const auto at = [this](float value) { return std::round((kMargin + value) * scale_); };
  return {at(x), at(y), at(x + width) - at(x), at(y + height) - at(y)};
}

void Panel::layout(cv::Size window, float dpi_scale) {
  const float scale = std::min(dpi_scale, static_cast<float>(window.height) / (kHeight + 2 * kMargin));
  if (window == window_ && scale == scale_ && !widgets_.empty()) return;
  stale_ = stale_ || scale != scale_ || widgets_.empty();
  window_ = window;
  scale_ = scale;
  widgets_.clear();
  using Kind = Control::Kind;
  for (int i = 0; i < static_cast<int>(kPanelRows); ++i) {
    const float top = kRowsTop + static_cast<float>(i) * (kRow + kGap);
    widgets_.push_back({{Kind::kPrevious, i}, place(kPad + kLabel + kGap, top, kArrow, kRow)});
    widgets_.push_back({{Kind::kNext, i}, place(kWidth - kPad - kArrow, top, kArrow, kRow)});
  }
  const float third = (kInner - 2 * kGap) / 3, half = (kInner - kGap) / 2;
  for (int i = 0; i < 3; ++i) {
    widgets_.push_back({{Kind::kZoom, i}, place(kPad + static_cast<float>(i) * (third + kGap), kZoomTop, third, kRow)});
  }
  widgets_.push_back({{Kind::kCalibrate, 0}, place(kPad, kActionTop, half, kRow)});
  widgets_.push_back({{Kind::kRandom, 0}, place(kPad + half + kGap, kActionTop, half, kRow)});
  widgets_.push_back({{Kind::kSend, 0}, place(kPad, kSendTop, kInner, kRow)});
}

Control Panel::hit(cv::Point2f at) const {
  for (const Widget& widget : widgets_) {
    if (widget.area.contains(at)) return widget.control;
  }
  return {};
}

bool Panel::covers(cv::Point2f at) const { return place(0, 0, kWidth, kHeight).contains(at); }

float Panel::right() const { return (kMargin + kWidth) * scale_; }

void Panel::set_preview(const cv::Mat& bgr, const std::vector<cv::Point2f>& points) {
  stale_ = stale_ || has_preview_ == bgr.empty();
  has_preview_ = !bgr.empty();
  if (!has_preview_) return;
  const cv::Rect2f box = place(kPad, kPreviewTop, kInner, kPreviewHeight);
  const cv::Size size(cvRound(box.width), cvRound(box.height));
  const double fit = std::min(static_cast<double>(size.width) / bgr.cols, static_cast<double>(size.height) / bgr.rows);
  const cv::Size inside(std::clamp(cvRound(bgr.cols * fit), 1, size.width), std::clamp(cvRound(bgr.rows * fit), 1, size.height));
  cv::Mat small;
  cv::resize(bgr, small, inside, 0, 0, cv::INTER_AREA);
  cv::flip(small, small, 1);  // เหมือนกระจก ให้ตรงกับตัวละคร
  for (const cv::Point2f& p : points) {
    const cv::Point2d at(small.cols - 1 - p.x * fit, p.y * fit);
    cv::circle(small, cv::Point(at * 16), cvRound(1.1f * scale_ * 16), cv::Scalar(255, 214, 150), cv::FILLED, cv::LINE_AA, 4);
  }
  cv::Mat picture(size, CV_8UC3, cv::Scalar(20, 16, 14));
  small.copyTo(picture(cv::Rect((size.width - small.cols) / 2, (size.height - small.rows) / 2, small.cols, small.rows)));
  if (!preview_ || preview_->size() != size) preview_ = std::make_unique<GpuTexture>(GL_RGBA8, size, 1);
  glTextureSubImage2D(preview_->id(), 0, 0, 0, size.width, size.height, GL_BGR, GL_UNSIGNED_BYTE, picture.data);
}

void Panel::compose(const PanelContent& content) {
  const cv::Rect2f card = place(0, 0, kWidth, kHeight);
  Ink ink(cv::Size(cvRound(card.width), cvRound(card.height)), scale_);
  const auto local = [&](float x, float y, float width, float height) { return place(x, y, width, height) - card.tl(); };
  ink.text(L"ตัวละครของฉัน", Style::kTitle, local(kPad, kPad, kInner, 32), false, kText);
  const std::array<const wchar_t*, kPanelRows> labels = {L"หน้าตา", L"ทรงผม", L"สีผม", L"เสื้อผ้า", L"แว่นตา", L"ฉาก", L"อากาศ", L"สัตว์"};
  for (std::size_t i = 0; i < kPanelRows; ++i) {
    const float top = kRowsTop + static_cast<float>(i) * (kRow + kGap);
    const float value_left = kPad + kLabel + kGap + kArrow;
    ink.text(labels[i], Style::kBody, local(kPad, top, kLabel, kRow), false, kDim);
    ink.text(content.values[i], Style::kStrong, local(value_left, top, kWidth - kPad - kArrow - value_left, kRow), true, kText);
  }
  const std::array<const wchar_t*, 3> zooms = {L"ใบหน้า", L"ครึ่งตัว", L"เต็มตัว"};
  for (const Widget& widget : widgets_) {
    const cv::Rect2f area = widget.area - card.tl();
    switch (widget.control.kind) {
      case Control::Kind::kPrevious: ink.chevron(area, -1, kText); break;
      case Control::Kind::kNext: ink.chevron(area, 1, kText); break;
      case Control::Kind::kZoom: ink.text(zooms[static_cast<std::size_t>(widget.control.index)], Style::kStrong, area, true, kText); break;
      case Control::Kind::kCalibrate: ink.text(L"ตั้งหน้านิ่งใหม่", Style::kStrong, area, true, kText); break;
      case Control::Kind::kRandom: ink.text(L"สุ่มตัวละคร", Style::kStrong, area, true, kText); break;
      case Control::Kind::kSend: ink.text(content.sending ? L"กำลังส่งภาพ · กดเพื่อหยุด" : L"ส่งภาพเข้า Zoom", Style::kStrong, area, true, kText); break;
      case Control::Kind::kNone: break;
    }
  }
  if (!has_preview_) ink.text(content.preview_note, Style::kSmall, local(kPad, kPreviewTop, kInner, kPreviewHeight), true, kDim);
  const cv::Rect2f status = local(kPad, kStatusTop, kInner, kStatusHeight);
  ink.dot({status.x + 5 * scale_, status.y + status.height / 2}, 4 * scale_, signal_color(content.signal));
  ink.text(content.status, Style::kSmall, local(kPad + 16, kStatusTop, kInner - 16, kStatusHeight), false, kText);
  const std::array<const wchar_t*, 3> hints = {content.sending ? L"ใน Zoom เลือกกล้องชื่อ OBS Virtual Camera" : L"ลากเพื่อหมุน · ล้อเมาส์ซูม · ดับเบิลคลิกคืนมุม",
                                               L"1–8 เปลี่ยนแบบ · Z ซูม · V ส่งภาพ · Tab ซ่อนแผง",
                                               L"Space จำหน้านิ่ง · F11 เต็มจอ · Esc ออก"};
  for (std::size_t i = 0; i < hints.size(); ++i) {
    const float top = kHintTop + static_cast<float>(i) * kHintHeight;
    ink.text(hints[i], Style::kHint, local(kPad, top, kInner, kHintHeight), false, kDim);
  }
  text_ = ink.upload();
  shown_ = content;
  stale_ = false;
}

void Panel::begin(cv::Size window) const {
  glBindFramebuffer(GL_FRAMEBUFFER, 0);
  glViewport(0, 0, window.width, window.height);
  glDisable(GL_DEPTH_TEST);
  glEnable(GL_BLEND);
  glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
  program_.use();
  glUniform2f(program_.at("window"), static_cast<float>(window.width), static_cast<float>(window.height));
  glBindVertexArray(array_);
}

void Panel::fill(const cv::Rect2f& area, float radius, const cv::Vec4f& rgba) const {
  glUniform4f(program_.at("box"), area.x, area.y, area.width, area.height);
  glUniform4f(program_.at("color"), rgba[0], rgba[1], rgba[2], rgba[3]);
  glUniform1f(program_.at("radius"), radius);
  glUniform1i(program_.at("textured"), 0);
  glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
}

void Panel::paint(const GpuTexture& texture, const cv::Rect2f& area, float radius) const {
  texture.bind(0);
  glUniform4f(program_.at("box"), area.x, area.y, area.width, area.height);
  glUniform1f(program_.at("radius"), radius);
  glUniform1i(program_.at("textured"), 1);
  glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
}

void Panel::draw_buttons(const PanelContent& content, Control hover, Control pressed) const {
  for (const Widget& widget : widgets_) {
    const bool arrow = widget.control.kind == Control::Kind::kPrevious || widget.control.kind == Control::Kind::kNext;
    const bool chosen = (widget.control.kind == Control::Kind::kZoom && widget.control.index == content.zoom) ||
                        (widget.control.kind == Control::Kind::kSend && content.sending);
    const bool over = widget.control == hover, down = over && widget.control == pressed;
    if (arrow && !over) continue;  // ลูกศรมีพื้นเฉพาะตอนชี้หรือกด
    const cv::Vec4f color = down ? kAccentPressed : chosen ? (over ? kAccentHover : kAccent) : over ? kHover : kIdle;
    fill(widget.area, 8 * scale_, color);
  }
}

void Panel::draw(const PanelContent& content, Control hover, Control pressed) {
  if (stale_ || content != shown_) compose(content);
  begin(window_);
  const cv::Rect2f card = place(0, 0, kWidth, kHeight);
  fill(card, 16 * scale_, kCard);
  for (std::size_t i = 0; i < kPanelRows; ++i) {
    const float top = kRowsTop + static_cast<float>(i) * (kRow + kGap);
    fill(place(kPad + kLabel + kGap, top, kInner - kLabel - kGap, kRow), 8 * scale_, kRowBack);
  }
  draw_buttons(content, hover, pressed);
  const cv::Rect2f preview = place(kPad, kPreviewTop, kInner, kPreviewHeight);
  fill(preview, 8 * scale_, kRowBack);
  if (has_preview_) paint(*preview_, preview, 8 * scale_);
  paint(*text_, card, 0);
  glDisable(GL_BLEND);
}

void Panel::draw_message(cv::Size window, float dpi_scale, const std::wstring& text) {
  const cv::Size size(cvRound(480 * dpi_scale), cvRound(48 * dpi_scale));
  if (!message_ || message_->size() != size || text != message_text_) {
    Ink ink(size, dpi_scale);
    ink.text(text, Style::kTitle, cv::Rect2f(0, 0, static_cast<float>(size.width), static_cast<float>(size.height)), true, kText);
    message_ = ink.upload();
    message_text_ = text;
  }
  begin(window);
  fill(cv::Rect2f(0, 0, static_cast<float>(window.width), static_cast<float>(window.height)), 0, {kCard[0], kCard[1], kCard[2], 1});
  const cv::Point2f corner(std::round((window.width - size.width) / 2.0f), std::round((window.height - size.height) / 2.0f));
  paint(*message_, {corner.x, corner.y, static_cast<float>(size.width), static_cast<float>(size.height)}, 0);
  glDisable(GL_BLEND);
}

}  // namespace cloneface
