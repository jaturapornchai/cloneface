#include "live_face/virtual_camera.h"

#include <windows.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace cloneface {
namespace {

constexpr wchar_t kFilterKey[] = L"CLSID\\{A3FCE0F5-3493-419F-958A-ABA1250EC20B}\\InprocServer32";
constexpr wchar_t kChannelName[] = L"OBSVirtualCamVideo";
constexpr int kFps = 60;
constexpr std::size_t kSlots = 3;
constexpr std::size_t kSlotHeader = 32;  // เวลาของภาพอยู่ต้นช่อง

constexpr std::size_t align(std::size_t bytes) { return (bytes + 31) / 32 * 32; }

enum State : std::uint32_t { kReady = 2, kStopping = 3 };

// ต้องเรียงตรงกับที่กล้องเสมือนของ OBS อ่าน
struct Header {
  volatile LONG write_index, read_index, state;
  std::uint32_t offsets[kSlots];
  std::uint32_t type;
  std::uint32_t width, height;
  std::uint64_t interval;  // หน่วย 100 ns
  std::uint32_t reserved[8];
};
static_assert(offsetof(Header, interval) == 40 && sizeof(Header) == 80);

double now_seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

constexpr char kPackVertex[] = R"(#version 450
void main() { gl_Position = vec4(gl_VertexID == 1 ? 3 : -1, gl_VertexID == 2 ? 3 : -1, 0, 1); })";

// RGB เป็น NV12 แบบ BT.709 ช่วงจำกัด แถวแรกที่อ่านกลับคือแถวบนของภาพ ตามด้วยสีที่ย่อครึ่งหนึ่ง
constexpr char kPackFragment[] = R"(#version 450
layout(binding = 0) uniform sampler2D image;
layout(location = 0) out float value;
const vec3 kLuma = vec3(0.2126, 0.7152, 0.0722);
void main() {
  ivec2 size = textureSize(image, 0), at = ivec2(gl_FragCoord.xy);
  if (at.y < size.y) {
    value = (16 + 219 * dot(texelFetch(image, ivec2(at.x, size.y - 1 - at.y), 0).rgb, kLuma)) / 255;
    return;
  }
  ivec2 corner = ivec2(at.x / 2 * 2, size.y - 2 - 2 * (at.y - size.y));
  vec3 color = vec3(0);
  for (int i = 0; i < 4; ++i) color += texelFetch(image, corner + ivec2(i & 1, i >> 1), 0).rgb / 4;
  float luma = dot(color, kLuma);
  value = (128 + 224 * (at.x % 2 == 0 ? (color.b - luma) / 1.8556 : (color.r - luma) / 1.5748)) / 255;
})";

}  // namespace

class VirtualCamera::Channel {
 public:
  Channel() {
    const std::size_t bytes = frame_bytes();
    std::size_t total = align(sizeof(Header));
    std::array<std::uint32_t, kSlots> offsets{};
    for (std::uint32_t& offset : offsets) {
      offset = static_cast<std::uint32_t>(total);
      total += align(bytes + kSlotHeader);
    }
    mapping_ = create(static_cast<DWORD>(total));
    header_ = static_cast<Header*>(MapViewOfFile(mapping_, FILE_MAP_ALL_ACCESS, 0, 0, 0));
    if (header_ == nullptr) {
      CloseHandle(mapping_);
      throw std::runtime_error("เปิดกล้องเสมือนไม่ได้");
    }
    std::memcpy(header_->offsets, offsets.data(), sizeof(header_->offsets));
    header_->width = static_cast<std::uint32_t>(size().width);
    header_->height = static_cast<std::uint32_t>(size().height);
    header_->interval = 10'000'000 / kFps;
  }

  ~Channel() {
    InterlockedExchange(&header_->state, kStopping);
    UnmapViewOfFile(header_);
    CloseHandle(mapping_);
  }

  static std::size_t frame_bytes() { return static_cast<std::size_t>(size().area()) * 3 / 2; }

  void write(const void* frame) {
    const std::scoped_lock lock(mutex_);
    std::memcpy(begin(), frame, frame_bytes());
    finish();
  }

  // ส่งภาพล่าสุดซ้ำเมื่อไม่มีภาพใหม่ เช่น ระหว่างลากหน้าต่าง ไม่อย่างนั้นปลายทางจะขึ้นว่าไม่มีภาพ
  void repeat_if_stale() {
    const std::scoped_lock lock(mutex_);
    if (written_at_ == 0 || now_seconds() - written_at_ < 0.1) return;
    const std::uint8_t* last = slot(header_->write_index);
    std::memcpy(begin(), last, frame_bytes());
    finish();
  }

 private:
  static HANDLE create(DWORD bytes) {
    // ปลายทางอาจยังไม่ปล่อยหน่วยความจำของรอบก่อน
    for (int attempt = 0; attempt < 12; ++attempt) {
      const HANDLE mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, bytes, kChannelName);
      if (mapping == nullptr) throw std::runtime_error("เปิดกล้องเสมือนไม่ได้");
      if (GetLastError() != ERROR_ALREADY_EXISTS) return mapping;
      CloseHandle(mapping);
      Sleep(50);
    }
    throw std::runtime_error("กล้องเสมือนถูกใช้อยู่ ให้ปิดกล้องเสมือนใน OBS ก่อน");
  }

  std::uint8_t* slot(LONG index) const {
    return reinterpret_cast<std::uint8_t*>(header_) + header_->offsets[static_cast<std::size_t>(index) % kSlots] + kSlotHeader;
  }
  std::uint8_t* begin() const { return slot(header_->write_index + 1); }
  void finish() {
    written_at_ = now_seconds();
    const LONG index = header_->write_index + 1;
    const auto nanoseconds = static_cast<std::uint64_t>(written_at_ * 1e9);
    std::memcpy(slot(index) - kSlotHeader, &nanoseconds, sizeof(nanoseconds));
    InterlockedExchange(&header_->write_index, index);
    InterlockedExchange(&header_->read_index, index);
    InterlockedExchange(&header_->state, kReady);
  }

  HANDLE mapping_ = nullptr;
  Header* header_ = nullptr;
  std::mutex mutex_;
  double written_at_ = 0;
};

bool VirtualCamera::installed() {
  HKEY key = nullptr;
  if (RegOpenKeyExW(HKEY_CLASSES_ROOT, kFilterKey, 0, KEY_READ, &key) != ERROR_SUCCESS) return false;
  RegCloseKey(key);
  return true;
}

VirtualCamera::VirtualCamera()
    : channel_(std::make_unique<Channel>()),
      color_(GL_RGBA8, size(), 1),
      packed_(GL_R8, {size().width, size().height * 3 / 2}, 1),
      canvas_({&color_}),
      packer_({&packed_}),
      pack_(kPackVertex, kPackFragment) {
  glCreateVertexArrays(1, &empty_array_);
  glCreateBuffers(1, &buffer_);
  glNamedBufferStorage(buffer_, static_cast<GLsizeiptr>(Channel::frame_bytes()), nullptr, GL_MAP_READ_BIT);
  thread_ = std::jthread([this](std::stop_token stop) { keep_alive(stop); });
}

VirtualCamera::~VirtualCamera() {
  if (fence_ != nullptr) glDeleteSync(fence_);
  glDeleteBuffers(1, &buffer_);
  glDeleteVertexArrays(1, &empty_array_);
}

void VirtualCamera::keep_alive(std::stop_token stop) {
  while (!stop.stop_requested()) {
    Sleep(1000 / kFps);
    channel_->repeat_if_stale();
  }
}

void VirtualCamera::send(double now) {
  next_ = now - next_ > 0.1 ? now + 1.0 / kFps : next_ + 1.0 / kFps;
  packer_.bind();
  glDisable(GL_DEPTH_TEST);
  glDisable(GL_BLEND);
  pack_.use();
  color_.bind(0);
  glBindVertexArray(empty_array_);
  glDrawArrays(GL_TRIANGLES, 0, 3);
  glBindBuffer(GL_PIXEL_PACK_BUFFER, buffer_);
  glReadPixels(0, 0, packed_.size().width, packed_.size().height, GL_RED, GL_UNSIGNED_BYTE, nullptr);
  glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
  glBindVertexArray(0);
  glBindFramebuffer(GL_FRAMEBUFFER, 0);
  fence_ = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
  glFlush();
}

void VirtualCamera::pump() {
  if (fence_ == nullptr) return;
  const GLenum state = glClientWaitSync(fence_, 0, 0);
  if (state != GL_ALREADY_SIGNALED && state != GL_CONDITION_SATISFIED) return;
  glDeleteSync(fence_);
  fence_ = nullptr;
  const auto bytes = static_cast<GLsizeiptr>(Channel::frame_bytes());
  if (const void* frame = glMapNamedBufferRange(buffer_, 0, bytes, GL_MAP_READ_BIT)) {
    channel_->write(frame);
    glUnmapNamedBuffer(buffer_);
  }
}

}  // namespace cloneface
