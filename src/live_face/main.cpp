// ตัวละครในเกมที่ขยับสีหน้าตามกล้อง เหมือนมองกระจก
// ใช้: live_face [--still | --video ไฟล์หรือโฟลเดอร์รูป] [--check ภาพ.png [วินาที]]
//   --still  ไม่ใช้กล้อง
//   --video  ใช้วิดีโอหรือโฟลเดอร์รูปแทนกล้อง
//   --check  เปิดหน้าต่างจริง วัดความเร็ว บันทึกภาพหน้าต่าง (ไม่มีภาพจากกล้อง) แล้วปิด
// ภาพจากกล้องอยู่ในหน่วยความจำเท่านั้น ไม่บันทึกลงดิสก์และไม่ส่งออกไปไหน
#include <windows.h>

#include <glad/glad.h>

#include <GLFW/glfw3.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "capture/cameras.h"
#include "core/paths.h"
#include "live_face/face_tracker.h"
#include "live_face/panel.h"
#include "live_face/performer.h"
#include "live_face/stage.h"

// โปรแกรมแบบหน้าต่าง ดับเบิลคลิกแล้วไม่มีจอดำ
#pragma comment(linker, "/SUBSYSTEM:WINDOWS /ENTRY:mainCRTStartup")

namespace cloneface {
namespace {

namespace fs = std::filesystem;

constexpr char kTitle[] = "ตัวละครของฉัน";
const cv::Size kWindowSize(1600, 950);  // ที่จอ 100%
const cv::Size kCameraSize(1280, 720);  // พอสำหรับจับหน้า และได้ 30 ภาพ/วินาที
constexpr int kPreviewWidth = 640;
constexpr std::size_t kPointStep = 5;  // วาดจุดบนหน้าเว้นช่วง ไม่ให้บังหน้า
constexpr float kPi = 3.14159265f;
constexpr std::array<float, 3> kZoomSteps = {0.0f, 0.45f, 1.0f};  // ใบหน้า ครึ่งตัว เต็มตัว
constexpr float kFullBody = 0.85f;  // ซูมไกลกว่านี้หมุนได้รอบตัว

double now_seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Arguments {
  std::string video;
  bool still = false;
  std::string check;  // ไฟล์ภาพของโหมดตรวจ ว่างคือใช้งานปกติ
  double seconds = 6;
};

Arguments parse(int argc, char** argv) {
  Arguments result;
  for (int i = 1; i < argc; ++i) {
    const std::string name = argv[i];
    if (name == "--still") {
      result.still = true;
    } else if (name == "--video" && i + 1 < argc) {
      result.video = argv[++i];
    } else if (name == "--check" && i + 1 < argc) {
      result.check = argv[++i];
      if (i + 1 < argc && argv[i + 1][0] != '-') result.seconds = std::stod(argv[++i]);
    } else {
      throw std::invalid_argument("ใช้: live_face [--still | --video ไฟล์] [--check ภาพ.png [วินาที]]");
    }
  }
  return result;
}

// ---------- กล้อง ----------

// ภาพจากกล้อง วิดีโอ หรือโฟลเดอร์รูป
class Source {
 public:
  explicit Source(std::string path) : path_(std::move(path)) {
    if (path_.empty() || !fs::is_directory(path_)) return;
    for (const fs::directory_entry& entry : fs::directory_iterator(path_)) {
      const std::string extension = entry.path().extension().string();
      if (extension == ".jpg" || extension == ".png") images_.push_back(entry.path().string());
    }
    std::sort(images_.begin(), images_.end());
    if (images_.empty()) throw std::runtime_error("โฟลเดอร์นี้ไม่มีรูป .jpg หรือ .png: " + path_);
  }

  // false เมื่อไม่มีภาพ ครั้งถัดไปจะเปิดใหม่
  bool read(cv::Mat& frame) {
    if (!images_.empty()) {
      pace();
      frame = cv::imread(images_[next_++ % images_.size()]);
      return !frame.empty();
    }
    if (!path_.empty()) pace();
    if (capture_.isOpened() && capture_.read(frame) && !frame.empty()) return true;
    // เปิดใหม่ ทั้งกล้องที่หลุดและวิดีโอที่จบแล้ว (MSMF ย้อนกลับต้นไฟล์ไม่ได้)
    open();
    return capture_.isOpened() && capture_.read(frame) && !frame.empty();
  }

 private:
  void open() {
    capture_.release();
    if (!path_.empty()) {
      capture_.open(path_, cv::CAP_MSMF);
      const double fps = capture_.get(cv::CAP_PROP_FPS);
      if (fps > 1) interval_ = 1 / fps;
      return;
    }
    // เลือกแบบเดียวกับ capture_photos คือกล้อง USB ตัวแรก ไม่ใช่กล้องเสมือน
    const std::vector<CameraDevice> cameras = list_cameras();
    if (cameras.empty()) return;
    const auto usb = std::find_if(cameras.begin(), cameras.end(), [](const auto& camera) { return camera.is_usb; });
    capture_.open(usb == cameras.end() ? 0 : static_cast<int>(usb - cameras.begin()), cv::CAP_MSMF);
    capture_.set(cv::CAP_PROP_FRAME_WIDTH, kCameraSize.width);
    capture_.set(cv::CAP_PROP_FRAME_HEIGHT, kCameraSize.height);
    capture_.set(cv::CAP_PROP_FPS, 30);
  }

  // ไฟล์อ่านได้เร็วเกินจริง จึงหน่วงให้เท่ากล้อง
  void pace() {
    std::this_thread::sleep_until(due_);
    due_ = std::max(due_, std::chrono::steady_clock::now()) +
           std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(interval_));
  }

  std::string path_;
  cv::VideoCapture capture_;
  std::vector<std::string> images_;
  std::size_t next_ = 0;
  double interval_ = 1.0 / 30;
  std::chrono::steady_clock::time_point due_{};
};

// ผลจากภาพหนึ่งภาพ
struct Sighting {
  std::optional<FaceObservation> face;
  cv::Mat preview;  // ว่างเมื่อกล้องไม่ส่งภาพ
  std::vector<cv::Point2f> points;  // จุดบน preview
  cv::Size size;                    // ขนาดภาพจริง
  double seconds = 0;               // เวลาที่ได้ภาพ
  double track_ms = 0;
};

// เปิดกล้องและจับหน้าบน thread แยก หน้าต่างจึงไม่ต้องรอกล้อง
class CameraFeed {
 public:
  CameraFeed(std::string model, std::string video)
      : thread_([this, model = std::move(model), video = std::move(video)](std::stop_token stop) { run(stop, model, video); }) {}

  std::vector<Sighting> take() {
    const std::scoped_lock lock(mutex_);
    std::vector<Sighting> result(std::make_move_iterator(queue_.begin()), std::make_move_iterator(queue_.end()));
    queue_.clear();
    return result;
  }

  void check() {
    const std::scoped_lock lock(mutex_);
    if (failure_) std::rethrow_exception(failure_);
  }

 private:
  void run(std::stop_token stop, const std::string& model, const std::string& video) try {
    FaceTracker tracker(model);
    Source source(video);
    cv::Mat frame;
    while (!stop.stop_requested()) {
      bool received = false;
      try {
        received = source.read(frame);
      } catch (const std::exception&) {  // กล้องหลุดกลางคัน รอบหน้าเปิดใหม่
      }
      Sighting sighting;
      sighting.seconds = now_seconds();
      if (received) {
        look(tracker, frame, sighting);
      } else {
        tracker.reset();
      }
      push(std::move(sighting));
      for (int i = 0; !received && i < 10 && !stop.stop_requested(); ++i) Sleep(100);
    }
  } catch (...) {
    const std::scoped_lock lock(mutex_);
    failure_ = std::current_exception();
  }

  static void look(FaceTracker& tracker, const cv::Mat& frame, Sighting& sighting) {
    const double before = now_seconds();
    sighting.face = tracker.track(frame);
    sighting.track_ms = 1000 * (now_seconds() - before);
    sighting.size = frame.size();
    const double scale = std::min(1.0, static_cast<double>(kPreviewWidth) / frame.cols);
    cv::resize(frame, sighting.preview, {}, scale, scale, cv::INTER_AREA);
    if (!sighting.face) return;
    for (std::size_t i = 0; i < sighting.face->points.size(); i += kPointStep) {
      const cv::Point3f& p = sighting.face->points[i];
      sighting.points.emplace_back(static_cast<float>(p.x * scale), static_cast<float>(p.y * scale));
    }
  }

  void push(Sighting sighting) {
    const std::scoped_lock lock(mutex_);
    queue_.push_back(std::move(sighting));
    if (queue_.size() > 8) queue_.pop_front();  // หน้าต่างถูกย่อหรือกำลังโหลด ทิ้งภาพเก่า
  }

  std::mutex mutex_;
  std::deque<Sighting> queue_;
  std::exception_ptr failure_;
  std::jthread thread_;  // อยู่ท้ายสุด จึงหยุดก่อนของที่มันใช้ถูกทำลาย
};

// ---------- หน้า ผม เสื้อผ้า ----------

struct Choice {
  std::size_t face = 0, hair = 0, outfit = 0;
  bool operator==(const Choice&) const = default;
};

struct Look {
  std::shared_ptr<const Face> face;
  std::shared_ptr<const Hair> hair;
  std::shared_ptr<const Outfit> outfit;
};

// สร้างบน thread แยก เก็บที่สร้างแล้ว และสร้างที่เหลือรอไว้ การสลับจึงไม่ทำให้ภาพสะดุด
class Wardrobe {
 public:
  explicit Wardrobe(const fs::path& root)
      : root_(root),
        photo_(root / "head" / "head.glb"),
        faces_(FaceBuilder::count() + (fs::exists(photo_) ? 1 : 0)),
        hairs_(faces_.size() * hair_count()),
        outfits_(outfit_count()),
        thread_([this](std::stop_token stop) { run(stop); }) {}

  std::size_t faces() const { return faces_.size(); }

  // ให้สร้างชุดนี้ก่อน
  void want(const Choice& choice) {
    {
      const std::scoped_lock lock(mutex_);
      wanted_ = choice;
    }
    SetThreadPriority(thread_.native_handle(), THREAD_PRIORITY_NORMAL);
    changed_.notify_one();
  }

  std::optional<Look> find(const Choice& choice) const {
    const std::scoped_lock lock(mutex_);
    Look look{faces_[choice.face], hairs_[choice.face * hair_count() + choice.hair], outfits_[choice.outfit]};
    if (!look.face || !look.hair || !look.outfit) return {};
    return look;
  }

  // ชื่อว่างเมื่อยังสร้างไม่เสร็จ
  std::wstring face_name(std::size_t index) const {
    const std::scoped_lock lock(mutex_);
    return faces_[index] ? faces_[index]->name : std::wstring();
  }
  std::wstring hair_name(std::size_t index) const {
    const std::scoped_lock lock(mutex_);
    for (std::size_t i = index; i < hairs_.size(); i += hair_count()) {
      if (hairs_[i]) return hairs_[i]->name;
    }
    return {};
  }
  std::wstring outfit_name(std::size_t index) const {
    const std::scoped_lock lock(mutex_);
    return outfits_[index] ? outfits_[index]->name : std::wstring();
  }

  void check() const {
    const std::scoped_lock lock(mutex_);
    if (failure_) std::rethrow_exception(failure_);
  }

 private:
  struct Job {
    enum class Part { kFace, kHair, kOutfit } part;
    std::size_t index;  // ของผมคือ หน้า * จำนวนทรง + ทรง
    bool urgent;
  };

  // ชิ้นที่ต้องสร้างต่อไป เรียกขณะถือ lock
  std::optional<Job> next() const {
    using Part = Job::Part;
    const std::size_t hair = wanted_.face * hair_count() + wanted_.hair;
    if (!faces_[wanted_.face]) return Job{Part::kFace, wanted_.face, true};
    if (!hairs_[hair]) return Job{Part::kHair, hair, true};
    if (!outfits_[wanted_.outfit]) return Job{Part::kOutfit, wanted_.outfit, true};
    for (std::size_t i = 0; i < faces_.size(); ++i) {
      if (!faces_[i]) return Job{Part::kFace, i, false};
    }
    for (std::size_t i = 0; i < outfits_.size(); ++i) {
      if (!outfits_[i]) return Job{Part::kOutfit, i, false};
    }
    for (std::size_t i = 0; i < hair_count(); ++i) {  // ผมของหน้าที่ใช้อยู่ก่อน
      if (!hairs_[wanted_.face * hair_count() + i]) return Job{Part::kHair, wanted_.face * hair_count() + i, false};
    }
    for (std::size_t i = 0; i < hairs_.size(); ++i) {
      if (!hairs_[i]) return Job{Part::kHair, i, false};
    }
    return {};
  }

  void run(std::stop_token stop) try {
    const GnmModel model((root_ / "models/gnm/gnm_head.npz").string());
    const GnmModel expressions((root_ / "models/gnm/gnm_openxr_head.npz").string());
    const FaceBuilder builder(model, expressions);
    while (!stop.stop_requested()) {
      std::optional<Job> job;
      {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, stop, [&] { return (job = next()).has_value(); });
        if (stop.stop_requested()) return;
        SetThreadPriority(GetCurrentThread(), job->urgent ? THREAD_PRIORITY_NORMAL : THREAD_PRIORITY_LOWEST);
      }
      build(builder, *job);
    }
  } catch (...) {
    const std::scoped_lock lock(mutex_);
    failure_ = std::current_exception();
  }

  void build(const FaceBuilder& builder, const Job& job) {
    if (job.part == Job::Part::kFace) {
      auto face = std::make_shared<const Face>(job.index < FaceBuilder::count() ? builder.build(job.index)
                                                                               : load_photo_face(photo_, L"จากรูปของฉัน"));
      // สีหน้าส่งตามลำดับช่อง ทุกหัวจึงต้องมีช่องเดียวกัน
      if (!channels_.empty() && face->expression_names != channels_) {
        throw std::runtime_error("ช่องสีหน้าของหัวจากรูปไม่ตรงกับหัวอื่น ให้สร้างหัวใหม่ด้วย create_head.ps1");
      }
      channels_ = face->expression_names;
      const std::scoped_lock lock(mutex_);
      faces_[job.index] = std::move(face);
    } else if (job.part == Job::Part::kHair) {
      std::shared_ptr<const Face> face;
      {
        const std::scoped_lock lock(mutex_);
        face = faces_[job.index / hair_count()];
      }
      if (!face) {  // ผมงอกจากหนังศีรษะ ต้องมีหน้าก่อน
        build(builder, {Job::Part::kFace, job.index / hair_count(), job.urgent});
        return;
      }
      auto hair = std::make_shared<const Hair>(build_hair(job.index % hair_count(), *face));
      const std::scoped_lock lock(mutex_);
      hairs_[job.index] = std::move(hair);
    } else {
      auto outfit = std::make_shared<const Outfit>(build_outfit(job.index));
      const std::scoped_lock lock(mutex_);
      outfits_[job.index] = std::move(outfit);
    }
  }

  const fs::path root_, photo_;
  mutable std::mutex mutex_;
  std::condition_variable_any changed_;
  std::vector<std::shared_ptr<const Face>> faces_;
  std::vector<std::shared_ptr<const Hair>> hairs_;
  std::vector<std::shared_ptr<const Outfit>> outfits_;
  std::vector<std::string> channels_;  // ใช้เฉพาะใน thread ที่สร้าง
  Choice wanted_;
  std::exception_ptr failure_;
  std::jthread thread_;
};

// ---------- มุมมอง ----------

// มุมมองที่เมาส์และปุ่มควบคุม ภาพไล่ตามค่าเป้าหมายให้ลื่น
class Orbit {
 public:
  void wheel(float steps) { set_zoom(zoom_ - 0.1f * steps); }
  void set_zoom(float zoom) {
    zoom_ = std::clamp(zoom, 0.0f, 1.0f);
    limit();
  }
  void cycle_zoom() {
    const auto next = std::find_if(kZoomSteps.begin(), kZoomSteps.end(), [this](float step) { return step > zoom_ + 0.04f; });
    set_zoom(next == kZoomSteps.end() ? kZoomSteps.front() : *next);
  }
  int zoom_step() const {
    for (std::size_t i = 0; i < kZoomSteps.size(); ++i) {
      if (std::abs(zoom_ - kZoomSteps[i]) < 0.04f) return static_cast<int>(i);
    }
    return -1;
  }
  // ระยะลากเป็นสัดส่วนของความสูงหน้าต่าง ภาพหมุนตามนิ้ว
  void drag(float dx, float dy) {
    yaw_ += dx * kPi;
    pitch_ = std::clamp(pitch_ + dy * kPi / 2, -8 * kPi / 180, 40 * kPi / 180);
    limit();
  }
  void reset() {
    limit();
    const float turns = std::round(view_.yaw / (2 * kPi)) * 2 * kPi;
    view_.yaw -= turns;  // กลับทางที่ใกล้กว่า
    zoom_ = yaw_ = pitch_ = 0;
  }

  StageView advance(float dt, float shift) {
    const float ease = 1 - std::exp(-14 * dt);
    const auto follow = [ease](float& value, float goal) {
      value += (goal - value) * ease;
      if (std::abs(goal - value) < 1e-4f) value = goal;  // หยุดนิ่งสนิท ฉากจึงเฉลี่ยภาพจนเรียบได้
    };
    follow(view_.zoom, zoom_);
    follow(view_.yaw, yaw_);
    follow(view_.pitch, pitch_);
    follow(view_.shift, shift);
    return view_;
  }

 private:
  // ใกล้หน้าหันได้ไม่เกิน 70 องศา เห็นด้านหลังเฉพาะตอนเต็มตัว
  void limit() {
    if (zoom_ > kFullBody) return;
    const float turns = std::round(yaw_ / (2 * kPi)) * 2 * kPi;
    yaw_ -= turns;
    view_.yaw -= turns;
    yaw_ = std::clamp(yaw_, -70 * kPi / 180, 70 * kPi / 180);
  }

  float zoom_ = 0, yaw_ = 0, pitch_ = 0;
  StageView view_;
};

// ---------- ตัวเลขของโหมดตรวจ ----------

struct Report {
  std::vector<double> frame_ms, latency_ms, track_ms;
  int camera_frames = 0, faces = 0;
};

double mean(const std::vector<double>& values) {
  return values.empty() ? 0 : std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
}

void print(Report report) {
  std::sort(report.frame_ms.rbegin(), report.frame_ms.rend());
  const std::size_t worst = std::max<std::size_t>(1, report.frame_ms.size() / 100);
  const std::vector<double> slow(report.frame_ms.begin(), report.frame_ms.begin() + std::min(worst, report.frame_ms.size()));
  const double seconds = mean(report.frame_ms) * static_cast<double>(report.frame_ms.size()) / 1000;
  if (seconds <= 0) return;
  std::cout << std::format("วาด {:.1f} ภาพ/วินาที (ต่ำสุด 1% = {:.1f}, ช้าสุด {:.0f} ms)\n",
                           1000 / mean(report.frame_ms), 1000 / mean(slow), report.frame_ms.front());
  if (report.camera_frames == 0) {
    std::cout << "กล้อง: ไม่ได้ใช้หรือไม่มีภาพ\n";
    return;
  }
  std::cout << std::format("กล้อง {:.1f} ภาพ/วินาที, จับหน้า {:.1f} ms, กล้องถึงจอ {:.1f} ms, เห็นหน้า {:.0f}% ({}/{})\n",
                           report.camera_frames / seconds, mean(report.track_ms), mean(report.latency_ms),
                           100.0 * report.faces / report.camera_frames, report.faces,
                           report.camera_frames);
}

// ---------- หน้าต่าง ----------

// ขนาดเริ่มต้นตามสเกลจอ ไม่เกินพื้นที่ว่าง อยู่กลางจอ
cv::Rect window_place() {
  if (!glfwInit()) throw std::runtime_error("เริ่ม GLFW ไม่ได้");
  GLFWmonitor* monitor = glfwGetPrimaryMonitor();
  if (monitor == nullptr) throw std::runtime_error("ไม่พบจอภาพ");
  int x = 0, y = 0, width = 0, height = 0;
  glfwGetMonitorWorkarea(monitor, &x, &y, &width, &height);
  float scale = 1;
  glfwGetMonitorContentScale(monitor, &scale, nullptr);
  const int title = cvRound(32 * scale);
  const cv::Size size(std::min(cvRound(kWindowSize.width * scale), width),
                      std::min(cvRound(kWindowSize.height * scale), height - title));
  return {x + (width - size.width) / 2, y + title + (height - title - size.height) / 2, size.width, size.height};
}

// จอที่หน้าต่างอยู่มากที่สุด
GLFWmonitor* monitor_under(const cv::Rect& window) {
  int count = 0;
  GLFWmonitor** monitors = glfwGetMonitors(&count);
  GLFWmonitor* best = glfwGetPrimaryMonitor();
  int shared = 0;
  for (int i = 0; i < count; ++i) {
    int x = 0, y = 0;
    glfwGetMonitorPos(monitors[i], &x, &y);
    const GLFWvidmode* mode = glfwGetVideoMode(monitors[i]);
    const int area = (window & cv::Rect(x, y, mode->width, mode->height)).area();
    if (area > shared) {
      shared = area;
      best = monitors[i];
    }
  }
  return best;
}

enum Row { kFaceRow, kHairRow, kColorRow, kOutfitRow, kSceneRow };

class App {
 public:
  App(const Arguments& arguments, const fs::path& root, const cv::Rect& place)
      : arguments_(arguments), gpu_(kTitle, place.size(), place.tl()), wardrobe_(root) {
    GLFWwindow* window = gpu_.window();
    glfwSwapInterval(1);
    glfwSetWindowSizeLimits(window, 640, 480, GLFW_DONT_CARE, GLFW_DONT_CARE);
    hand_ = glfwCreateStandardCursor(GLFW_POINTING_HAND_CURSOR);
    listen_to(window);
    if (!arguments.still) {
      camera_ = std::make_unique<CameraFeed>((root / "models/mediapipe/face_landmarker.task").string(), arguments.video);
    }
  }

  int run() {
    started_ = now_seconds();
    if (!load()) return arguments_.check.empty() ? 0 : 1;  // ปิดก่อนพร้อม โหมดตรวจถือว่าไม่ผ่าน
    const double first_image = now_seconds() - started_;
    const bool checking = !arguments_.check.empty();
    GLFWwindow* window = gpu_.window();
    double before = now_seconds();
    while (!glfwWindowShouldClose(window)) {
      glfwPollEvents();
      wardrobe_.check();
      if (camera_) camera_->check();
      const cv::Size size = framebuffer();
      if (size.empty()) {  // ย่อหน้าต่างอยู่
        glfwWaitEventsTimeout(0.05);
        continue;
      }
      const double now = now_seconds();
      const bool done = measured_from_ > 0 && now - measured_from_ >= arguments_.seconds;
      blank_preview_ = done;  // ภาพบันทึกต้องไม่มีภาพจากกล้อง
      frame(size, now, static_cast<float>(std::min(0.1, now - before)));
      before = now;
      if (done) {
        save(size);
        break;
      }
      glfwSwapBuffers(window);
      if (checking) measure();
    }
    glfwHideWindow(window);  // ปิดให้เห็นทันที ระหว่างรอ thread อื่นจบ
    if (!checking) return 0;
    std::cout << std::format("{} หน้าต่าง {}x{}, ภาพแรกใน {:.1f} วินาที\n", gpu_.name(), framebuffer().width,
                             framebuffer().height, first_image);
    print(report_);
    return saved_ ? 0 : 1;
  }

 private:
  cv::Size framebuffer() const {
    cv::Size size;
    glfwGetFramebufferSize(gpu_.window(), &size.width, &size.height);
    return size;
  }

  float dpi_scale() const {
    float scale = 1;
    glfwGetWindowContentScale(gpu_.window(), &scale, nullptr);
    return scale;
  }

  void show_loading() {
    const cv::Size size = framebuffer();
    if (size.empty()) return;
    panel_.draw_message(size, dpi_scale(), L"กำลังสร้างตัวละคร…");
    glfwSwapBuffers(gpu_.window());
  }

  // หน้าจอรอจนชุดแรกพร้อม คืน false ถ้าผู้ใช้ปิดหน้าต่างก่อน
  bool load() {
    glfwPollEvents();
    show_loading();
    stage_ = std::make_unique<Stage>();
    // คอมไพล์ทุกฉากไว้ก่อน สลับฉากครั้งแรกจึงไม่ต้องรอ (จบที่ฉากแรก)
    for (std::size_t i = SceneRenderer::count(); i-- > 0;) stage_->set_scene(i);
    while (!shown_) {
      glfwPollEvents();
      if (glfwWindowShouldClose(gpu_.window())) return false;
      wardrobe_.check();
      dress();
      show_loading();
    }
    warm_up();
    return true;
  }

  // วาดแบบเต็มตัวหนึ่งครั้งโดยไม่ขึ้นจอ ซูมออกครั้งแรกจึงไม่สะดุดเพราะการ์ดจอเพิ่งเตรียม shader
  void warm_up() {
    const cv::Size size = framebuffer();
    if (size.empty()) return;
    StageView full;
    full.zoom = 1;
    stage_->draw(ActorPose{}, full, 0, size);
  }

  Choice choice() const { return {chosen_[kFaceRow], chosen_[kHairRow], chosen_[kOutfitRow]}; }

  // ส่งสิ่งที่เลือกเข้าฉาก ถ้ายังสร้างไม่เสร็จก็ใช้ชุดเดิมไปก่อน
  void dress() {
    stage_->set_hair_color(hair_colors()[chosen_[kColorRow]].bgr);
    if (scene_ != chosen_[kSceneRow]) {
      scene_ = chosen_[kSceneRow];
      stage_->set_scene(scene_);
    }
    const Choice wanted = choice();
    if (shown_ == wanted) return;
    const std::optional<Look> look = wardrobe_.find(wanted);
    if (!look) return;
    const bool new_face = !shown_ || shown_->face != wanted.face;
    if (new_face) stage_->set_face(*look->face);
    if (new_face || shown_->hair != wanted.hair) stage_->set_hair(*look->hair);
    if (!shown_ || shown_->outfit != wanted.outfit) stage_->set_outfit(*look->outfit);
    if (!performer_) performer_ = std::make_unique<Performer>(look->face->expression_names);
    shown_ = wanted;
  }

  // รับผลจากกล้องทั้งหมดที่มาใหม่
  void hear() {
    if (!camera_) return;
    std::vector<Sighting> sightings = camera_->take();
    for (const Sighting& sighting : sightings) {
      const bool lost = sighting.preview.empty();
      if (!lost) image_size_ = sighting.size;
      if (!lost || has_frame_) performer_->observe(sighting.face, image_size_, sighting.seconds);
      has_frame_ = !lost;
      heard_at_ = sighting.seconds;
      if (sighting.face) face_at_ = sighting.seconds;
      if (!lost) count_frame(sighting);
    }
    if (blank_preview_) {
      panel_.set_preview({}, {});
    } else if (!sightings.empty()) {
      panel_.set_preview(sightings.back().preview, sightings.back().points);
    }
  }

  void count_frame(const Sighting& sighting) {
    if (rate_since_ == 0) rate_since_ = sighting.seconds;
    if (sighting.seconds - rate_since_ >= 1) {
      rate_ = cvRound(rate_count_ / (sighting.seconds - rate_since_));
      rate_since_ = sighting.seconds;
      rate_count_ = 0;
    }
    ++rate_count_;
    if (measured_from_ == 0) return;
    ++report_.camera_frames;
    report_.faces += sighting.face ? 1 : 0;
    report_.track_ms.push_back(sighting.track_ms);
    fresh_.push_back(sighting.seconds);
  }

  void frame(cv::Size size, double now, float dt) {
    dress();
    panel_.layout(size, dpi_scale());
    hear();
    const float shift = hidden_ ? 0 : panel_.right() / static_cast<float>(size.width);
    stage_->draw(performer_->pose(now), orbit_.advance(dt, shift), 0, size);
    if (!hidden_) panel_.draw(content(now), panel_.hit(mouse_), pressed_);
  }

  PanelContent content(double now) const {
    PanelContent result;
    result.values = {wardrobe_.face_name(chosen_[kFaceRow]), wardrobe_.hair_name(chosen_[kHairRow]),
                     hair_colors()[chosen_[kColorRow]].name, wardrobe_.outfit_name(chosen_[kOutfitRow]),
                     SceneRenderer::name(chosen_[kSceneRow])};
    for (std::wstring& value : result.values) {
      if (value.empty()) value = L"กำลังเตรียม…";
    }
    result.zoom = orbit_.zoom_step();
    std::tie(result.status, result.signal) = status(now);
    result.preview_note = blank_preview_ ? L"ซ่อนภาพกล้องในภาพบันทึก" : camera_ ? L"ยังไม่มีภาพจากกล้อง" : L"ไม่ใช้กล้อง";
    return result;
  }

  std::pair<std::wstring, Signal> status(double now) const {
    if (!camera_) return {L"โหมดภาพนิ่ง ไม่ใช้กล้อง", Signal::kOff};
    if (heard_at_ == 0) return {L"กำลังเปิดกล้อง…", Signal::kWait};
    if (!has_frame_ || now - heard_at_ > 1.5) return {L"ไม่มีภาพจากกล้อง กำลังลองใหม่", Signal::kBad};
    if (now - face_at_ > 0.5) return {L"ไม่เห็นหน้า ขยับเข้ามาในกล้อง", Signal::kBad};
    if (performer_->calibrating()) return {L"มองตัวละครตรงๆ ทำหน้าเฉยๆ สักครู่", Signal::kWait};
    if (rate_ == 0) return {L"กำลังจับหน้า", Signal::kGood};
    return {std::format(L"กำลังจับหน้า {} ภาพ/วินาที", rate_), Signal::kGood};
  }

  // เริ่มจับเวลาเมื่อกล้องส่งภาพแล้ว (หรือรอเกิน 12 วินาที)
  void measure() {
    const double now = now_seconds();
    if (measured_from_ == 0) {
      if (!camera_ || has_frame_ || now - started_ > 12) measured_from_ = swapped_at_ = now;
      return;
    }
    report_.frame_ms.push_back(1000 * (now - swapped_at_));
    swapped_at_ = now;
    for (const double captured : fresh_) report_.latency_ms.push_back(1000 * (now - captured));
    fresh_.clear();
  }

  void save(cv::Size size) {
    cv::Mat image(size, CV_8UC3);
    glReadPixels(0, 0, size.width, size.height, GL_BGR, GL_UNSIGNED_BYTE, image.data);
    cv::flip(image, image, 0);
    if (!cv::imwrite(arguments_.check, image)) throw std::runtime_error("บันทึกภาพไม่ได้: " + arguments_.check);
    saved_ = true;
  }

  // ---------- เมาส์และปุ่ม ----------

  void step(std::size_t row, int direction) {
    const std::array<std::size_t, kPanelRows> counts = {wardrobe_.faces(), hair_count(), hair_colors().size(),
                                                        outfit_count(), SceneRenderer::count()};
    chosen_[row] = (chosen_[row] + counts[row] + static_cast<std::size_t>(direction)) % counts[row];
    wardrobe_.want(choice());
  }

  void shuffle() {
    const auto pick = [this](std::size_t count) { return std::uniform_int_distribution<std::size_t>(0, count - 1)(random_); };
    chosen_[kFaceRow] = pick(wardrobe_.faces());
    chosen_[kHairRow] = pick(hair_count());
    chosen_[kColorRow] = pick(hair_colors().size());
    chosen_[kOutfitRow] = pick(outfit_count());
    wardrobe_.want(choice());
  }

  void calibrate() {
    if (performer_) performer_->calibrate();
  }

  void act(Control control) {
    switch (control.kind) {
      case Control::Kind::kPrevious: step(static_cast<std::size_t>(control.index), -1); break;
      case Control::Kind::kNext: step(static_cast<std::size_t>(control.index), 1); break;
      case Control::Kind::kZoom: orbit_.set_zoom(kZoomSteps[static_cast<std::size_t>(control.index)]); break;
      case Control::Kind::kCalibrate: calibrate(); break;
      case Control::Kind::kRandom: shuffle(); break;
      case Control::Kind::kNone: break;
    }
  }

  void key(int code, int mods) {
    if (code >= GLFW_KEY_1 && code <= GLFW_KEY_5) {
      step(static_cast<std::size_t>(code - GLFW_KEY_1), (mods & GLFW_MOD_SHIFT) ? -1 : 1);
    } else if (code == GLFW_KEY_Z) {
      orbit_.cycle_zoom();
    } else if (code == GLFW_KEY_SPACE) {
      calibrate();
    } else if (code == GLFW_KEY_TAB) {
      hidden_ = !hidden_;
      pressed_ = {};
    } else if (code == GLFW_KEY_F11) {
      toggle_fullscreen();
    } else if (code == GLFW_KEY_ESCAPE) {
      glfwSetWindowShouldClose(gpu_.window(), GLFW_TRUE);
    }
  }

  void toggle_fullscreen() {
    GLFWwindow* window = gpu_.window();
    if (glfwGetWindowMonitor(window) != nullptr) {
      glfwSetWindowMonitor(window, nullptr, windowed_.x, windowed_.y, windowed_.width, windowed_.height, 0);
    } else {
      glfwGetWindowPos(window, &windowed_.x, &windowed_.y);
      glfwGetWindowSize(window, &windowed_.width, &windowed_.height);
      GLFWmonitor* monitor = monitor_under(windowed_);
      const GLFWvidmode* mode = glfwGetVideoMode(monitor);
      glfwSetWindowMonitor(window, monitor, 0, 0, mode->width, mode->height, mode->refreshRate);
    }
    glfwSwapInterval(1);
  }

  bool on_panel() const { return !hidden_ && panel_.covers(mouse_); }

  void press() {
    pressed_ = hidden_ ? Control{} : panel_.hit(mouse_);
    if (on_panel()) return;
    dragging_ = true;
    const double now = now_seconds();
    if (now - clicked_at_ < 0.35 && cv::norm(mouse_ - clicked_) < 8) orbit_.reset();  // ดับเบิลคลิก
    clicked_at_ = now;
    clicked_ = mouse_;
  }

  void release() {
    if (pressed_.kind != Control::Kind::kNone && panel_.hit(mouse_) == pressed_) act(pressed_);
    pressed_ = {};
    dragging_ = false;
  }

  void move(cv::Point2f at) {
    const auto height = static_cast<float>(std::max(1, framebuffer().height));
    if (dragging_) orbit_.drag((at.x - mouse_.x) / height, (at.y - mouse_.y) / height);
    mouse_ = at;
    const bool over = !hidden_ && panel_.hit(at).kind != Control::Kind::kNone;
    glfwSetCursor(gpu_.window(), over ? hand_ : nullptr);
  }

  static App& of(GLFWwindow* window) { return *static_cast<App*>(glfwGetWindowUserPointer(window)); }

  void listen_to(GLFWwindow* window) {
    glfwSetWindowUserPointer(window, this);
    glfwSetCursorPosCallback(window, [](GLFWwindow* from, double x, double y) {
      of(from).move({static_cast<float>(x), static_cast<float>(y)});
    });
    glfwSetMouseButtonCallback(window, [](GLFWwindow* from, int button, int action, int) {
      if (button != GLFW_MOUSE_BUTTON_LEFT) return;
      if (action == GLFW_PRESS) {
        of(from).press();
      } else {
        of(from).release();
      }
    });
    glfwSetScrollCallback(window, [](GLFWwindow* from, double, double y) {
      if (!of(from).on_panel()) of(from).orbit_.wheel(static_cast<float>(y));
    });
    glfwSetKeyCallback(window, [](GLFWwindow* from, int code, int, int action, int mods) {
      if (action == GLFW_PRESS) of(from).key(code, mods);
    });
  }

  const Arguments arguments_;
  Gpu gpu_;  // ต้องอยู่ก่อนของทุกอย่างบนการ์ดจอ
  Panel panel_;
  std::unique_ptr<Stage> stage_;
  std::unique_ptr<Performer> performer_;
  Wardrobe wardrobe_;
  std::unique_ptr<CameraFeed> camera_;  // ว่างเมื่อ --still

  std::array<std::size_t, kPanelRows> chosen_{};
  std::optional<Choice> shown_;
  std::size_t scene_ = 0;
  std::mt19937 random_{std::random_device{}()};
  Orbit orbit_;

  GLFWcursor* hand_ = nullptr;
  cv::Point2f mouse_{-1, -1}, clicked_;
  double clicked_at_ = 0;
  Control pressed_;
  bool dragging_ = false, hidden_ = false;
  cv::Rect windowed_;

  cv::Size image_size_;
  double heard_at_ = 0, face_at_ = 0, rate_since_ = 0;
  int rate_count_ = 0, rate_ = 0;
  bool has_frame_ = false;

  double started_ = 0, measured_from_ = 0, swapped_at_ = 0;
  std::vector<double> fresh_;  // เวลาของภาพกล้องที่ยังไม่ขึ้นจอ
  Report report_;
  bool blank_preview_ = false, saved_ = false;
};

// โปรแกรมแบบหน้าต่างไม่มีคอนโซลเอง โหมดตรวจจึงใช้ของผู้เรียก เว้นแต่ถูกส่งต่อเข้าไฟล์หรือ pipe อยู่แล้ว
void attach_console() {
  if (GetStdHandle(STD_OUTPUT_HANDLE) == nullptr && AttachConsole(ATTACH_PARENT_PROCESS)) {
    FILE* stream = nullptr;
    freopen_s(&stream, "CONOUT$", "w", stdout);
    freopen_s(&stream, "CONOUT$", "w", stderr);
  }
  SetConsoleOutputCP(CP_UTF8);
}

void show_error(const char* message, bool checking) {
  if (checking) {
    std::cerr << "ผิดพลาด: " << message << std::endl;
    return;
  }
  std::wstring text(static_cast<std::size_t>(MultiByteToWideChar(CP_UTF8, 0, message, -1, nullptr, 0)), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, message, -1, text.data(), static_cast<int>(text.size()));
  MessageBoxW(nullptr, text.c_str(), L"ตัวละครของฉัน", MB_ICONERROR | MB_SETFOREGROUND);
}

}  // namespace
}  // namespace cloneface

int main(int argc, char** argv) {
  const bool checking = std::any_of(argv + 1, argv + argc, [](const char* a) { return std::strcmp(a, "--check") == 0; });
  if (checking) cloneface::attach_console();
  try {
    const cloneface::Arguments arguments = cloneface::parse(argc, argv);
    const std::filesystem::path root = cloneface::project_root();
    cloneface::App app(arguments, root, cloneface::window_place());
    return app.run();
  } catch (const std::exception& error) {
    cloneface::show_error(error.what(), checking);
    return 1;
  }
}
