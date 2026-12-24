// ตัวละครในเกมที่ขยับสีหน้าตามกล้อง เหมือนมองกระจก
// ใช้: live_face [--still | --video ไฟล์หรือโฟลเดอร์รูป] [--send] [--check ภาพ.png [วินาที]]
//   --still  ไม่ใช้กล้อง
//   --video  ใช้วิดีโอหรือโฟลเดอร์รูปแทนกล้อง
//   --send   ส่งภาพตัวละครเป็นกล้องให้โปรแกรมประชุมตั้งแต่เปิด
//   --check  เปิดหน้าต่างจริง วัดความเร็ว บันทึกภาพหน้าต่าง (ไม่มีภาพจากกล้อง) แล้วปิด
// ภาพจากกล้องอยู่ในหน่วยความจำเท่านั้น ไม่บันทึกลงดิสก์และไม่ส่งออกไปไหน ที่ส่งให้โปรแกรมประชุมมีเฉพาะภาพตัวละคร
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
#include <future>
#include <iostream>
#include <map>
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
#include "live_face/arms.h"
#include "live_face/face_tracker.h"
#include "live_face/glasses.h"
#include "live_face/glasses_detector.h"
#include "live_face/hair.h"
#include "live_face/hand_tracker.h"
#include "live_face/outfit.h"
#include "live_face/panel.h"
#include "live_face/performer.h"
#include "live_face/stage.h"
#include "live_face/virtual_camera.h"
#include "live_face/weather.h"

// โปรแกรมแบบหน้าต่าง ดับเบิลคลิกแล้วไม่มีจอดำ
#pragma comment(linker, "/SUBSYSTEM:WINDOWS /ENTRY:mainCRTStartup")

namespace cloneface {
namespace {

namespace fs = std::filesystem;

constexpr char kTitle[] = "ตัวละครของฉัน";
const cv::Size kWindowSize(1600, 950);  // ที่จอ 100%
const cv::Size kCameraSize(1280, 720);  // พอสำหรับจับหน้า และกล้องส่งได้ถี่
constexpr int kCameraRate = 60;  // กล้องที่ทำไม่ได้จะใช้ค่าใกล้ที่สุดของมัน
constexpr int kPreviewWidth = 640;
constexpr std::size_t kPointStep = 5;  // วาดจุดบนหน้าเว้นช่วง ไม่ให้บังหน้า
constexpr float kPi = 3.14159265f;
constexpr std::array<float, 3> kZoomSteps = {0.0f, 0.45f, 1.0f};  // ใบหน้า ครึ่งตัว เต็มตัว
constexpr float kFullBody = 0.85f;  // ซูมไกลกว่านี้หมุนได้รอบตัว

double now_seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Arguments {
  std::string video;
  bool still = false, send = false;
  std::string check;  // ไฟล์ภาพของโหมดตรวจ ว่างคือใช้งานปกติ
  double seconds = 6;
};

Arguments parse(int argc, char** argv) {
  Arguments result;
  for (int i = 1; i < argc; ++i) {
    const std::string name = argv[i];
    if (name == "--still") {
      result.still = true;
    } else if (name == "--send") {
      result.send = true;
    } else if (name == "--video" && i + 1 < argc) {
      result.video = argv[++i];
    } else if (name == "--check" && i + 1 < argc) {
      result.check = argv[++i];
      if (i + 1 < argc && argv[i + 1][0] != '-') result.seconds = std::stod(argv[++i]);
    } else {
      throw std::invalid_argument("ใช้: live_face [--still | --video ไฟล์] [--send] [--check ภาพ.png [วินาที]]");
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
    capture_.set(cv::CAP_PROP_FPS, kCameraRate);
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
  std::vector<HandObservation> hands;
  std::optional<float> glasses;  // หลักฐานว่าใส่แว่น ว่างเมื่อตัดสินไม่ได้
  cv::Mat preview;  // ว่างเมื่อกล้องไม่ส่งภาพ
  std::vector<cv::Point2f> points;  // จุดบน preview
  cv::Size size;                    // ขนาดภาพจริง
  double seconds = 0;               // เวลาที่ได้ภาพ
  double track_ms = 0;
};

// เปิดกล้อง จับหน้าและมือบน thread แยก หน้าต่างจึงไม่ต้องรอกล้อง
class CameraFeed {
 public:
  // models คือโฟลเดอร์ของโมเดล MediaPipe
  CameraFeed(fs::path models, std::string video)
      : thread_([this, models = std::move(models), video = std::move(video)](std::stop_token stop) { run(stop, models, video); }) {}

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
  struct Trackers {
    FaceTracker face;
    HandTracker hands;
  };

  void run(std::stop_token stop, const fs::path& models, const std::string& video) try {
    Trackers trackers{FaceTracker((models / "face_landmarker.task").string()), HandTracker((models / "hand_landmarker.task").string())};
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
        look(trackers, frame, sighting);
      } else {
        trackers.face.reset();
        trackers.hands.reset();
      }
      push(std::move(sighting));
      for (int i = 0; !received && i < 10 && !stop.stop_requested(); ++i) Sleep(100);
    }
  } catch (...) {
    const std::scoped_lock lock(mutex_);
    failure_ = std::current_exception();
  }

  static void look(Trackers& trackers, const cv::Mat& frame, Sighting& sighting) {
    const double before = now_seconds();
    auto hands = std::async(std::launch::async, [&] { return trackers.hands.track(frame); });
    sighting.face = trackers.face.track(frame);
    sighting.hands = hands.get();
    if (sighting.face) sighting.glasses = glasses_evidence(frame, *sighting.face);
    sighting.track_ms = 1000 * (now_seconds() - before);
    sighting.size = frame.size();
    const double scale = std::min(1.0, static_cast<double>(kPreviewWidth) / frame.cols);
    cv::resize(frame, sighting.preview, {}, scale, scale, cv::INTER_AREA);
    const auto mark = [&](float x, float y) { sighting.points.emplace_back(static_cast<float>(x * scale), static_cast<float>(y * scale)); };
    for (const HandObservation& hand : sighting.hands) {
      for (const cv::Point2f& p : hand.points) mark(p.x, p.y);
    }
    if (!sighting.face) return;
    for (std::size_t i = 0; i < sighting.face->points.size(); i += kPointStep) {
      mark(sighting.face->points[i].x, sighting.face->points[i].y);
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

// ---------- หน้า ผม เสื้อผ้า แว่น ฉาก สัตว์ ----------

struct Choice {
  std::size_t face = 0, hair = 0, outfit = 0;
  std::size_t glasses = 0;  // 0 คือไม่ใส่ นอกนั้นคือแบบที่ลบหนึ่ง
  bool operator==(const Choice&) const = default;
};

struct Look {
  std::shared_ptr<const Face> face;
  std::shared_ptr<const GpuModel> head, hair, outfit, glasses;  // glasses ว่างเมื่อไม่ใส่
};

// สร้างบน thread แยกจนอยู่บนการ์ดจอพร้อมวาด การสลับจึงไม่ทำให้ภาพสะดุด
// ของตัวละครเก็บเฉพาะชุดที่น่าจะเลือกต่อไป ส่วนฉากและสัตว์เก็บครบทุกแบบ
class Wardrobe {
 public:
  Wardrobe(const fs::path& root, const Gpu& gpu)
      : root_(root),
        photo_(root / "head" / "head.glb"),
        has_photo_(fs::exists(photo_)),
        gpu_(gpu),
        thread_([this](std::stop_token stop) { run(stop); }) {}

  std::size_t faces() const { return FaceBuilder::count() + (has_photo_ ? 1 : 0); }
  static std::wstring face_name(std::size_t index) {
    return index < FaceBuilder::count() ? FaceBuilder::name(index) : L"จากรูปของฉัน";
  }

  // ชุดแรกคือที่เลือกอยู่ ที่เหลือสร้างรอไว้ตามลำดับ ของที่ไม่อยู่ในรายการจะถูกทิ้ง scene คือฉากที่เลือกอยู่
  void want(std::vector<Choice> choices, std::size_t scene, bool critters) {
    {
      const std::scoped_lock lock(mutex_);
      wanted_ = std::move(choices);
      wanted_scene_ = scene;
      want_critters_ = critters;
    }
    SetThreadPriority(thread_.native_handle(), THREAD_PRIORITY_NORMAL);
    changed_.notify_one();
  }

  std::optional<Look> find(const Choice& choice) const {
    const std::scoped_lock lock(mutex_);
    const auto face = faces_.find(choice.face);
    const auto hair = hairs_.find({choice.face, choice.hair});
    const auto outfit = outfits_.find(choice.outfit);
    const auto glasses = glasses_.find({choice.face, choice.glasses});
    if (face == faces_.end() || hair == hairs_.end() || outfit == outfits_.end()) return {};
    if (choice.glasses != 0 && glasses == glasses_.end()) return {};
    return Look{face->second.face, face->second.model, hair->second, outfit->second, choice.glasses != 0 ? glasses->second : nullptr};
  }

  // ว่างเมื่อยังไม่เสร็จ ฉากแรกไม่ได้สร้างที่นี่
  std::shared_ptr<const GpuProgram> scene(std::size_t index) const {
    const std::scoped_lock lock(mutex_);
    return scenes_.at(index);
  }
  CritterModels critters() const {
    const std::scoped_lock lock(mutex_);
    const bool complete = std::all_of(critters_.begin(), critters_.end(), [](const auto& model) { return model != nullptr; });
    return complete ? critters_ : CritterModels{};
  }

  void check() const {
    const std::scoped_lock lock(mutex_);
    if (failure_) std::rethrow_exception(failure_);
  }

 private:
  using Model = std::shared_ptr<const GpuModel>;
  using FittedKey = std::pair<std::size_t, std::size_t>;  // หน้า, แบบของผมหรือแว่นที่ปรับตามหน้านั้น
  struct Head {
    std::shared_ptr<const Face> face;
    Model model;
  };
  struct Job {
    enum class Part { kFace, kHair, kOutfit, kGlasses, kScene, kCritter } part;
    Choice choice;
    bool urgent;
    std::size_t index = 0;  // ฉากหรือสัตว์
  };

  // ชิ้นที่ต้องสร้างต่อไป เรียกขณะถือ lock
  std::optional<Job> next() const {
    if (wanted_.empty()) return {};
    if (const std::optional<Job> job = missing(wanted_.front(), true)) return job;
    const auto scene_job = [this](std::size_t index, bool urgent) { return Job{Job::Part::kScene, wanted_.front(), urgent, index}; };
    if (wanted_scene_ != 0 && !scenes_[wanted_scene_]) return scene_job(wanted_scene_, true);
    for (std::size_t i = 0; want_critters_ && i < critters_.size(); ++i) {
      if (!critters_[i]) return Job{Job::Part::kCritter, wanted_.front(), false, i};
    }
    for (const Choice& choice : wanted_) {
      if (const std::optional<Job> job = missing(choice, false)) return job;
    }
    // ฉากถัดจากที่เลือกอยู่ก่อน
    for (std::size_t i = 1; i < scenes_.size(); ++i) {
      const std::size_t index = (wanted_scene_ + i) % scenes_.size();
      if (index != 0 && !scenes_[index]) return scene_job(index, false);
    }
    return {};
  }

  // ชิ้นแรกของชุดนี้ที่ยังไม่มี เรียกขณะถือ lock
  std::optional<Job> missing(const Choice& choice, bool urgent) const {
    if (!faces_.contains(choice.face)) return Job{Job::Part::kFace, choice, urgent};
    if (!hairs_.contains({choice.face, choice.hair})) return Job{Job::Part::kHair, choice, urgent};
    if (!outfits_.contains(choice.outfit)) return Job{Job::Part::kOutfit, choice, urgent};
    if (choice.glasses != 0 && !glasses_.contains({choice.face, choice.glasses})) return Job{Job::Part::kGlasses, choice, urgent};
    return {};
  }

  // ทิ้งของที่ไม่อยู่ในรายการ เรียกขณะถือ lock
  void tidy() {
    const auto needed = [this](auto matches) { return std::any_of(wanted_.begin(), wanted_.end(), matches); };
    std::erase_if(faces_, [&](const auto& item) { return !needed([&](const Choice& c) { return c.face == item.first; }); });
    std::erase_if(hairs_, [&](const auto& item) { return !needed([&](const Choice& c) { return FittedKey(c.face, c.hair) == item.first; }); });
    std::erase_if(glasses_, [&](const auto& item) { return !needed([&](const Choice& c) { return FittedKey(c.face, c.glasses) == item.first; }); });
    std::erase_if(outfits_, [&](const auto& item) { return !needed([&](const Choice& c) { return c.outfit == item.first; }); });
  }

  void run(std::stop_token stop) try {
    gpu_.use();
    const struct Release {
      ~Release() { Gpu::release(); }
    } release;
    const GnmModel model((root_ / "models/gnm/gnm_head.npz").string());
    const GnmModel expressions((root_ / "models/gnm/gnm_openxr_head.npz").string());
    const FaceBuilder builder(model, expressions);
    while (!stop.stop_requested()) {
      std::optional<Job> job;
      {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, stop, [&] { return (job = next()).has_value(); });
        if (stop.stop_requested()) return;
        tidy();
        SetThreadPriority(GetCurrentThread(), job->urgent ? THREAD_PRIORITY_NORMAL : THREAD_PRIORITY_LOWEST);
      }
      build(builder, *job);
    }
  } catch (...) {
    const std::scoped_lock lock(mutex_);
    failure_ = std::current_exception();
  }

  Model upload(const std::vector<ModelPart>& parts) const {
    auto model = std::make_shared<const GpuModel>(parts);
    glFinish();  // ของต้องครบก่อน thread ที่วาดจะเห็น
    gpu_.check("ส่งตัวละครขึ้นการ์ดจอ");
    return model;
  }

  std::shared_ptr<const Face> built_face(std::size_t index) const {
    const std::scoped_lock lock(mutex_);
    return faces_.at(index).face;
  }

  void build(const FaceBuilder& builder, const Job& job) {
    const Choice& choice = job.choice;
    if (job.part == Job::Part::kFace) {
      Face face = choice.face < FaceBuilder::count() ? builder.build(choice.face) : load_photo_face(photo_);
      // สีหน้าส่งตามลำดับช่อง ทุกหัวจึงต้องมีช่องเดียวกัน
      if (!channels_.empty() && face.expression_names != channels_) {
        throw std::runtime_error("ช่องสีหน้าของหัวจากรูปไม่ตรงกับหัวอื่น ให้สร้างหัวใหม่ด้วย create_head.ps1");
      }
      channels_ = face.expression_names;
      const Model model = upload(face.parts);
      for (ModelPart& part : face.parts) {  // เหลือไว้เฉพาะรูปทรงที่ใช้ปลูกผมและวางแว่น
        part.offsets = {};
        part.normal_offsets = {};
        part.texture.release();
        part.relief.release();
      }
      const std::scoped_lock lock(mutex_);
      faces_[choice.face] = {std::make_shared<const Face>(std::move(face)), model};
    } else if (job.part == Job::Part::kHair) {
      const Model model = upload(build_hair(choice.hair, *built_face(choice.face)).parts);
      const std::scoped_lock lock(mutex_);
      hairs_[{choice.face, choice.hair}] = model;
    } else if (job.part == Job::Part::kGlasses) {
      const Model model = upload(build_glasses(choice.glasses - 1, *built_face(choice.face)).parts);
      const std::scoped_lock lock(mutex_);
      glasses_[{choice.face, choice.glasses}] = model;
    } else if (job.part == Job::Part::kScene) {
      std::shared_ptr<const GpuProgram> program = SceneRenderer::compile(job.index);
      glFinish();
      gpu_.check("คอมไพล์ฉาก");
      const std::scoped_lock lock(mutex_);
      scenes_[job.index] = std::move(program);
    } else if (job.part == Job::Part::kCritter) {
      const Model model = upload(build_critter(static_cast<Species>(job.index)));
      const std::scoped_lock lock(mutex_);
      critters_[job.index] = model;
    } else {
      const Model model = upload(build_outfit(choice.outfit).parts);
      const std::scoped_lock lock(mutex_);
      outfits_[choice.outfit] = model;
    }
  }

  const fs::path root_, photo_;
  const bool has_photo_;
  const Gpu gpu_;  // context ของ thread นี้
  mutable std::mutex mutex_;
  std::condition_variable_any changed_;
  std::map<std::size_t, Head> faces_;
  std::map<FittedKey, Model> hairs_, glasses_;
  std::map<std::size_t, Model> outfits_;
  std::vector<std::shared_ptr<const GpuProgram>> scenes_ = std::vector<std::shared_ptr<const GpuProgram>>(SceneRenderer::count());
  CritterModels critters_;
  std::vector<std::string> channels_;  // ใช้เฉพาะใน thread ที่สร้าง
  std::vector<Choice> wanted_;
  std::size_t wanted_scene_ = 0;
  bool want_critters_ = false;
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
  std::cout << std::format("กล้อง {:.1f} ภาพ/วินาที, จับหน้าและมือ {:.1f} ms, กล้องถึงจอ {:.1f} ms, เห็นหน้า {:.0f}% ({}/{})\n",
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

enum Row { kFaceRow, kHairRow, kColorRow, kOutfitRow, kGlassesRow, kSceneRow, kWeatherRow, kCritterRow };
// แถวแว่น: ตามกล้อง, ไม่ใส่, แล้วจึงเป็นแบบของแว่น
constexpr std::size_t kGlassesByCamera = 0, kNoGlasses = 1, kFirstGlasses = 2;
constexpr std::size_t kCrittersOn = 0, kCritterChoices = 2;  // แถวสัตว์: มาก่อกวน, ปิด

// แบบที่เลือกอยู่ในแต่ละแถวของแผง
struct Selection {
  std::array<std::size_t, kPanelRows> at{};
  std::optional<Signature> own;  // ผมและเสื้อผ้าก่อนเปลี่ยนเป็นตัวละครที่มีชุดประจำตัว ไว้คืนเมื่อเปลี่ยนออก

  // wearing คือกล้องเห็นว่าใส่แว่น
  Choice choice(bool wearing) const {
    const std::size_t row = at[kGlassesRow];
    const std::size_t glasses = row == kGlassesByCamera ? (wearing ? 1 : 0) : row - kNoGlasses;
    return {at[kFaceRow], at[kHairRow], at[kOutfitRow], glasses};
  }

  void set_face(std::size_t face) {
    const auto signature_of = [](std::size_t index) {
      return index < FaceBuilder::count() ? FaceBuilder::signature(index) : std::optional<Signature>();
    };
    const auto wear = [this](const Signature& look) { std::tie(at[kHairRow], at[kColorRow], at[kOutfitRow]) = std::tie(look.hair, look.hair_color, look.outfit); };
    if (own) wear(*own);
    own.reset();
    at[kFaceRow] = face;
    if (const std::optional<Signature> signature = signature_of(face)) {
      own = Signature{at[kHairRow], at[kColorRow], at[kOutfitRow]};
      wear(*signature);
    }
  }
};

class App {
 public:
  App(const Arguments& arguments, const fs::path& root, const cv::Rect& place)
      : arguments_(arguments), gpu_(kTitle, place.size(), place.tl()), wardrobe_(root, gpu_) {
    GLFWwindow* window = gpu_.window();
    glfwSwapInterval(1);
    glfwSetWindowSizeLimits(window, 640, 480, GLFW_DONT_CARE, GLFW_DONT_CARE);
    hand_ = glfwCreateStandardCursor(GLFW_POINTING_HAND_CURSOR);
    listen_to(window);
    if (!arguments.still) {
      camera_ = std::make_unique<CameraFeed>(root / "models/mediapipe", arguments.video);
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
      if (size.empty() && !outlet_) {  // ย่อหน้าต่างอยู่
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
      if (size.empty()) {  // ไม่มีจอให้รอจังหวะ จึงรอภาพถัดไปของกล้องเสมือน
        glfwWaitEventsTimeout(std::clamp(outlet_ ? outlet_->next() - now_seconds() : 0.0, 0.002, 0.03));
        continue;
      }
      glfwSwapBuffers(window);
      if (checking) measure();
    }
    outlet_.reset();
    glfwHideWindow(window);  // ปิดให้เห็นทันที ระหว่างรอ thread อื่นจบ
    if (!checking) return 0;
    std::cout << std::format("{} หน้าต่าง {}x{}, ภาพแรกใน {:.1f} วินาที\n", gpu_.name(), framebuffer().width,
                             framebuffer().height, first_image);
    print(report_);
    if (camera_) std::cout << std::format("แว่น: คะแนน {:.2f} ({})\n", eyewear_.evidence(), eyewear_.wearing() ? "ใส่" : "ไม่ใส่");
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
    select(chosen_);
    stage_ = std::make_unique<Stage>();
    stage_->set_scene(scene_, weather_);  // ฉากอื่นคอมไพล์ต่อระหว่างใช้งาน
    while (!shown_) {
      glfwPollEvents();
      if (glfwWindowShouldClose(gpu_.window())) return false;
      wardrobe_.check();
      dress();
      show_loading();
    }
    warm_up();
    if (arguments_.send) toggle_sending();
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

  // ส่งสิ่งที่เลือกเข้าฉาก ถ้ายังสร้างไม่เสร็จก็ใช้ชุดเดิมไปก่อน
  void dress() {
    stage_->set_hair_color(hair_colors()[chosen_.at[kColorRow]].bgr);
    dress_scene();
    if (chosen_.at[kCritterRow] == kCrittersOn) {
      stage_->set_critters(wardrobe_.critters());
    } else {
      stage_->set_critters({});
    }
    const Choice wanted = chosen_.choice(eyewear_.wearing());
    if (shown_ == wanted) return;
    const std::optional<Look> look = wardrobe_.find(wanted);
    if (!look) return;
    const bool new_face = !shown_ || shown_->face != wanted.face;
    if (new_face) stage_->set_face(*look->face, look->head);
    if (new_face || shown_->hair != wanted.hair) stage_->set_hair(look->hair);
    if (!shown_ || shown_->outfit != wanted.outfit) stage_->set_outfit(look->outfit);
    stage_->set_glasses(look->glasses);
    if (!performer_) performer_ = std::make_unique<Performer>(look->face->expression_names);
    shown_ = wanted;
  }

  void dress_scene() {
    const std::size_t scene = chosen_.at[kSceneRow];
    if (scene_ == scene && weather_ == chosen_.at[kWeatherRow]) return;
    if (!stage_->scene_ready(scene)) {
      std::shared_ptr<const GpuProgram> program = wardrobe_.scene(scene);
      if (!program) return;
      stage_->add_scene(scene, std::move(program));
    }
    scene_ = scene;
    weather_ = chosen_.at[kWeatherRow];
    stage_->set_scene(scene_, weather_);
  }

  // รับผลจากกล้องทั้งหมดที่มาใหม่
  void hear() {
    if (!camera_) return;
    std::vector<Sighting> sightings = camera_->take();
    const bool wore = eyewear_.wearing();
    for (const Sighting& sighting : sightings) {
      const bool lost = sighting.preview.empty();
      if (!lost) image_size_ = sighting.size;
      if (!lost || has_frame_) {
        performer_->observe(sighting.face, image_size_, sighting.seconds);
        arms_.observe(sighting.hands, sighting.face, image_size_, sighting.seconds);
      }
      eyewear_.observe(sighting.glasses, sighting.seconds);
      has_frame_ = !lost;
      heard_at_ = sighting.seconds;
      if (sighting.face) face_at_ = sighting.seconds;
      if (!lost) count_frame(sighting);
    }
    if (eyewear_.wearing() != wore) select(chosen_);  // ให้สร้างแว่นของหน้านี้ไว้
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
    const bool visible = !size.empty();
    if (visible) panel_.layout(size, dpi_scale());
    hear();
    const float shift = hidden_ || !visible ? 0 : panel_.right() / static_cast<float>(size.width);
    ActorPose pose = performer_->pose(now);
    pose.limbs = arms_.pose(now);
    StageView view = orbit_.advance(dt, shift);
    view.seconds = now - started_;
    if (visible) {
      stage_->draw(pose, view, 0, size);
      if (!hidden_) panel_.draw(content(now), panel_.hit(mouse_), pressed_);
    }
    if (outlet_) send(pose, view, now);
  }

  // ส่งภาพเดียวกันแบบไม่มีแผงและไม่กลับซ้ายขวา คนอื่นจึงเห็นเหมือนกล้องจริง
  void send(const ActorPose& pose, StageView view, double now) {
    outlet_->pump();
    if (!outlet_->due(now)) return;
    view.shift = 0;
    view.mirrored = false;
    stage_->draw(pose, view, outlet_->canvas(), VirtualCamera::size());
    outlet_->send(now);
  }

  void toggle_sending() {
    if (outlet_) {
      outlet_.reset();
      return;
    }
    if (!VirtualCamera::installed()) {
      notify(L"ต้องติดตั้ง OBS Studio ก่อน");
      return;
    }
    try {
      outlet_ = std::make_unique<VirtualCamera>();
    } catch (const std::exception&) {
      notify(L"กล้องเสมือนถูกใช้อยู่ ปิดใน OBS ก่อน");
    }
  }

  void notify(std::wstring text) {
    notice_ = std::move(text);
    notice_until_ = now_seconds() + 6;
  }

  PanelContent content(double now) const {
    PanelContent result;
    result.values = {Wardrobe::face_name(chosen_.at[kFaceRow]), hair_name(chosen_.at[kHairRow]),
                     hair_colors()[chosen_.at[kColorRow]].name, outfit_name(chosen_.at[kOutfitRow]),
                     glasses_value(), SceneRenderer::name(chosen_.at[kSceneRow]),
                     SceneRenderer::has_weather(chosen_.at[kSceneRow]) ? weather_name(chosen_.at[kWeatherRow]) : L"ไม่มีอากาศ",
                     chosen_.at[kCritterRow] == kCrittersOn ? L"มาก่อกวน" : L"ปิด"};
    result.zoom = orbit_.zoom_step();
    result.sending = outlet_ != nullptr;
    std::tie(result.status, result.signal) = status(now);
    result.preview_note = blank_preview_ ? L"ซ่อนภาพกล้องในภาพบันทึก" : camera_ ? L"ยังไม่มีภาพจากกล้อง" : L"ไม่ใช้กล้อง";
    return result;
  }

  std::wstring glasses_value() const {
    const std::size_t row = chosen_.at[kGlassesRow];
    if (row >= kFirstGlasses) return glasses_name(row - kFirstGlasses);
    if (row == kNoGlasses) return L"ไม่ใส่";
    return eyewear_.wearing() ? L"ตามกล้อง: ใส่" : L"ตามกล้อง";
  }

  std::pair<std::wstring, Signal> status(double now) const {
    if (now < notice_until_) return {notice_, Signal::kBad};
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

  Selection stepped(std::size_t row, int direction) const {
    const std::array<std::size_t, kPanelRows> counts = {wardrobe_.faces(), hair_count(), hair_colors().size(),
                                                        outfit_count(), kFirstGlasses + glasses_count(),
                                                        SceneRenderer::count(), weather_count(), kCritterChoices};
    Selection result = chosen_;
    const std::size_t value = (chosen_.at[row] + counts[row] + static_cast<std::size_t>(direction)) % counts[row];
    if (row == kFaceRow) {
      result.set_face(value);
    } else {
      result.at[row] = value;
    }
    return result;
  }

  void select(const Selection& selection) {
    chosen_ = selection;
    // แบบถัดไปและก่อนหน้าของทุกแถวคือสิ่งที่น่าจะเลือกต่อ
    const bool wearing = eyewear_.wearing();
    std::vector<Choice> choices = {chosen_.choice(wearing)};
    for (const int direction : {1, -1}) {
      for (const Row row : {kFaceRow, kHairRow, kOutfitRow, kGlassesRow}) choices.push_back(stepped(row, direction).choice(wearing));
    }
    choices.push_back(chosen_.choice(!wearing));  // ใส่หรือถอดแว่นแล้วเปลี่ยนได้ทันที
    wardrobe_.want(std::move(choices), chosen_.at[kSceneRow], chosen_.at[kCritterRow] == kCrittersOn);
  }

  void step(std::size_t row, int direction) { select(stepped(row, direction)); }

  void shuffle() {
    const auto pick = [this](std::size_t count) { return std::uniform_int_distribution<std::size_t>(0, count - 1)(random_); };
    Selection result = chosen_;
    result.set_face(pick(wardrobe_.faces()));
    if (!result.own) {  // ตัวละครที่มีชุดประจำตัวใช้ชุดของตัวเอง
      result.at[kHairRow] = pick(hair_count());
      result.at[kColorRow] = pick(hair_colors().size());
      result.at[kOutfitRow] = pick(outfit_count());
    }
    select(result);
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
      case Control::Kind::kSend: toggle_sending(); break;
      case Control::Kind::kNone: break;
    }
  }

  void key(int code, int mods) {
    if (code >= GLFW_KEY_1 && code < GLFW_KEY_1 + static_cast<int>(kPanelRows)) {
      step(static_cast<std::size_t>(code - GLFW_KEY_1), (mods & GLFW_MOD_SHIFT) ? -1 : 1);
    } else if (code == GLFW_KEY_Z) {
      orbit_.cycle_zoom();
    } else if (code == GLFW_KEY_V) {
      toggle_sending();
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
  ArmPerformer arms_;
  GlassesDetector eyewear_;
  std::unique_ptr<VirtualCamera> outlet_;  // มีเฉพาะตอนส่งภาพ
  Wardrobe wardrobe_;
  std::unique_ptr<CameraFeed> camera_;  // ว่างเมื่อ --still

  Selection chosen_;
  std::optional<Choice> shown_;
  std::size_t scene_ = 0, weather_ = 0;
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
  std::wstring notice_;  // ข้อความชั่วคราวแทนสถานะ
  double notice_until_ = 0;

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
