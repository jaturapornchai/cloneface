// ถ่ายรูปหน้าหลายมุมจาก webcam โดยบอกทิศและถ่ายให้เองเมื่อหัวนิ่งในมุมที่ต้องการ
// ใช้: capture_photos [--camera เลข] [--video ไฟล์] [--check]
//   --camera เลือกกล้องเอง ไม่ใส่จะใช้กล้อง USB ตัวแรก
//   --video  ใช้ไฟล์วิดีโอแทนกล้อง (สำหรับทดสอบ)
//   --check  ลองเปิดกล้อง 3 วินาทีแล้วรายงาน ไม่เปิดหน้าต่างและไม่บันทึกรูป
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>
#include <format>
#include <iostream>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <optional>
#include <string>
#include <vector>

#include "build_head/head_fitter.h"
#include "build_head/photo.h"
#include "capture/cameras.h"
#include "capture/framing.h"
#include "capture/preview_window.h"
#include "capture/shot_guide.h"
#include "core/paths.h"

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

const cv::Size kCameraSize(3840, 2160);
const cv::Size kMaxPreviewSize(1280, 720);
constexpr double kGuideHeight = 0.5;  // ความสูงกรอบหน้าต่อความสูงภาพ
const cv::Scalar kRed(60, 60, 240);
const cv::Scalar kYellow(60, 220, 250);
const cv::Scalar kGreen(80, 220, 80);
constexpr double kMaxUncertainty = 0.03;  // ค่ากลางของ sigma ต่อความสูงกรอบจุดทั้งหมด เกินนี้ถือว่าไม่ใช่หน้า

struct Arguments {
  std::optional<int> camera;
  std::string video;
  bool check = false;
};

struct Face {
  cloneface::Landmarks landmarks;
  cloneface::HeadPose pose;
  cv::Rect2f box;  // หน้าผากถึงคาง
  double uncertainty;
};

Arguments parse(int argc, char** argv) {
  Arguments result;
  for (int i = 1; i < argc; ++i) {
    const std::string name = argv[i];
    if (name == "--check") {
      result.check = true;
    } else if (name == "--camera" && i + 1 < argc) {
      result.camera = std::stoi(argv[++i]);
    } else if (name == "--video" && i + 1 < argc) {
      result.video = argv[++i];
    } else {
      throw std::invalid_argument("ใช้: capture_photos [--camera เลข] [--video ไฟล์] [--check]");
    }
  }
  return result;
}

// ย่อให้พอดีหน้าต่างโดยไม่บีบสัดส่วน เพราะหน้าที่ถูกบีบทำให้วัดมุมผิด
cv::Size preview_size(const cv::Mat& frame) {
  const double scale = std::min(static_cast<double>(kMaxPreviewSize.width) / frame.cols,
                                static_cast<double>(kMaxPreviewSize.height) / frame.rows);
  return {cvRound(frame.cols * scale), cvRound(frame.rows * scale)};
}

double seconds_since(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

int choose_camera(const std::optional<int>& requested) {
  const std::vector<cloneface::CameraDevice> cameras = cloneface::list_cameras();
  if (cameras.empty()) throw std::runtime_error("ไม่พบกล้อง ตรวจว่าเสียบกล้องแล้ว");
  const auto usb = std::find_if(cameras.begin(), cameras.end(), [](const auto& camera) { return camera.is_usb; });
  const int chosen = requested.value_or(usb == cameras.end() ? 0 : static_cast<int>(usb - cameras.begin()));
  for (int i = 0; i < static_cast<int>(cameras.size()); ++i) {
    std::cout << (i == chosen ? "ใช้กล้อง " : "        ") << i << ": " << cameras[static_cast<std::size_t>(i)].name << std::endl;
  }
  return chosen;
}

cv::VideoCapture open_source(const Arguments& arguments) {
  cv::VideoCapture source;
  if (!arguments.video.empty()) {
    source.open(arguments.video, cv::CAP_MSMF);
  } else {
    source.open(choose_camera(arguments.camera), cv::CAP_MSMF);
    source.set(cv::CAP_PROP_FRAME_WIDTH, kCameraSize.width);
    source.set(cv::CAP_PROP_FRAME_HEIGHT, kCameraSize.height);
  }
  if (!source.isOpened()) {
    throw std::runtime_error("เปิดกล้องไม่ได้ ตรวจว่าเสียบกล้องแล้ว ไม่มีโปรแกรมอื่นใช้อยู่ "
                             "และ Windows อนุญาตให้แอปใช้กล้อง");
  }
  return source;
}

// ตามหน้าจากเฟรมก่อน ถ้าหลุดจึงค้นทั้งภาพ
class FaceTracker {
 public:
  explicit FaceTracker(const fs::path& root)
      : landmarks_((root / "models/glr_head_small/model.tflite").string(),
                   (root / "models/glr_metadata.json").string()),
        model_((root / "models/gnm/gnm_head.npz").string()),
        fitter_(model_, landmarks_.vertex_indices()),
        framing_(model_, landmarks_.vertex_indices()) {}

  std::optional<Face> track(const cv::Mat& image) {
    try {
      Face face;
      face.landmarks = previous_ ? landmarks_.refine(image, *previous_) : landmarks_.detect(image);
      face.box = framing_.face_box(face.landmarks);
      std::vector<float> sigmas = face.landmarks.sigmas;
      std::nth_element(sigmas.begin(), sigmas.begin() + sigmas.size() / 2, sigmas.end());
      face.uncertainty = sigmas[sigmas.size() / 2] / cv::boundingRect(face.landmarks.points).height;
      if (!(face.uncertainty <= kMaxUncertainty)) {
        previous_.reset();
        return {};
      }
      face.pose = fitter_.estimate_pose({face.landmarks, image.size(), {}});
      // หน้าไม่อยู่ในภาพครบให้ค้นใหม่ทั้งภาพ กันการตามจุดที่หลุดไปแล้วค้างอยู่นอกภาพ
      previous_.reset();
      if (cloneface::is_inside(face.box, image.size())) previous_ = face.landmarks;
      return face;
    } catch (const std::runtime_error&) {  // ไม่มีหน้าในภาพ
      previous_.reset();
      return {};
    }
  }

 private:
  cloneface::LandmarkModel landmarks_;
  cloneface::GnmModel model_;
  cloneface::HeadFitter fitter_;
  cloneface::FaceFraming framing_;
  std::optional<cloneface::Landmarks> previous_;
};

double sharpness(const cv::Mat& image, const cv::Rect2f& face) {
  const cv::Rect area = cv::Rect(face) & cv::Rect({}, image.size());
  if (area.empty()) return 0;
  cv::Mat gray;
  cv::Mat edges;
  cv::cvtColor(image(area), gray, cv::COLOR_BGR2GRAY);
  cv::Laplacian(gray, edges, CV_32F);
  cv::Scalar mean;
  cv::Scalar deviation;
  cv::meanStdDev(edges, mean, deviation);
  return deviation[0] * deviation[0];
}

// กรอบวงรีบอกตำแหน่งและขนาดหน้าที่พอดี รอบนอกมืดลง เส้นเขียววิ่งรอบกรอบตามเวลาที่ค้างนิ่ง
void draw_guide(cv::Mat& image, const cv::Scalar& color, double progress) {
  const cv::Point center(image.cols / 2, image.rows / 2);
  const cv::Size axes(cvRound(0.39 * kGuideHeight * image.rows), cvRound(0.5 * kGuideHeight * image.rows));
  cv::Mat dark;
  image.convertTo(dark, -1, 0.55);
  cv::Mat outside(image.size(), CV_8U, cv::Scalar(255));
  cv::ellipse(outside, center, axes, 0, 0, 360, cv::Scalar(0), cv::FILLED);
  dark.copyTo(image, outside);
  cv::ellipse(image, center, axes, 0, 0, 360, color, 4, cv::LINE_AA);
  if (progress > 0) cv::ellipse(image, center, axes, 0, -90, -90 + 360 * progress, kGreen, 12, cv::LINE_AA);
}

int check(cv::VideoCapture& source, FaceTracker& tracker) {
  cv::Mat frame;
  cv::Mat small;
  int frames = 0;
  int faces = 0;
  double track_seconds = 0;
  std::optional<Face> last;
  // เฟรมแรกๆ ช้าและมืดระหว่างกล้องตั้งตัว จึงไม่นับ
  for (int i = 0; i < 10; ++i) {
    if (!source.read(frame)) throw std::runtime_error("กล้องเปิดได้แต่ไม่ส่งภาพ");
  }
  const cv::Size camera_size = frame.size();
  const cv::Size size = preview_size(frame);
  double brightness = 0;
  const auto start = Clock::now();
  while (seconds_since(start) < 3 && source.read(frame)) {
    cv::resize(frame, small, size, 0, 0, cv::INTER_AREA);
    const auto track_start = Clock::now();
    const std::optional<Face> face = tracker.track(small);
    track_seconds += seconds_since(track_start);
    ++frames;
    const cv::Scalar mean = cv::mean(small);
    brightness += (mean[0] + mean[1] + mean[2]) / 3;
    if (face) {
      ++faces;
      last = face;
    }
  }
  if (frames == 0) throw std::runtime_error("กล้องเปิดได้แต่ไม่ส่งภาพ");
  std::cout << std::format("ภาพ {}x{} {:.1f} ภาพต่อวินาที, หาจุด {:.0f} ms ต่อภาพ, เห็นหน้า {}/{} ภาพ\n", camera_size.width,
                           camera_size.height, frames / seconds_since(start), 1000 * track_seconds / frames, faces, frames);
  std::cout << std::format("ความสว่างเฉลี่ย {:.0f}/255\n", brightness / frames);
  if (last) {
    std::cout << std::format("หัน {:.0f}° เงย {:.0f}° หน้าสูง {:.0f}% ของภาพ ความไม่แน่นอน {:.4f}\n",
                             last->pose.yaw_degrees(), last->pose.pitch_degrees(),
                             100.0 * last->box.height / size.height, last->uncertainty);
  }
  return 0;
}

void save(const fs::path& root, const std::vector<std::pair<std::string, cv::Mat>>& shots) {
  const auto now = std::chrono::floor<std::chrono::seconds>(
      std::chrono::current_zone()->to_local(std::chrono::system_clock::now()));
  const fs::path folder = root / "photos" / std::format("{:%Y-%m-%d_%H%M%S}", now);
  fs::create_directories(folder);
  for (const auto& [name, image] : shots) cloneface::save_image(folder / (name + ".jpg"), image);
  std::cout << "บันทึก " << shots.size() << " รูปที่ photos/" << folder.filename().string() << '\n';
}

int capture(cv::VideoCapture& source, FaceTracker& tracker, const fs::path& root, const std::string& video) {
  cloneface::ShotGuide guide;
  std::vector<std::pair<std::string, cv::Mat>> shots;
  cv::Mat frame;
  cv::Mat small;
  cv::Mat kept;
  if (!source.read(frame)) throw std::runtime_error("กล้องเปิดได้แต่ไม่ส่งภาพ");
  const cv::Size size = preview_size(frame);
  cloneface::PreviewWindow window(L"ถ่ายรูปหน้าหลายมุม", size);
  const auto start = Clock::now();
  while (!guide.finished()) {
    if (!source.read(frame)) {
      // วิดีโอจบแล้วเปิดใหม่ เพราะ MSMF ย้อนกลับต้นไฟล์ไม่ได้
      if (video.empty() || !source.open(video, cv::CAP_MSMF) || !source.read(frame)) {
        throw std::runtime_error("กล้องหยุดส่งภาพ");
      }
    }
    cv::resize(frame, small, size, 0, 0, cv::INTER_AREA);
    const std::optional<Face> face = tracker.track(small);
    std::wstring note = cloneface::placement_problem(face ? std::optional(face->box) : std::nullopt, size);
    const std::string name = guide.current().file_name;
    const std::wstring heading = std::format(L"{}/{}  {}", guide.index() + 1, guide.count(), guide.current().instruction);
    cv::Scalar color = kRed;  // แดง = ยังวางหน้าไม่ถูก, เหลือง = ต้องหันอีก, เขียว = ค้างไว้
    if (!note.empty()) {
      guide.lose_face();
    } else {
      const double yaw = face->pose.yaw_degrees();
      const double pitch = face->pose.pitch_degrees();
      note = guide.hint(yaw, pitch);
      color = note.empty() ? kGreen : kYellow;
      if (note.empty()) note = L"ดีแล้ว ค้างไว้ หน้านิ่ง ปิดปาก";
      switch (guide.update({seconds_since(start), yaw, pitch, sharpness(small, face->box)})) {
        case cloneface::ShotGuide::Action::kKeepFrame:
          frame.copyTo(kept);
          break;
        case cloneface::ShotGuide::Action::kSaveKept:
          shots.emplace_back(name, kept.clone());
          MessageBeep(MB_OK);
          std::cout << "ถ่ายแล้ว " << name << std::endl;
          break;
        case cloneface::ShotGuide::Action::kNone:
          break;
      }
    }
    // กลับซ้ายขวาเหมือนกระจก ให้หันตามได้ง่าย รูปที่บันทึกไม่กลับ
    cv::flip(small, small, 1);
    draw_guide(small, color, guide.progress());
    window.show(small, heading, note + L"   (Esc = เลิก)");
    if (!window.process_events()) {
      std::cout << "ยกเลิก ไม่ได้บันทึกรูป\n";
      return 1;
    }
  }
  save(root, shots);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  SetConsoleOutputCP(CP_UTF8);
  SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
  try {
    const Arguments arguments = parse(argc, argv);
    const fs::path root = cloneface::project_root();
    FaceTracker tracker(root);
    cv::VideoCapture source = open_source(arguments);
    return arguments.check ? check(source, tracker) : capture(source, tracker, root, arguments.video);
  } catch (const std::exception& error) {
    std::cerr << "ผิดพลาด: " << error.what() << '\n';
    return 1;
  }
}
