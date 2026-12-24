// ตรวจแว่น อากาศ ผมที่ไหวตาม สัตว์ที่มาก่อกวน และกล้องเสมือน
// ใช้: test_phase7 <โฟลเดอร์โปรเจกต์>

#include <windows.h>

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <opencv2/imgproc.hpp>
#include <thread>

#include "build_head/gpu.h"
#include "live_face/critters.h"
#include "live_face/glasses.h"
#include "live_face/glasses_detector.h"
#include "live_face/outfit.h"
#include "live_face/stage.h"
#include "live_face/virtual_camera.h"
#include "live_face/weather.h"

namespace fs = std::filesystem;
using namespace cloneface;
using Eigen::Matrix3f;
using Eigen::Vector3f;

namespace {

int failures = 0;

void at_most(const std::string& name, double value, double limit) {
  const bool passed = value <= limit;
  failures += !passed;
  std::printf("%s %s: %.4f (เกณฑ์ <= %.4g)\n", passed ? "ผ่าน" : "ไม่ผ่าน", name.c_str(), value, limit);
}
void at_least(const std::string& name, double value, double limit) {
  const bool passed = value >= limit;
  failures += !passed;
  std::printf("%s %s: %.4f (เกณฑ์ >= %.4g)\n", passed ? "ผ่าน" : "ไม่ผ่าน", name.c_str(), value, limit);
}

void test_wind() {
  double strongest = 0, weakest = 1, jump = 0, flash = 0;
  for (double t = 0; t < 120; t += 1.0 / 60) {
    const Vector3f wind = wind_at(1, t);
    strongest = std::max(strongest, static_cast<double>(wind.norm()));
    weakest = std::min(weakest, static_cast<double>(wind.norm()));
    jump = std::max(jump, static_cast<double>((wind_at(1, t + 1.0 / 60) - wind).norm()));
    flash = std::max(flash, static_cast<double>(lightning_at(t)));
  }
  at_most("ลมแรงสุด", strongest, 1.01);
  at_most("ลมมีช่วงเบา", weakest, 0.4);
  at_most("ลมไม่กระตุกระหว่างภาพ", jump, 0.02);
  at_least("มีฟ้าแลบใน 2 นาที", flash, 0.5);
  at_most("ลมที่ความแรง 0", wind_at(0, 5).norm(), 0);
}

void test_hair_inertia() {
  HairInertia still;
  for (double t = 0; t < 1; t += 1.0 / 60) still.follow(Matrix3f::Identity(), Vector3f::Zero(), t);
  at_most("หัวนิ่ง ผมนิ่ง", still.swing().norm() + still.twist().norm(), 1e-6);

  // หันขวา 40 องศาใน 0.2 วินาทีแล้วหยุด
  const auto turned = [](double t) { return Matrix3f(Eigen::AngleAxisf(0.7f * static_cast<float>(std::clamp(t / 0.2, 0.0, 1.0)), Vector3f::UnitY())); };
  double peak[2] = {}, end[2] = {};
  for (int k = 0; k < 2; ++k) {
    HairInertia hair;
    for (double t = 0; t < 2.5; t += 1.0 / (k == 0 ? 60 : 30)) {
      hair.follow(turned(t), Vector3f::Zero(), t);
      peak[k] = std::max(peak[k], static_cast<double>(-hair.twist().y()));
    }
    end[k] = hair.twist().norm();
  }
  at_least("หันเร็ว ผมตามไม่ทัน (เรเดียน)", peak[0], 0.1);
  at_most("หยุดหัน 2.3 วินาที ผมหยุดแกว่ง", std::max(end[0], end[1]), 0.005);
  at_most("60 กับ 30 ภาพต่อวินาทีแกว่งใกล้กัน", std::abs(peak[0] - peak[1]), 0.08);

  HairInertia jumped;
  jumped.follow(Matrix3f::Identity(), Vector3f::Zero(), 0);
  jumped.follow(Matrix3f::Identity(), Vector3f(1, 0, 0), 10);
  at_most("ภาพขาดช่วงแล้วผมไม่กระชาก", jumped.swing().norm(), 0);
}

cv::Mat painted(Stage& stage, const StageView& view, const GpuTexture& color, const GpuTarget& target, cv::Size size, int frames = 12) {
  for (int i = 0; i < frames; ++i) stage.draw({}, view, target.id(), size);
  cv::Mat image = color.read(CV_8UC3);
  cv::flip(image, image, 0);  // OpenGL เรียงแถวจากล่างขึ้นบน
  return image;
}

double difference(const cv::Mat& a, const cv::Mat& b) {
  cv::Mat gap;
  cv::absdiff(a, b, gap);
  const cv::Scalar mean = cv::mean(gap);
  return (mean[0] + mean[1] + mean[2]) / 3;
}

void test_glasses(const fs::path& root, Stage& stage, const FaceBuilder& builder) {
  const cv::Size size(960, 720);
  const GpuTexture color(GL_RGBA8, size, 1);
  const GpuTarget target({&color});
  FaceTracker tracker((root / "models/mediapipe/face_landmarker.task").string());
  stage.set_scene(0, 0);
  for (std::size_t i = 0; i < FaceBuilder::count(); ++i) {
    const Face face = builder.build(i);
    stage.set_face(face, std::make_shared<GpuModel>(face.parts));
    for (std::size_t kind = 0; kind <= glasses_count(); ++kind) {
      stage.set_glasses(kind == 0 ? nullptr : std::make_shared<GpuModel>(build_glasses(kind - 1, face).parts));
      const cv::Mat image = painted(stage, {.zoom = 0.1f}, color, target, size);
      tracker.reset();
      tracker.track(image);
      const auto seen = tracker.track(image);
      const std::optional<float> evidence = seen ? glasses_evidence(image, *seen) : std::nullopt;
      GlassesDetector detector;
      for (int k = 0; k < 90; ++k) detector.observe(evidence, k / 30.0);
      const std::string name = "หน้า " + std::to_string(i) + (kind == 0 ? " ไม่ใส่แว่น" : " ใส่แว่นแบบ " + std::to_string(kind));
      at_least(name + ": ตัดสินได้", evidence.has_value(), 1);
      at_most(name + ": ตัดสินผิด", detector.wearing() != (kind != 0), 0);
    }
  }
  stage.set_glasses(nullptr);

  GlassesDetector detector;
  for (int k = 0; k < 90; ++k) detector.observe(0.5f, k / 30.0);
  for (int k = 90; k < 150; ++k) detector.observe(std::nullopt, k / 30.0);
  at_least("หันหน้าหนี ยังจำว่าใส่แว่น", detector.wearing(), 1);
  for (int k = 150; k < 300; ++k) detector.observe(0.0f, k / 30.0);
  at_most("ถอดแว่น 5 วินาที รู้ว่าถอด", detector.wearing(), 0);
}

void test_weather(Stage& stage) {
  const cv::Size size(480, 480);
  const GpuTexture color(GL_RGBA8, size, 1);
  const GpuTarget target({&color});
  for (std::size_t scene = 0; scene < SceneRenderer::count(); ++scene) {
    stage.set_scene(scene, 0);
    // ฉากค่อยๆ ชัดขึ้นตามเวลาที่การ์ดจอว่าง ถ้าจะพิสูจน์ว่าภาพเหมือนกันต้องรอจนฉากนิ่งก่อน
    const int frames = SceneRenderer::has_weather(scene) ? 12 : 400;
    const cv::Mat clear = painted(stage, {.zoom = 0.6f, .seconds = 20}, color, target, size, frames);
    const std::string name = "ฉาก " + std::to_string(scene);
    at_least(name + ": มีภาพ", cv::mean(clear)[1], 5);
    for (std::size_t kind = 1; kind < weather_count(); ++kind) {
      stage.set_scene(scene, kind);
      const cv::Mat image = painted(stage, {.zoom = 0.6f, .seconds = 20}, color, target, size, frames);
      const double change = difference(clear, image);
      const std::string both = name + " อากาศ " + std::to_string(kind);
      // อวกาศและถ้ำไม่มีอากาศ ภาพจึงต้องไม่เปลี่ยน
      if (SceneRenderer::has_weather(scene)) at_least(both + ": ภาพเปลี่ยน", change, 0.3);
      else at_most(both + ": ภาพเหมือนเดิม", change, 0.3);
    }
  }
}

// ทุกตัวต้องเข้ามาในภาพได้ทุกฉากทั้งซูมหน้าและเต็มตัว และปิดแล้วต้องหายหมด
void test_critters(Stage& stage) {
  const cv::Size size(640, 360);
  const GpuTexture color(GL_RGBA8, size, 1);
  const GpuTarget target({&color});
  CritterModels models;
  for (std::size_t i = 0; i < kSpeciesCount; ++i) models[i] = std::make_shared<GpuModel>(build_critter(static_cast<Species>(i)));
  const auto unseen = std::make_shared<GpuModel>(std::vector<ModelPart>{});
  stage.set_outfit(std::make_shared<GpuModel>(build_outfit(0).parts));  // นกและผีเสื้อเกาะบนบ่าเสื้อ
  double seconds = 1000;
  for (std::size_t scene = 0; scene < SceneRenderer::count(); ++scene) {
    stage.set_scene(scene, 0);
    for (const float zoom : {0.0f, 1.0f}) {
      for (std::size_t i = 0; i < kSpeciesCount; ++i, seconds += 60) {
        // เวลาเดียวกันทั้งสองภาพ จึงต่างกันเฉพาะสัตว์
        const StageView arriving{.zoom = zoom, .seconds = seconds}, there{.zoom = zoom, .seconds = seconds + 6};
        // ให้เห็นเฉพาะตัวที่เรียก ตัวอื่นที่แวะมาเองจะได้ไม่ถูกนับแทน
        CritterModels only;
        only.fill(unseen);
        only[i] = models[i];
        stage.set_critters(only);
        stage.call_critter(static_cast<Species>(i), seconds);
        painted(stage, arriving, color, target, size);
        const cv::Mat with = painted(stage, there, color, target, size);
        stage.set_critters({});
        const cv::Mat without = painted(stage, there, color, target, size);
        const auto changed = [&](const cv::Mat& image) {
          cv::Mat gap;
          cv::absdiff(image, without, gap);
          cv::cvtColor(gap, gap, cv::COLOR_BGR2GRAY);
          return 100.0 * cv::countNonZero(gap > 12) / size.area();
        };
        // หักส่วนที่ฉากเปลี่ยนเองระหว่างที่ภาพยังเรียบขึ้นเรื่อยๆ
        const double covered = changed(with) - changed(painted(stage, there, color, target, size));
        at_least("ฉาก " + std::to_string(scene) + (zoom > 0 ? " เต็มตัว" : " ใบหน้า") + " สัตว์ " + std::to_string(i) + ": พื้นที่ในภาพ (%)",
                 covered, i == static_cast<std::size_t>(Species::kButterfly) ? 0.02 : 0.1);
      }
    }
  }
}

// นกต้องไม่จมเข้าหัว ผีเสื้อต้องไม่บังจมูก ตั้งแต่เข้ามาจนออกไป
void test_critters_keep_clear() {
  Surroundings around;
  around.target = Vector3f(0, 0.292f, 0.035f);
  around.eye = Vector3f(0, 0.292f, 0.9f);
  around.tangent = 0.2f;
  around.crown = Vector3f(0, 0.42f, 0);
  around.shoulder = 0.155f;
  const Vector3f nose(0, 0.28f, 0.115f), head(0, 0.29f, 0), head_size(0.080f, 0.130f, 0.105f);
  const auto moved = [](const Eigen::Matrix4f& bone, const Vector3f& p) { return Vector3f((bone * p.homogeneous()).head<3>()); };
  double inside = 10, covering = 10;
  Critters critters;
  double start = 100;
  for (int visit = 0; visit < 12; ++visit, start += 40) {
    critters.call(visit % 2 == 0 ? Species::kBird : Species::kButterfly, start);
    for (double t = 0; t < 14; t += 1.0 / 60) {
      around.seconds = start + t;
      for (const CritterFrame& frame : critters.step(around)) {
        const auto& bones = frame.bones;
        if (frame.species == Species::kBird) {
          std::vector<Vector3f> points{moved(bones[kBirdHead], {0, 0.146f, 0.060f})};
          for (const float side : {1.0f, -1.0f}) {
            const Eigen::Matrix4f& tip = bones[side > 0 ? kLeftWing + 1 : kLeftWing + 3];
            if (tip.col(0).head<3>().norm() < 0.5f) continue;  // หุบอยู่
            for (const Vector3f& p : {Vector3f(0.10f, 0.10f, 0), Vector3f(0.13f, 0.10f, -0.08f), Vector3f(0.20f, 0.10f, -0.03f)}) points.push_back(moved(tip, {side * p.x(), p.y(), p.z()}));
          }
          for (const Vector3f& p : points) inside = std::min(inside, static_cast<double>((p - head).cwiseQuotient(head_size).norm()));
        } else if (frame.species == Species::kButterfly) {
          for (const auto& [bone, side] : {std::pair{kButterflyLeft, 1.0f}, std::pair{kButterflyRight, -1.0f}}) {
            for (const Vector3f& p : {Vector3f(0.01f, 0.0075f, 0), Vector3f(0.033f, 0.0088f, 0.023f), Vector3f(0.024f, 0.0083f, -0.020f)}) {
              const Vector3f at = moved(bones[bone], {side * p.x(), p.y(), p.z()});
              if (at.z() > around.eye.z()) continue;
              // จุดที่ทับบนระนาบจมูกเมื่อมองจากกล้อง
              const Vector3f seen = around.eye + (at - around.eye) * ((nose.z() - around.eye.z()) / (at.z() - around.eye.z()));
              covering = std::min(covering, static_cast<double>((seen - nose).norm()));
            }
          }
        }
      }
    }
  }
  at_least("นกไม่จมเข้าหัว (1 คือผิวหัว)", inside, 1);
  at_least("ผีเสื้อห่างจากจมูก (เมตร)", covering, 0.02);
}

// อ่านกลับจากหน่วยความจำที่กล้องเสมือนของ OBS อ่าน
void test_virtual_camera() {
  std::unique_ptr<VirtualCamera> camera;
  try {
    camera = std::make_unique<VirtualCamera>();
  } catch (const std::exception& error) {
    std::printf("ข้าม กล้องเสมือน: %s\n", error.what());
    return;
  }
  bool refused = false;
  try {
    const VirtualCamera second;
  } catch (const std::exception&) {
    refused = true;
  }
  at_least("เปิดกล้องเสมือนซ้อนไม่ได้", refused, 1);

  const auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
  const cv::Size size = VirtualCamera::size();
  const double start = now();
  int sent = 0;
  while (now() - start < 1) {
    camera->pump();
    if (camera->due(now())) {
      glBindFramebuffer(GL_FRAMEBUFFER, camera->canvas());
      glDisable(GL_SCISSOR_TEST);
      glClearColor(0, 0, 1, 1);
      glClear(GL_COLOR_BUFFER_BIT);
      glEnable(GL_SCISSOR_TEST);
      glScissor(0, size.height / 2, size.width / 2, size.height / 2);  // มุมซ้ายบนสีแดง
      glClearColor(1, 0, 0, 1);
      glClear(GL_COLOR_BUFFER_BIT);
      glDisable(GL_SCISSOR_TEST);
      camera->send(now());
      ++sent;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  at_least("ส่งได้ราว 60 ภาพต่อวินาที", sent, 54);
  at_most("ส่งไม่เกิน 60 ภาพต่อวินาที", sent, 62);

  const HANDLE mapping = OpenFileMappingW(FILE_MAP_READ, FALSE, L"OBSVirtualCamVideo");
  const auto* shared = static_cast<const std::uint8_t*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
  const auto* words = reinterpret_cast<const std::uint32_t*>(shared);
  const std::uint8_t* frame = shared + words[3 + words[1] % 3] + 32;
  cv::Mat image;
  cv::cvtColor(cv::Mat(size.height * 3 / 2, size.width, CV_8UC1, const_cast<std::uint8_t*>(frame)), image, cv::COLOR_YUV2BGR_NV12);
  const auto close = [&](cv::Point at, const cv::Vec3b& wanted) { return cv::norm(image.at<cv::Vec3b>(at), wanted, cv::NORM_INF); };
  // OpenCV ถอดด้วย BT.601 สีจึงเพี้ยนเล็กน้อยจาก BT.709 ที่ส่ง
  at_most("มุมซ้ายบนสีแดง", close({200, 150}, {0, 0, 255}), 45);
  at_most("มุมขวาล่างสีน้ำเงิน", close({1000, 600}, {255, 0, 0}), 45);
  UnmapViewOfFile(shared);
  CloseHandle(mapping);
}

}  // namespace

int main(int argc, char** argv) try {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 2) throw std::invalid_argument("ใช้: test_phase7 <โฟลเดอร์โปรเจกต์>");
  test_wind();
  test_hair_inertia();
  test_critters_keep_clear();
  Gpu gpu;
  const fs::path root = argv[1];
  const GnmModel model((root / "models/gnm/gnm_head.npz").string());
  const GnmModel expressions((root / "models/gnm/gnm_openxr_head.npz").string());
  Stage stage;
  test_glasses(root, stage, FaceBuilder(model, expressions));
  test_weather(stage);
  test_critters(stage);
  test_virtual_camera();
  std::printf("ไม่ผ่านรวม %d ข้อ\n", failures);
  return failures == 0 ? 0 : 1;
} catch (const std::exception& error) {
  std::fprintf(stderr, "ผิดพลาด: %s\n", error.what());
  return 2;
}
