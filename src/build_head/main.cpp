// สร้างหัว 3D พร้อมสีผิวจากรูปหลายมุมของคนคนเดียว
// ใช้: build_head [โฟลเดอร์รูป] [โฟลเดอร์ผลลัพธ์] [--small]
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>
#include <optional>
#include <string>
#include <vector>

#include "build_head/glb.h"
#include "build_head/gpu.h"
#include "build_head/head_fitter.h"
#include "build_head/head_mesh.h"
#include "build_head/photo.h"
#include "build_head/render.h"
#include "build_head/texture.h"
#include "core/gnm_model.h"
#include "core/landmark_model.h"
#include "core/paths.h"

namespace {

namespace fs = std::filesystem;

constexpr int kPanelHeight = 480;

std::string text(const fs::path& path) {
  const std::u8string utf8 = path.u8string();
  return {utf8.begin(), utf8.end()};
}

struct Arguments {
  fs::path photos;
  fs::path output;
  bool small_only = false;
};

// รูปอยู่ใน photos/ โดยตรง หรือในโฟลเดอร์ล่าสุดที่ capture_photos สร้าง (ชื่อเป็นวันเวลา)
fs::path default_photos(const fs::path& root) {
  const fs::path folder = root / "photos";
  if (!fs::is_directory(folder) || !cloneface::list_photos(folder).empty()) return folder;
  fs::path latest = folder;
  for (const auto& entry : fs::directory_iterator(folder)) {
    if (entry.is_directory() && !cloneface::list_photos(entry.path()).empty() &&
        (latest == folder || entry.path() > latest)) {
      latest = entry.path();
    }
  }
  return latest;
}

Arguments parse(int argc, wchar_t** argv, const fs::path& root) {
  Arguments result;
  std::vector<fs::path> folders;
  for (int i = 1; i < argc; ++i) {
    const std::wstring argument = argv[i];
    if (argument == L"--small") {
      result.small_only = true;
    } else {
      folders.emplace_back(argument);
    }
  }
  if (folders.size() > 2) throw std::invalid_argument("ใช้: build_head [โฟลเดอร์รูป] [โฟลเดอร์ผลลัพธ์] [--small]");
  result.photos = !folders.empty() ? folders[0] : default_photos(root);
  result.output = folders.size() > 1 ? folders[1] : root / "head";
  return result;
}

// ย่อรูปและกล้องไปด้วยกันให้สูงเท่ากันทุกแผ่น
cloneface::Camera scaled(const cloneface::Camera& camera, double scale) {
  return {camera.focal * scale, camera.center * scale};
}

// รูปจริง | หัวทับรูป | หัวอย่างเดียว
cv::Mat comparison(const cloneface::GnmModel& model, const cv::Mat& photo, const cloneface::FittedView& view) {
  const double scale = static_cast<double>(kPanelHeight) / photo.rows;
  cv::Mat original;
  cv::resize(photo, original, {}, scale, scale, cv::INTER_AREA);
  cv::Mat overlay = original.clone();
  cv::Mat head(original.size(), CV_8UC3, cv::Scalar::all(40));
  const cloneface::Points vertices = model.vertices(view.parameters);
  cloneface::draw_head(vertices, model.triangles(), scaled(view.camera, scale), 0.6, overlay);
  cloneface::draw_head(vertices, model.triangles(), scaled(view.camera, scale), 1.0, head);
  cv::Mat row;
  cv::hconcat(std::vector<cv::Mat>{original, overlay, head}, row);
  return row;
}

// หัวหน้านิ่งมองจาก 5 มุม แถวบนมีสี แถวล่างเห็นเฉพาะรูปทรง
cv::Mat turntable(const cloneface::Gpu& gpu, const cloneface::GnmModel& model,
                  const std::vector<cloneface::HeadPart>& parts, const Eigen::VectorXf& identity) {
  const cloneface::Camera camera{2300, {240, 300}};
  std::vector<cv::Mat> colored, shaped;
  for (const float yaw : {-90.0f, -45.0f, 0.0f, 45.0f, 90.0f}) {
    cloneface::GnmParameters parameters = model.neutral();
    parameters.identity = identity;
    parameters.rotations(0, 1) = yaw * static_cast<float>(CV_PI) / 180.0f;
    parameters.translation = Eigen::RowVector3f(0, -0.26f, -1.5f);
    const cloneface::Points vertices = model.vertices(parameters);
    colored.push_back(cloneface::render_parts(gpu, parts, vertices, camera, {480, 600}));
    cv::Mat panel(600, 480, CV_8UC3, cv::Scalar::all(40));
    cloneface::draw_head(vertices, model.triangles(), camera, 1.0, panel);
    shaped.push_back(panel);
  }
  cv::Mat top, bottom, sheet;
  cv::hconcat(colored, top);
  cv::hconcat(shaped, bottom);
  cv::vconcat(top, bottom, sheet);
  return sheet;
}

std::vector<float> values(const float* data, Eigen::Index size) { return {data, data + size}; }

void save_fit(const fs::path& path, const std::vector<fs::path>& photos, const cloneface::HeadFit& fit) {
  nlohmann::json json;
  json["identity"] = values(fit.identity.data(), fit.identity.size());
  for (std::size_t i = 0; i < photos.size(); ++i) {
    const cloneface::FittedView& view = fit.views[i];
    json["views"].push_back(
        {{"photo", text(photos[i].filename())},
         {"focal", view.camera.focal},
         {"expression", values(view.parameters.expression.data(), view.parameters.expression.size())},
         {"rotations", values(view.parameters.rotations.data(), view.parameters.rotations.size())},
         {"translation", values(view.parameters.translation.data(), 3)}});
  }
  std::ofstream file(path);
  if (!(file << json.dump(1) << '\n') || !file.flush()) throw std::runtime_error("บันทึกไม่ได้: " + text(path));
}

int run(const Arguments& arguments, const fs::path& root) {
  const std::vector<fs::path> paths = cloneface::list_photos(arguments.photos);
  if (paths.empty()) throw std::runtime_error("ไม่มีรูปใน " + text(arguments.photos));
  std::cout << "ใช้รูปจาก " << text(arguments.photos) << '\n';

  const std::string metadata = (root / "models/glr_metadata.json").string();
  cloneface::LandmarkModel quick((root / "models/glr_head_small/model.tflite").string(), metadata);
  std::optional<cloneface::LandmarkModel> precise;
  if (!arguments.small_only) precise.emplace((root / "models/glr_head_large/model.tflite").string(), metadata);
  const cloneface::GnmModel model((root / "models/gnm/gnm_head.npz").string());
  const cloneface::HeadFitter fitter(model, quick.vertex_indices());

  std::vector<cv::Mat> images;
  std::vector<cloneface::Observation> observations;
  for (const fs::path& path : paths) {
    const auto start = std::chrono::steady_clock::now();
    const cloneface::Photo photo = cloneface::load_photo(path);
    cloneface::Observation observation{quick.detect(photo.image), photo.image.size(), photo.focal};
    if (precise) observation.landmarks = precise->refine(photo.image, observation.landmarks);
    const cloneface::HeadPose pose = fitter.estimate_pose(observation);
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    std::cout << text(path.filename()) << ": หัน " << cvRound(pose.yaw_degrees()) << "° เงย "
              << cvRound(pose.pitch_degrees()) << "° (" << elapsed.count() << " วินาที)" << std::endl;
    images.push_back(photo.image);
    observations.push_back(std::move(observation));
  }

  const cloneface::HeadFit fit = fitter.fit(observations);
  std::cout << "Fit " << fit.iterations << " รอบ " << fit.seconds << " วินาที, โฟกัส "
            << cvRound(fit.views[0].camera.focal) << " px\n";

  fs::create_directories(arguments.output);
  for (std::size_t i = 0; i < paths.size(); ++i) {
    const cloneface::Landmarks& landmarks = observations[i].landmarks;
    const cv::Rect2f face = cv::boundingRect(landmarks.points);
    std::cout << text(paths[i].filename()) << ": จุดคลาด " << fit.views[i].error_pixels << " px ("
              << 100.0 * fit.views[i].error_pixels / face.height << "% ของความสูงหน้า)\n";
    cloneface::save_image(arguments.output / ("compare_" + paths[i].stem().string() + ".jpg"),
                          comparison(model, images[i], fit.views[i]));
  }
  save_fit(arguments.output / "fit.json", paths, fit);

  const auto start = std::chrono::steady_clock::now();
  const cloneface::Gpu gpu;
  std::vector<cloneface::PhotoView> views;
  for (std::size_t i = 0; i < images.size(); ++i) {
    views.push_back({images[i], model.vertices(fit.views[i].parameters), fit.views[i].camera});
  }
  const cloneface::SkinTexture skin = cloneface::bake_skin(gpu, model, fit.identity, views);
  const std::vector<cloneface::HeadPart> parts = cloneface::head_parts(model, skin.image);
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  std::cout << "ใส่สีผิว " << elapsed.count() << " วินาที บน " << gpu.name() << '\n';
  cloneface::save_image(arguments.output / "head.jpg", turntable(gpu, model, parts, fit.identity));

  const cloneface::GnmModel expressions((root / "models/gnm/gnm_openxr_head.npz").string());
  cloneface::save_glb(arguments.output / "head.glb", model, expressions, fit.identity, parts);
  std::cout << "บันทึกแล้วที่ " << text(arguments.output) << " (เปิดดู head.jpg หรือเปิด head.glb ใน Blender)\n";
  return 0;
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
  SetConsoleOutputCP(CP_UTF8);
  try {
    const fs::path root = cloneface::project_root();
    return run(parse(argc, argv, root), root);
  } catch (const std::exception& error) {
    std::cerr << "ผิดพลาด: " << error.what() << '\n';
    return 1;
  }
}
