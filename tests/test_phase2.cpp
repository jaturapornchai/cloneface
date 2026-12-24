// Fit หัวจำลองที่รู้คำตอบ: สุ่มหัว ฉายเป็นหลายมุม ใส่ความคลาด แล้วดูว่าได้รูปทรงเดิมกลับมา
#include <windows.h>

#include <ceres/gradient_checker.h>

#include <Eigen/Geometry>
#include <Eigen/SVD>
#include <cmath>
#include <exception>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include "build_head/head_fitter.h"
#include "build_head/photo.h"
#include "build_head/reprojection_cost.h"
#include "capture/framing.h"
#include "capture/shot_guide.h"

namespace {

// เกณฑ์ตั้งไว้ก่อนรันครั้งแรก วัดที่ผิวหน้า (hockey_mask) หลังจัดขนาดและตำแหน่งให้ตรงกัน
constexpr double kMaxMeanErrorMm = 1.0;
constexpr double kMinImprovement = 3.0;  // ต้องใกล้กว่าหัวค่าเฉลี่ยอย่างน้อยกี่เท่า

constexpr double kTrueFocal = 1500;  // โปรแกรมจะเริ่มเดาที่ 1280
const cv::Size kImageSize(1280, 720);

struct Angle {
  double yaw;
  double pitch;
};
const std::vector<Angle> kAngles = {{0, 0}, {-30, 0}, {30, 0}, {-60, 0}, {60, 0}, {0, 15}, {0, -15}};

struct Scenario {
  std::string name;
  unsigned seed;
  double noise_pixels;      // จุดที่กล้องเห็น
  double hidden_multiplier; // จุดที่ถูกบังคลาดมากกว่ากี่เท่า
  float expression_scale;
};

std::vector<int> landmark_vertices(const std::string& root) {
  std::ifstream file(root + "/models/glr_metadata.json");
  return nlohmann::json::parse(file).at("signatures").at(0).at("tasks").at(0).at("landmarks")
      .at("landmark_indices").get<std::vector<int>>();
}

Eigen::VectorXf random_vector(Eigen::Index size, float scale, std::mt19937& random) {
  std::normal_distribution<float> normal(0, scale);
  return Eigen::VectorXf::NullaryExpr(size, [&] { return normal(random); });
}

// ทิศที่ผิวหันออก เฉลี่ยจากสามเหลี่ยมรอบจุด
cloneface::Points normals_of(const cloneface::Points& vertices, const std::vector<std::int32_t>& triangles) {
  cloneface::Points normals = cloneface::Points::Zero(vertices.rows(), 3);
  for (std::size_t t = 0; t < triangles.size(); t += 3) {
    const Eigen::RowVector3f a = vertices.row(triangles[t]);
    const Eigen::RowVector3f b = vertices.row(triangles[t + 1]);
    const Eigen::RowVector3f c = vertices.row(triangles[t + 2]);
    const Eigen::RowVector3f normal = (b - a).cross(c - a);
    for (int k = 0; k < 3; ++k) normals.row(triangles[t + k]) += normal;
  }
  return normals;
}

cloneface::Observation photograph(const cloneface::GnmModel& model, const std::vector<int>& landmarks,
                                  const Eigen::VectorXf& identity, const Angle& angle,
                                  const Scenario& scenario, std::mt19937& random) {
  constexpr float kRadians = std::numbers::pi_v<float> / 180.0f;
  cloneface::GnmParameters parameters = model.neutral();
  parameters.identity = identity;
  parameters.expression =
      random_vector(parameters.expression.size(), scenario.expression_scale, random);
  const Eigen::AngleAxisf turn(
      Eigen::AngleAxisf(static_cast<float>(angle.yaw) * kRadians, Eigen::Vector3f::UnitY()) *
      Eigen::AngleAxisf(static_cast<float>(-angle.pitch) * kRadians, Eigen::Vector3f::UnitX()));
  parameters.rotations.row(0) = (turn.axis() * turn.angle()).transpose();
  parameters.translation = Eigen::RowVector3f(0.02f, -0.28f, -0.85f);
  const cloneface::Points vertices = model.vertices(parameters);
  const cloneface::Points normals = normals_of(vertices, model.triangles());

  const cloneface::Camera camera{kTrueFocal, {kImageSize.width / 2.0, kImageSize.height / 2.0}};
  std::normal_distribution<double> normal(0, 1);
  cloneface::Observation result;
  result.image_size = kImageSize;
  for (const int v : landmarks) {
    const bool visible = normals.row(v).dot(vertices.row(v)) < 0;
    const double sigma = scenario.noise_pixels * (visible ? 1.0 : scenario.hidden_multiplier);
    const cv::Point2d point = camera.project(vertices.row(v).transpose().cast<double>());
    result.landmarks.points.emplace_back(static_cast<float>(point.x + sigma * normal(random)),
                                         static_cast<float>(point.y + sigma * normal(random)));
    result.landmarks.sigmas.push_back(static_cast<float>(std::max(sigma, 0.01)));
  }
  return result;
}

cloneface::Points neutral_head(const cloneface::GnmModel& model, const Eigen::VectorXf& identity) {
  cloneface::GnmParameters parameters = model.neutral();
  parameters.identity = identity;
  return model.vertices(parameters);
}

// ระยะเฉลี่ย (มม.) หลังหมุน เลื่อน และย่อขยายให้ทับกันที่สุด เพราะรูปถ่ายบอกขนาดจริงไม่ได้
double surface_error(const cloneface::Points& actual, const cloneface::Points& expected,
                     const std::vector<int>& region) {
  Eigen::Matrix3Xf from(3, region.size());
  Eigen::Matrix3Xf to(3, region.size());
  for (std::size_t i = 0; i < region.size(); ++i) {
    from.col(static_cast<Eigen::Index>(i)) = actual.row(region[i]).transpose();
    to.col(static_cast<Eigen::Index>(i)) = expected.row(region[i]).transpose();
  }
  const Eigen::Matrix4f transform = Eigen::umeyama(from, to, true);
  const Eigen::Matrix3Xf aligned = (transform * from.colwise().homogeneous()).topRows<3>();
  return (aligned - to).colwise().norm().mean() * 1000.0;
}

bool run(const cloneface::GnmModel& model, const std::vector<int>& landmarks, const Scenario& scenario) {
  std::mt19937 random(scenario.seed);
  const Eigen::VectorXf identity = random_vector(model.neutral().identity.size(), 1.0f, random);
  std::vector<cloneface::Observation> photos;
  for (const Angle& angle : kAngles) {
    photos.push_back(photograph(model, landmarks, identity, angle, scenario, random));
  }

  const cloneface::HeadFit fit = cloneface::HeadFitter(model, landmarks).fit(photos);
  const std::vector<int> face = model.group("hockey_mask");
  const cloneface::Points expected = neutral_head(model, identity);
  const double error = surface_error(neutral_head(model, fit.identity), expected, face);
  const double baseline = surface_error(neutral_head(model, model.neutral().identity), expected, face);
  const bool passed = error <= kMaxMeanErrorMm && baseline / error >= kMinImprovement;
  std::cout << (passed ? "ผ่าน    " : "ไม่ผ่าน  ") << scenario.name << ": คลาดเฉลี่ย " << error
            << " มม. (หัวค่าเฉลี่ย " << baseline << " มม.), โฟกัส " << fit.views[0].camera.focal << "/"
            << kTrueFocal << ", " << fit.iterations << " รอบ " << fit.seconds << " วินาที\n";
  return passed;
}

// อนุพันธ์ที่ผิดทำให้ fit ช้าหรือหยุดผิดที่โดยไม่แจ้ง error จึงเทียบกับค่าเชิงตัวเลขตรงๆ
bool gradients_match(const cloneface::GnmModel& model, const std::vector<int>& landmarks) {
  std::mt19937 random(9);
  const Scenario scenario{"", 0, 1.0, 4.0, 0.3f};
  std::vector<int> some;
  for (std::size_t i = 0; i < landmarks.size(); i += 6) some.push_back(landmarks[i]);
  const cloneface::HeadRig rig = model.rig(some);
  const Eigen::VectorXf identity = random_vector(model.neutral().identity.size(), 1.0f, random);
  const cloneface::Observation photo = photograph(model, some, identity, {30, 10}, scenario, random);
  Eigen::VectorXd scales = Eigen::VectorXd::Ones(static_cast<Eigen::Index>(some.size()));
  scales[0] = 0;  // จุดที่ไม่ใช้ต้องได้อนุพันธ์เป็นศูนย์
  const cloneface::ReprojectionCost cost(rig, photo, scales);

  Eigen::VectorXd shape = random_vector(rig.identity_basis.cols(), 1.0f, random).cast<double>();
  Eigen::VectorXd view(rig.expression_basis.cols() + 15);
  view.head(rig.expression_basis.cols()) =
      random_vector(rig.expression_basis.cols(), 0.3f, random).cast<double>();
  view.tail<15>() << -0.2, 0.5, 0.05, 0.1, -0.05, 0.02, 0, 0, 0, 0.1, 0.2, 0, 0.02, -0.28, -0.85;
  double log_focal = 0.1;
  const std::vector<double*> blocks = {shape.data(), view.data(), &log_focal};

  const ceres::GradientChecker checker(&cost, nullptr, ceres::NumericDiffOptions{});
  ceres::GradientChecker::ProbeResults results;
  checker.Probe(blocks.data(), 1e-6, &results);
  if (!results.return_value || results.jacobians.size() != blocks.size()) {
    std::cout << "ไม่ผ่าน  คำนวณอนุพันธ์ไม่ได้\n";
    return false;
  }
  double worst = 0;
  for (std::size_t b = 0; b < blocks.size(); ++b) {
    const double size = results.numeric_jacobians[b].cwiseAbs().maxCoeff();
    const double error = (results.jacobians[b] - results.numeric_jacobians[b]).cwiseAbs().maxCoeff();
    worst = std::max(worst, error / size);
  }
  const bool passed = worst <= 1e-6;
  std::cout << (passed ? "ผ่าน    " : "ไม่ผ่าน  ") << "อนุพันธ์คลาดจากค่าเชิงตัวเลขมากสุด " << worst
            << " ของค่าสูงสุด\n";
  return passed;
}

bool report(bool passed, const std::string& name) {
  std::cout << (passed ? "ผ่าน    " : "ไม่ผ่าน  ") << name << '\n';
  return passed;
}

// จำลองคนนั่งหน้ากล้องที่ตั้งสูงกว่าตา 10 องศา ทำตามคำสั่งทีละมุม
bool guide_works() {
  using Action = cloneface::ShotGuide::Action;
  cloneface::ShotGuide guide;
  double time = 0;
  bool passed = true;
  for (std::size_t shot = 0; shot < guide.count(); ++shot) {
    const double yaw = guide.current().yaw + 3;
    const double pitch = guide.current().pitch - 10;
    // ขยับผ่านมุมเร็วๆ ต้องไม่ถ่าย
    for (int i = 0; i < 60; ++i, time += 0.033) {
      passed = guide.update({time, yaw + (i % 2 == 0 ? 0 : 40), pitch, 1.0}) != Action::kSaveKept && passed;
    }
    // นิ่ง: เก็บเฟรมคมที่สุด แล้วบันทึกเมื่อครบเวลา
    bool kept_sharpest = false;
    bool saved = false;
    for (int i = 0; i < 60 && !saved; ++i, time += 0.033) {
      const Action action = guide.update({time, yaw, pitch, i == 10 ? 9.0 : 5.0});
      if (i == 10) kept_sharpest = action == Action::kKeepFrame;
      if (i > 10 && action == Action::kKeepFrame) kept_sharpest = false;
      saved = action == Action::kSaveKept;
    }
    passed = passed && kept_sharpest && saved && guide.index() == shot + 1;
  }
  return report(passed && guide.finished(), "ตัวนำถ่ายรูปถ่ายครบทุกมุมเฉพาะตอนนิ่ง");
}

// คนกะมุม 60° ไม่แม่น: วัดได้ 41° หน้าเงยไป 15° และส่ายเล็กน้อย ต้องยังถ่ายได้ แต่ 35° ต้องไม่ถ่าย
bool guide_accepts_rough_side_turn() {
  using Action = cloneface::ShotGuide::Action;
  cloneface::ShotGuide guide;
  double time = 0;
  const auto hold = [&](double yaw, double pitch) {
    for (int i = 0; i < 60; ++i, time += 0.033) {
      if (guide.update({time, yaw + (i % 2) * 4.0, pitch, 1.0}) == Action::kSaveKept) return true;
    }
    return false;
  };
  const bool passed = hold(0, 0) && hold(28, 0) && !hold(35, 0) && hold(41, 15) && guide.index() == 3;
  return report(passed, "หันข้างไม่ถึง 60° พอดีก็ถ่ายได้");
}

// คอพ้นขอบล่างต้องถ่ายได้ แต่คางหรือหน้าผากพ้นขอบต้องเตือน
bool framing_works(const cloneface::GnmModel& model, const std::vector<int>& landmarks) {
  const cloneface::Points head = model.vertices(model.neutral());
  const cloneface::FaceFraming framing(model, landmarks);
  // ฉายตรงๆ ให้ความสูงแนวตั้ง top ถึง bottom (เมตร) เต็มภาพพอดี
  const auto problem = [&](float top, float bottom) {
    const float scale = static_cast<float>(kImageSize.height) / (top - bottom);
    cloneface::Landmarks points;
    for (const int v : landmarks) {
      points.points.emplace_back(kImageSize.width / 2.0f + head(v, 0) * scale, (top - head(v, 1)) * scale);
    }
    return cloneface::placement_problem(framing.face_box(points), kImageSize);
  };
  const float chin = 0.185f;  // ขอบล่างของจุดบนคาง จุดบนคอลงไปถึง 0.10
  const bool passed = problem(0.42f, 0.09f).empty() && problem(0.42f, chin - 0.01f).empty() &&
                      !problem(0.42f, chin + 0.02f).empty() && !problem(0.33f, 0.09f).empty() &&
                      !problem(1.5f, -1.0f).empty();
  return report(passed, "คอพ้นขอบภาพถ่ายได้ แต่หน้าพ้นขอบหรือเล็กเกินไปต้องเตือน");
}

// EXIF แบบ little และ big endian ที่บอกโฟกัส 26 มม. และไฟล์ที่ถูกตัดกลางทาง
bool exif_works() {
  const std::vector<unsigned char> little = {
      'I', 'I', 42, 0, 8, 0, 0, 0,                                         //
      1, 0, 0x69, 0x87, 4, 0, 1, 0, 0, 0, 26, 0, 0, 0, 0, 0, 0, 0,         //
      1, 0, 0x05, 0xA4, 3, 0, 1, 0, 0, 0, 26, 0, 0, 0, 0, 0, 0, 0};
  const std::vector<unsigned char> big = {
      'M', 'M', 0, 42, 0, 0, 0, 8,                                         //
      0, 1, 0x87, 0x69, 0, 4, 0, 0, 0, 1, 0, 0, 0, 26, 0, 0, 0, 0,         //
      0, 1, 0xA4, 0x05, 0, 3, 0, 0, 0, 1, 0, 26, 0, 0, 0, 0, 0, 0};
  bool passed = cloneface::focal_35mm(little) == 26.0 && cloneface::focal_35mm(big) == 26.0;
  for (std::size_t size = 0; size < 38; ++size) {
    passed = passed && !cloneface::focal_35mm({little.begin(), little.begin() + size}).has_value();
  }
  return report(passed, "อ่านโฟกัสจาก EXIF และไม่พังกับไฟล์ที่ขาด");
}

}  // namespace

int main(int argc, char** argv) {
  SetConsoleOutputCP(CP_UTF8);
  if (argc != 2) {
    std::cerr << "ใช้: test_phase2 <โฟลเดอร์โปรเจกต์>\n";
    return 2;
  }
  try {
    const std::string root = argv[1];
    const cloneface::GnmModel model(root + "/models/gnm/gnm_head.npz");
    const std::vector<int> landmarks = landmark_vertices(root);
    bool passed = guide_works();
    passed = guide_accepts_rough_side_turn() && passed;
    passed = exif_works() && passed;
    passed = framing_works(model, landmarks) && passed;
    passed = gradients_match(model, landmarks) && passed;
    for (const Scenario& scenario : std::vector<Scenario>{
             {"จุดแม่นเป๊ะ หน้านิ่ง", 1, 0.0, 1.0, 0.0f},
             {"จุดคลาด 1 px สีหน้าเปลี่ยนเล็กน้อย หัวที่ 1", 2, 1.0, 4.0, 0.3f},
             {"จุดคลาด 1 px สีหน้าเปลี่ยนเล็กน้อย หัวที่ 2", 3, 1.0, 4.0, 0.3f},
             {"จุดคลาด 1 px สีหน้าเปลี่ยนเล็กน้อย หัวที่ 3", 4, 1.0, 4.0, 0.3f}}) {
      passed = run(model, landmarks, scenario) && passed;
    }
    return passed ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "ผิดพลาด: " << error.what() << '\n';
    return 1;
  }
}
