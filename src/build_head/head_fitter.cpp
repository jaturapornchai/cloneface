#include "build_head/head_fitter.h"

#include <ceres/ceres.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <opencv2/calib3d.hpp>
#include <stdexcept>
#include <string>
#include <thread>

#include "build_head/reprojection_cost.h"
#include "core/kinematics.h"

namespace cloneface {
namespace {

using RowMatrix = HeadRig::RowMatrix;

// น้ำหนักจาก make_default_face_losses ของ Google (gnm/prediction/fitter/losses)
// ทุกตัวเป็นค่าเฉลี่ยกำลังสองคูณน้ำหนัก
constexpr double kLandmarkWeight = 2.0;
constexpr double kLandmarkScale = 25000.0;  // หารด้วยเส้นทแยงกรอบหน้ากำลังสอง
// แรงกว่าของ Google (1e-3) 10 เท่า: ที่ 1e-3 ค่ารูปหน้ากระจาย 1.6-1.8 เท่าของคนทั่วไปจนผิวยับ
// ที่ 1e-2 กระจายราว 1 เท่า โดยจุดยังตรงกับรูปเท่าเดิม
constexpr double kIdentityWeight = 1e-2;
constexpr double kTeethFactor = 100.0;  // ฟันมองไม่เห็นตอนปิดปาก จึงให้อยู่ใกล้ค่าเฉลี่ย
constexpr double kExpressionWeight = 5e-2;
constexpr double kPoseWeight = 1e-1;
// ความคลาดของโฟกัสที่ยอมรับ (อัตราส่วน) เมื่อรู้จาก EXIF และเมื่อเดา
constexpr double kKnownFocalSpread = 0.03;
constexpr double kGuessedFocalSpread = 0.3;
// คูณทุกพจน์เท่ากัน เพื่อให้ขนาดตัวเลขเหมาะกับเกณฑ์หยุดของ Ceres
constexpr double kCostScale = 1e4;

double residual_scale(double weight) { return std::sqrt(2.0 * kCostScale * weight); }

bool inside(const cv::Point2f& p, const cv::Size& size) {
  return std::isfinite(p.x) && std::isfinite(p.y) && p.x >= 0 && p.y >= 0 &&
         p.x < static_cast<float>(size.width) && p.y < static_cast<float>(size.height);
}

// จุดที่โมเดลไม่มั่นใจได้น้ำหนักน้อยลงตาม 1/sqrt(sigma) จุดนอกรูปเป็นศูนย์
Eigen::VectorXd landmark_weights(const Observation& observation) {
  const Landmarks& landmarks = observation.landmarks;
  std::vector<float> sigmas;
  cv::Point2f low(1e9f, 1e9f);
  cv::Point2f high(-1e9f, -1e9f);
  for (std::size_t i = 0; i < landmarks.points.size(); ++i) {
    const cv::Point2f& p = landmarks.points[i];
    if (!inside(p, observation.image_size) || !(landmarks.sigmas[i] > 0)) continue;
    sigmas.push_back(landmarks.sigmas[i]);
    low = {std::min(low.x, p.x), std::min(low.y, p.y)};
    high = {std::max(high.x, p.x), std::max(high.y, p.y)};
  }
  if (sigmas.size() < 100) throw std::runtime_error("จุดบนหน้าที่อยู่ในรูปมีน้อยเกินไป");
  std::nth_element(sigmas.begin(), sigmas.begin() + sigmas.size() / 2, sigmas.end());
  const double median = sigmas[sigmas.size() / 2];
  const double diagonal_squared = cv::Point2d(high - low).ddot(cv::Point2d(high - low));

  Eigen::VectorXd weights = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(landmarks.points.size()));
  for (std::size_t i = 0; i < landmarks.points.size(); ++i) {
    if (!inside(landmarks.points[i], observation.image_size) || !(landmarks.sigmas[i] > 0)) continue;
    weights[static_cast<Eigen::Index>(i)] =
        kLandmarkScale * std::sqrt(median / landmarks.sigmas[i]) / diagonal_squared /
        (2.0 * static_cast<double>(sigmas.size()));
  }
  return weights;
}

// ดึงตัวแปรแต่ละช่องเข้าหาศูนย์ตามน้ำหนัก
class PriorCost final : public ceres::CostFunction {
 public:
  explicit PriorCost(const Eigen::VectorXd& weights) : scales_(weights.unaryExpr(&residual_scale)) {
    set_num_residuals(static_cast<int>(weights.size()));
    mutable_parameter_block_sizes()->push_back(static_cast<int>(weights.size()));
  }

  bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override {
    const Eigen::Index size = scales_.size();
    Eigen::Map<Eigen::VectorXd>(residuals, size) =
        scales_.cwiseProduct(Eigen::Map<const Eigen::VectorXd>(parameters[0], size));
    if (jacobians != nullptr && jacobians[0] != nullptr) {
      Eigen::Map<RowMatrix>(jacobians[0], size, size) = scales_.asDiagonal();
    }
    return true;
  }

 private:
  Eigen::VectorXd scales_;
};

Eigen::VectorXd view_prior(Eigen::Index expression_count, std::size_t view_count) {
  const auto views = static_cast<double>(view_count);
  const double pose = kPoseWeight / (3.0 * views);
  Eigen::VectorXd weights(expression_count + kRotationCount + kTranslationCount);
  weights.head(expression_count)
      .setConstant(kExpressionWeight / (static_cast<double>(expression_count) * views));
  // คอ = ท่าหัวทั้งหมด ไม่ดึงเข้าหาศูนย์ ส่วนหัวและตาดึงไว้ กันหมุนชดเชยกันเอง
  weights.segment<3>(expression_count).setZero();
  weights.segment<9>(expression_count + 3).setConstant(pose);
  weights.tail<kTranslationCount>().setZero();
  return weights;
}

double median_error(const Points& head, const std::vector<int>& vertex_indices, const Camera& camera,
                    const Observation& observation) {
  std::vector<double> distances;
  for (std::size_t i = 0; i < vertex_indices.size(); ++i) {
    const cv::Point2f& target = observation.landmarks.points[i];
    if (!inside(target, observation.image_size)) continue;
    const Eigen::Vector3d point = head.row(vertex_indices[i]).transpose().cast<double>();
    distances.push_back(cv::norm(camera.project(point) - cv::Point2d(target)));
  }
  std::nth_element(distances.begin(), distances.begin() + distances.size() / 2, distances.end());
  return distances[distances.size() / 2];
}

}  // namespace

Camera make_camera(const Observation& observation, double focal) {
  return {focal, {observation.image_size.width / 2.0, observation.image_size.height / 2.0}};
}

double initial_focal(const Observation& observation) {
  return observation.focal.value_or(
      std::max(observation.image_size.width, observation.image_size.height));
}

double HeadPose::yaw_degrees() const {
  const Eigen::Vector3d forward = rotation.col(2);
  return std::atan2(forward.x(), forward.z()) * 180.0 / std::numbers::pi;
}

double HeadPose::pitch_degrees() const {
  return std::asin(std::clamp(rotation(1, 2), -1.0, 1.0)) * 180.0 / std::numbers::pi;
}

HeadFitter::HeadFitter(const GnmModel& model, const std::vector<int>& vertex_indices)
    : model_(model), vertex_indices_(vertex_indices), rig_(model.rig(vertex_indices)) {
  if (rig_.joints.cols() != 4) throw std::runtime_error("โมเดลต้องมี 4 ข้อต่อ");
  const std::vector<std::string>& names = model.identity_names();
  identity_prior_.resize(static_cast<Eigen::Index>(names.size()));
  for (std::size_t i = 0; i < names.size(); ++i) {
    const double factor = names[i].starts_with("teeth") ? kTeethFactor : 1.0;
    identity_prior_[static_cast<Eigen::Index>(i)] =
        factor * kIdentityWeight / static_cast<double>(names.size());
  }
}

HeadPose HeadFitter::estimate_pose(const Observation& observation) const {
  if (observation.landmarks.points.size() != static_cast<std::size_t>(rig_.points.cols())) {
    throw std::invalid_argument("จำนวนจุดในรูปไม่ตรงกับที่ตั้งไว้");
  }
  const Eigen::VectorXd weights = landmark_weights(observation);
  std::vector<double> sorted(weights.data(), weights.data() + weights.size());
  std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
  const double median = sorted[sorted.size() / 2];

  // ใช้ครึ่งที่มั่นใจกว่า ซึ่งมักเป็นด้านที่กล้องเห็น
  std::vector<cv::Point3d> object;
  std::vector<cv::Point2d> image;
  for (Eigen::Index i = 0; i < weights.size(); ++i) {
    if (weights[i] == 0.0 || weights[i] < median) continue;
    object.emplace_back(rig_.points(0, i), rig_.points(1, i), rig_.points(2, i));
    image.emplace_back(observation.landmarks.points[static_cast<std::size_t>(i)]);
  }
  const Camera camera = make_camera(observation, initial_focal(observation));
  const cv::Matx33d intrinsics(camera.focal, 0, camera.center.x, 0, camera.focal, camera.center.y, 0, 0, 1);
  cv::Vec3d axis_angle;
  cv::Vec3d offset;
  if (!cv::solvePnP(object, image, intrinsics, cv::noArray(), axis_angle, offset, false, cv::SOLVEPNP_SQPNP)) {
    throw std::runtime_error("คำนวณท่าหัวไม่ได้");
  }
  // OpenCV ใช้ y ลงและมองไปทาง +z ส่วนหัว GNM ใช้ y ขึ้นและกล้องมองไปทาง -z
  const Eigen::Vector3d flip(1, -1, -1);
  HeadPose pose;
  pose.rotation = flip.asDiagonal() *
                  rotation_matrix<double>(Eigen::Vector3d(axis_angle[0], axis_angle[1], axis_angle[2]));
  pose.translation = flip.cwiseProduct(Eigen::Vector3d(offset[0], offset[1], offset[2]));
  if ((pose.rotation * rig_.points.rowwise().mean() + pose.translation).z() >= 0) {
    throw std::runtime_error("คำนวณท่าหัวไม่ได้");
  }
  return pose;
}

HeadFit HeadFitter::fit(const std::vector<Observation>& observations) const {
  if (observations.empty()) throw std::invalid_argument("ต้องมีรูปอย่างน้อยหนึ่งใบ");
  const Eigen::Index expression_count = rig_.expression_basis.cols();

  Eigen::VectorXd identity = Eigen::VectorXd::Zero(rig_.identity_basis.cols());
  double log_focal = 0;  // รูปทั้งชุดมาจากกล้องตัวเดียว จึงแก้โฟกัสร่วมกัน
  std::vector<Eigen::VectorXd> views;
  for (const Observation& observation : observations) {
    const HeadPose pose = estimate_pose(observation);
    Eigen::VectorXd view = Eigen::VectorXd::Zero(expression_count + kRotationCount + kTranslationCount);
    cv::Vec3d axis_angle;
    cv::Matx33d rotation;
    Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(rotation.val) = pose.rotation;
    cv::Rodrigues(rotation, axis_angle);
    view.segment<3>(expression_count) = Eigen::Map<const Eigen::Vector3d>(axis_angle.val);
    // หัวหมุนรอบข้อต่อคอ ไม่ใช่จุดกำเนิด
    const Eigen::Vector3d neck = rig_.joints.col(0);
    view.tail<3>() = pose.translation + pose.rotation * neck - neck;
    views.push_back(std::move(view));
  }

  ceres::Problem problem;
  auto* ordering = new ceres::ParameterBlockOrdering;
  const Eigen::VectorXd view_weights = view_prior(expression_count, observations.size());
  bool all_known = true;
  for (std::size_t i = 0; i < observations.size(); ++i) {
    const Eigen::VectorXd scales =
        (landmark_weights(observations[i]) * (kLandmarkWeight / static_cast<double>(observations.size())))
            .unaryExpr(&residual_scale);
    problem.AddResidualBlock(new ReprojectionCost(rig_, observations[i], scales), nullptr,
                             identity.data(), views[i].data(), &log_focal);
    problem.AddResidualBlock(new PriorCost(view_weights), nullptr, views[i].data());
    ordering->AddElementToGroup(views[i].data(), 0);
    all_known = all_known && observations[i].focal.has_value();
  }
  problem.AddResidualBlock(new PriorCost(identity_prior_), nullptr, identity.data());
  const double spread = all_known ? kKnownFocalSpread : kGuessedFocalSpread;
  // เบี่ยงเท่า spread มีราคาเท่ากับ identity หนึ่งช่องเบี่ยง 1 ส่วนเบี่ยงเบนมาตรฐาน
  const double focal_weight =
      kIdentityWeight / static_cast<double>(identity.size()) / (spread * spread);
  problem.AddResidualBlock(new PriorCost(Eigen::VectorXd::Constant(1, focal_weight)), nullptr, &log_focal);
  ordering->AddElementToGroup(identity.data(), 1);
  ordering->AddElementToGroup(&log_focal, 1);

  ceres::Solver::Options options;
  options.linear_solver_type = ceres::DENSE_SCHUR;
  options.linear_solver_ordering.reset(ordering);
  options.num_threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  options.max_num_iterations = 200;
  options.function_tolerance = 1e-6;
  options.logging_type = ceres::SILENT;
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
  if (!summary.IsSolutionUsable()) throw std::runtime_error("Fit ไม่สำเร็จ: " + summary.message);

  HeadFit result;
  result.identity = identity.cast<float>();
  result.iterations = static_cast<int>(summary.iterations.size());
  result.seconds = summary.total_time_in_seconds;
  for (std::size_t i = 0; i < observations.size(); ++i) {
    FittedView view;
    view.parameters = model_.neutral();
    view.parameters.identity = result.identity;
    view.parameters.expression = views[i].head(expression_count).cast<float>();
    for (int j = 0; j < 4; ++j) {
      view.parameters.rotations.row(j) =
          views[i].segment<3>(expression_count + 3 * j).cast<float>().transpose();
    }
    view.parameters.translation = views[i].tail<3>().cast<float>().transpose();
    view.camera = make_camera(observations[i], initial_focal(observations[i]) * std::exp(log_focal));
    view.error_pixels =
        median_error(model_.vertices(view.parameters), vertex_indices_, view.camera, observations[i]);
    result.views.push_back(std::move(view));
  }
  return result;
}

}  // namespace cloneface
