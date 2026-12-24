#include "build_head/reprojection_cost.h"

#include <ceres/jet.h>

#include <algorithm>
#include <cmath>

#include "core/kinematics.h"

namespace cloneface {

using RowMatrix = HeadRig::RowMatrix;

ReprojectionCost::ReprojectionCost(const HeadRig& rig, const Observation& observation,
                                   const Eigen::VectorXd& scales)
    : rig_(rig), observation_(observation), scales_(scales) {
  set_num_residuals(static_cast<int>(2 * rig.points.cols()));
  mutable_parameter_block_sizes()->push_back(static_cast<int>(rig.identity_basis.cols()));
  mutable_parameter_block_sizes()->push_back(static_cast<int>(rig.expression_basis.cols()) +
                                             kRotationCount + kTranslationCount);
  mutable_parameter_block_sizes()->push_back(1);
}

bool ReprojectionCost::Evaluate(double const* const* parameters, double* residuals,
                                double** jacobians) const {
  // อนุพันธ์ของการแปลงข้อต่อเทียบกับการหมุน (0-11) และตำแหน่งข้อต่อ (12-23)
  using Jet = ceres::Jet<double, 2 * kRotationCount>;
  using Derivatives = Eigen::Matrix<double, 3, 2 * kRotationCount>;

  const Eigen::Index id_count = rig_.identity_basis.cols();
  const Eigen::Index ex_count = rig_.expression_basis.cols();
  const Eigen::Index view_count = ex_count + kRotationCount + kTranslationCount;
  const Eigen::Map<const Eigen::VectorXd> identity(parameters[0], id_count);
  const Eigen::Map<const Eigen::VectorXd> expression(parameters[1], ex_count);
  const double* rotation = parameters[1] + ex_count;
  const Eigen::Map<const Eigen::Vector3d> translation(rotation + kRotationCount);
  const Camera camera = make_camera(observation_, initial_focal(observation_) * std::exp(parameters[2][0]));

  const Eigen::VectorXd offsets =
      rig_.identity_basis * identity + rig_.expression_basis * expression;
  const Eigen::VectorXd joint_offsets = rig_.joint_identity_basis * identity;

  JointColumns<Jet> joints(3, 4);
  JointColumns<Jet> rotations(3, 4);
  for (int j = 0; j < 4; ++j) {
    for (int k = 0; k < 3; ++k) {
      const int index = 3 * j + k;
      rotations(k, j) = Jet(rotation[index], index);
      joints(k, j) = Jet(rig_.joints(k, j) + joint_offsets[index], kRotationCount + index);
    }
  }
  const std::vector<JointTransform<Jet>> transforms =
      joint_transforms<Jet>(joints, rotations, rig_.joint_parents);

  const bool wants_jacobian = jacobians != nullptr;
  for (Eigen::Index i = 0; i < rig_.points.cols(); ++i) {
    if (scales_[i] == 0.0) {
      residuals[2 * i] = residuals[2 * i + 1] = 0.0;
      if (wants_jacobian) clear_rows(i, id_count, view_count, jacobians);
      continue;
    }
    const Eigen::Vector3d bind = rig_.points.col(i) + offsets.segment<3>(3 * i);
    Eigen::Vector3d position = translation;
    Eigen::Matrix3d blended = Eigen::Matrix3d::Zero();
    Derivatives joint_derivatives = Derivatives::Zero();
    for (int j = 0; j < 4; ++j) {
      const double weight = rig_.skinning_weights(j, i);
      if (weight == 0.0) continue;
      const JointTransform<Jet>& t = transforms[static_cast<std::size_t>(j)];
      for (int row = 0; row < 3; ++row) {
        Jet value = t(row, 3);
        for (int col = 0; col < 3; ++col) {
          value += t(row, col) * bind[col];
          blended(row, col) += weight * t(row, col).a;
        }
        position[row] += weight * value.a;
        joint_derivatives.row(row) += weight * value.v.transpose();
      }
    }
    if (position.z() > -1e-3) return false;  // หัวหลุดไปหลังกล้อง

    const cv::Point2d projected = camera.project(position);
    const cv::Point2f& target = observation_.landmarks.points[static_cast<std::size_t>(i)];
    residuals[2 * i] = scales_[i] * (projected.x - target.x);
    residuals[2 * i + 1] = scales_[i] * (projected.y - target.y);
    if (!wants_jacobian) continue;

    Eigen::Matrix<double, 2, 3, Eigen::RowMajor> projection;
    const double depth = position.z();
    projection << -camera.focal / depth, 0, camera.focal * position.x() / (depth * depth),  //
        0, camera.focal / depth, -camera.focal * position.y() / (depth * depth);
    projection *= scales_[i];
    const Eigen::Matrix<double, 2, 3> by_bind = projection * blended;
    const Eigen::Matrix<double, 2, 2 * kRotationCount> by_joint = projection * joint_derivatives;

    if (jacobians[0] != nullptr) {
      Eigen::Map<RowMatrix>(jacobians[0], num_residuals(), id_count).middleRows<2>(2 * i).noalias() =
          by_bind * rig_.identity_basis.middleRows<3>(3 * i) +
          by_joint.rightCols<kRotationCount>() * rig_.joint_identity_basis;
    }
    if (jacobians[1] != nullptr) {
      auto rows = Eigen::Map<RowMatrix>(jacobians[1], num_residuals(), view_count).middleRows<2>(2 * i);
      rows.leftCols(ex_count).noalias() = by_bind * rig_.expression_basis.middleRows<3>(3 * i);
      rows.middleCols<kRotationCount>(ex_count) = by_joint.leftCols<kRotationCount>();
      rows.rightCols<kTranslationCount>() = projection;
    }
    if (jacobians[2] != nullptr) {
      jacobians[2][2 * i] = scales_[i] * (projected.x - camera.center.x);
      jacobians[2][2 * i + 1] = scales_[i] * (projected.y - camera.center.y);
    }
  }
  return true;
}

void ReprojectionCost::clear_rows(Eigen::Index i, Eigen::Index id_count, Eigen::Index view_count,
                                  double** jacobians) const {
  const Eigen::Index sizes[] = {id_count, view_count, 1};
  for (int block = 0; block < 3; ++block) {
    if (jacobians[block] == nullptr) continue;
    std::fill_n(jacobians[block] + 2 * i * sizes[block], 2 * sizes[block], 0.0);
  }
}

}  // namespace cloneface
