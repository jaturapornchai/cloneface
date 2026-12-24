#pragma once

#include <Eigen/Core>
#include <cmath>
#include <cstdint>
#include <vector>

namespace cloneface {

// ค่าต่อข้อต่อเป็นคอลัมน์ (x, y, z)
template <typename T>
using JointColumns = Eigen::Matrix<T, 3, Eigen::Dynamic>;
// การแปลง 3x4 (หมุน | เลื่อน) จากตำแหน่งก่อนหมุนไปตำแหน่งจริง
template <typename T>
using JointTransform = Eigen::Matrix<T, 3, 4>;

// ใช้กับชนิดที่คำนวณอนุพันธ์ได้ จึงเลี่ยงรากที่สองเมื่อมุมใกล้ศูนย์
template <typename T>
Eigen::Matrix<T, 3, 3> rotation_matrix(const Eigen::Matrix<T, 3, 1>& axis_angle) {
  using std::cos;
  using std::sin;
  using std::sqrt;
  Eigen::Matrix<T, 3, 3> cross;
  cross << T(0), -axis_angle.z(), axis_angle.y(),  //
      axis_angle.z(), T(0), -axis_angle.x(),       //
      -axis_angle.y(), axis_angle.x(), T(0);
  const Eigen::Matrix<T, 3, 3> identity = Eigen::Matrix<T, 3, 3>::Identity();
  const T squared = axis_angle.squaredNorm();
  if (squared < T(1e-12)) return identity + cross;
  const T angle = sqrt(squared);
  return identity + cross * (sin(angle) / angle) +
         (cross * cross) * ((T(1) - cos(angle)) / squared);
}

// ไล่จากข้อต่อแม่ (คอ) ไปข้อต่อลูก (ตา) ข้อต่อแม่ต้องมาก่อนลูกเสมอ
template <typename T>
std::vector<JointTransform<T>> joint_transforms(const JointColumns<T>& joints,
                                                const JointColumns<T>& rotations,
                                                const std::vector<std::int32_t>& parents) {
  std::vector<JointTransform<T>> result;
  result.reserve(parents.size());
  for (Eigen::Index j = 0; j < joints.cols(); ++j) {
    const Eigen::Matrix<T, 3, 1> joint = joints.col(j);
    Eigen::Matrix<T, 3, 3> rotation = rotation_matrix<T>(rotations.col(j));
    Eigen::Matrix<T, 3, 1> position = joint;
    if (j > 0) {
      const JointTransform<T>& parent =
          result[static_cast<std::size_t>(parents[static_cast<std::size_t>(j)])];
      const Eigen::Matrix<T, 3, 3> parent_rotation = parent.template leftCols<3>();
      rotation = (parent_rotation * rotation).eval();
      position = parent_rotation * joint + parent.col(3);
    }
    JointTransform<T> transform;
    transform.template leftCols<3>() = rotation;
    transform.col(3) = position - rotation * joint;
    result.push_back(transform);
  }
  return result;
}

}  // namespace cloneface
