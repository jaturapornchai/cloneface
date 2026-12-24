#include "live_face/gaze.h"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>

#include "live_face/noise.h"

namespace cloneface {
namespace {

// คนดูที่เยื้องไปเกินมุมนี้ (เรเดียน) คือกำลังหมุนดูตัวละคร ไม่ใช่คนที่ตัวละครคุยด้วย
constexpr float kFollow = 0.21f, kIgnore = 0.42f;
constexpr float kNearest = 0.45f;  // ใกล้กว่านี้ตาจะเหล่
constexpr float kMostCrossed = 0.09f;

}  // namespace

void focus_eyes(ActorPose& pose, const Eigen::Matrix<float, 3, kJointCount>& joints,
                const std::vector<std::int32_t>& parents, const Eigen::Vector3f& camera) {
  const std::vector<JointTransform<float>> transforms = joint_transforms<float>(joints, pose.rotations, parents);
  const auto center = [&](int joint) -> Eigen::Vector3f {
    const auto& transform = transforms[static_cast<std::size_t>(joint)];
    return transform.leftCols<3>() * joints.col(joint) + transform.col(3) + pose.sway;
  };
  const Eigen::Vector3f middle = (center(kLeftEye) + center(kRightEye)) / 2;
  const Eigen::Vector3f viewer = camera - middle;
  const float distance = std::max(viewer.norm(), kNearest);
  const float aside = std::acos(std::clamp(viewer.normalized().z(), -1.0f, 1.0f));
  const Eigen::Quaternionf to_viewer = Eigen::Quaternionf::Identity().slerp(
      1 - smooth(kFollow, kIgnore, aside), Eigen::Quaternionf::FromTwoVectors(Eigen::Vector3f::UnitZ(), viewer));
  const Eigen::Matrix3f head = transforms[kHead].leftCols<3>();
  for (const int eye : {static_cast<int>(kLeftEye), static_cast<int>(kRightEye)}) {
    const Eigen::Vector3f ahead = to_viewer * (transforms[static_cast<std::size_t>(eye)].leftCols<3>() * Eigen::Vector3f::UnitZ());
    const Eigen::Vector3f wanted = (middle + distance * ahead - center(eye)).normalized();
    Eigen::AngleAxisf crossing(Eigen::Quaternionf::FromTwoVectors(ahead, wanted));
    crossing.angle() = std::min(crossing.angle(), kMostCrossed);
    const Eigen::Vector3f local = head.transpose() * (crossing * ahead);
    // ตากลอกซ้ายขวาแล้วขึ้นลง ไม่บิดรอบแกนสายตา
    const float yaw = std::atan2(local.x(), local.z()), pitch = -std::asin(std::clamp(local.y(), -1.0f, 1.0f));
    const Eigen::AngleAxisf turn(Eigen::AngleAxisf(yaw, Eigen::Vector3f::UnitY()) * Eigen::AngleAxisf(pitch, Eigen::Vector3f::UnitX()));
    pose.rotations.col(eye) = turn.angle() * turn.axis();
  }
}

}  // namespace cloneface
