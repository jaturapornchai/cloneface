#pragma once

#include <Eigen/Core>
#include <vector>

#include "live_face/actor_pose.h"

namespace cloneface {

// ปรับตาสองข้างให้เล็งจุดเดียวกันที่ระยะของคนดู ตาที่ขนานกันดูเหมือนมองทะลุคนดูไป
// ตามองตรงหมายถึงมองคนดู camera คือตำแหน่งของคนดูในฉาก
void focus_eyes(ActorPose& pose, const Eigen::Matrix<float, 3, kJointCount>& joints,
                const std::vector<std::int32_t>& parents, const Eigen::Vector3f& camera);

}  // namespace cloneface
