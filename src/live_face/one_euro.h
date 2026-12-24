#pragma once

#include <Eigen/Core>
#include <numbers>

namespace cloneface {

// One Euro filter: นิ่งเมื่อค่าแทบไม่เปลี่ยน ตามทันเมื่อขยับเร็ว
struct OneEuro {
  float min_cutoff, beta;
  Eigen::ArrayXf value{}, speed{};

  const Eigen::ArrayXf& operator()(const Eigen::ArrayXf& x, float dt) {
    if (value.size() != x.size()) {
      value = x;
      speed = Eigen::ArrayXf::Zero(x.size());
      return value;
    }
    const float turn = 2 * std::numbers::pi_v<float> * dt;
    speed += turn / (turn + 1) * ((x - value) / dt - speed);
    const Eigen::ArrayXf rate = turn * (min_cutoff + beta * speed.abs());
    value += rate / (rate + 1) * (x - value);
    return value;
  }
  void reset() { value.resize(0); }
};

}  // namespace cloneface
