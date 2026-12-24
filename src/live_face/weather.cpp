#include "live_face/weather.h"

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace cloneface {
namespace {

const std::array<std::pair<const wchar_t*, Weather>, 5>& kinds() {
  static const std::array<std::pair<const wchar_t*, Weather>, 5> all = {{
      {L"แจ่มใส", {0.16f, 0, 0, 0, false}},
      {L"ลมแรง", {0.72f, 0, 0, 0.25f, false}},
      {L"ฝนตก", {0.30f, 0.6f, 0, 0.75f, false}},
      {L"หิมะตก", {0.24f, 0, 1, 0.6f, false}},
      {L"พายุฝน", {1.0f, 1, 0, 1, true}},
  }};
  return all;
}

Eigen::Vector3f limited(const Eigen::Vector3f& value, float most) {
  const float length = value.norm();
  return length > most ? Eigen::Vector3f(value * (most / length)) : value;
}

}  // namespace

std::size_t weather_count() { return kinds().size(); }
std::wstring weather_name(std::size_t index) { return kinds().at(index).first; }
const Weather& weather(std::size_t index) { return kinds().at(index).second; }

Eigen::Vector3f wind_at(float strength, double seconds) {
  // คลื่นหลายความถี่ที่ไม่ลงตัวกัน ลมจึงไม่ซ้ำเป็นจังหวะ
  const auto wave = [seconds](double speed, double phase) { return static_cast<float>(std::sin(seconds * speed + phase)); };
  const float gust = 0.62f + 0.20f * wave(0.53, 0.4) + 0.12f * wave(1.27, 2.1) + 0.06f * wave(2.91, 4.4);
  const float turn = 0.25f * wave(0.31, 1.0) + 0.12f * wave(0.83, 3.0);
  return Eigen::Vector3f(-std::cos(turn), 0.04f, -0.35f + std::sin(turn)).normalized() * strength * gust;
}

float lightning_at(double seconds) {
  constexpr double kEvery = 9;
  const double turn = std::floor(seconds / kEvery), random = std::sin(turn * 12.9898) * 43758.5453;
  const double since = seconds - turn * kEvery - 2 - 5 * (random - std::floor(random));
  return since < 0 ? 0.0f : static_cast<float>(std::min(1.0, since / 0.06) * std::exp(-since * 4.5));
}

void HairInertia::follow(const Eigen::Matrix3f& rotation, const Eigen::Vector3f& position, double seconds) {
  const double passed = seconds - seconds_;
  if (passed == 0) return;
  const bool jumped = seconds_ < 0 || passed < 0 || passed > 0.5;
  seconds_ = seconds;
  const Eigen::AngleAxisf turned(Eigen::Matrix3f(rotation_ * rotation.transpose()));
  const Eigen::Vector3f lag = turned.angle() * turned.axis(), left = position_ - position;
  rotation_ = rotation;
  position_ = position;
  if (jumped) {
    swing_.setZero();
    swing_speed_.setZero();
    twist_.setZero();
    twist_speed_.setZero();
    return;
  }
  swing_ += left;
  twist_ += lag;
  constexpr float kStiffness = 130, kDamping = 9;  // แกว่งราว 1.7 รอบต่อวินาทีแล้วค่อยๆ หยุด
  const int steps = std::max(1, static_cast<int>(std::ceil(passed / 0.008)));
  const float dt = static_cast<float>(passed) / static_cast<float>(steps);
  for (int i = 0; i < steps; ++i) {
    swing_speed_ += (-kStiffness * swing_ - kDamping * swing_speed_) * dt;
    swing_ += swing_speed_ * dt;
    twist_speed_ += (-kStiffness * twist_ - kDamping * twist_speed_) * dt;
    twist_ += twist_speed_ * dt;
  }
  swing_ = limited(swing_, 0.06f);
  twist_ = limited(twist_, 0.7f);
}

}  // namespace cloneface
