#include "capture/shot_guide.h"

#include <algorithm>
#include <cmath>
#include <format>

namespace cloneface {
namespace {

constexpr double kTolerance = 10;        // องศา
constexpr double kSideTolerance = 15;    // หันข้างมาก กะมุมยากและมองจอไม่ถนัด จึงยอมกว้างขึ้น
constexpr double kSideYaw = 45;
constexpr double kFrontPitchLimit = 25;  // กล้องสูงหรือต่ำกว่าตาได้เท่านี้
constexpr double kStillDegrees = 5;      // ขยับเกินนี้ถือว่ายังไม่นิ่ง
constexpr double kHoldSeconds = 1.0;

double yaw_tolerance(const Shot& shot) { return std::abs(shot.yaw) > kSideYaw ? kSideTolerance : kTolerance; }

}  // namespace

// มุมที่วัดได้ต่ำกว่ามุมจริงราว 3-5° รูปข้าง 60° จึงตั้งเป้าที่ 55°
ShotGuide::ShotGuide()
    : shots_{{"1_front", L"มองตรงมาที่กล้อง", 0, 0},
             {"2_left30", L"หันหน้าไปทางซ้ายเล็กน้อย", 30, 0},
             {"3_left60", L"หันซ้ายอีกจนกรอบเขียว แล้วค้างรอเสียง", 55, 0},
             {"4_right30", L"หันหน้าไปทางขวาเล็กน้อย", -30, 0},
             {"5_right60", L"หันขวาอีกจนกรอบเขียว แล้วค้างรอเสียง", -55, 0},
             {"6_up", L"หันกลับมาตรง แล้วเงยหน้าเล็กน้อย", 0, 15},
             {"7_down", L"ก้มหน้าเล็กน้อย", 0, -15}} {}

bool ShotGuide::in_position(double yaw, double pitch) const {
  if (std::abs(yaw - current().yaw) > yaw_tolerance(current())) return false;
  if (!level_pitch_) return std::abs(pitch) <= kFrontPitchLimit;
  // ตอนหันข้างมุมก้มเงยวัดได้หยาบกว่า จึงยอมกว้างขึ้น
  const double allowed = current().yaw == 0 ? kTolerance : 2 * kTolerance;
  return std::abs(pitch - *level_pitch_ - current().pitch) <= allowed;
}

ShotGuide::Action ShotGuide::update(const FrameReading& reading) {
  if (finished()) return Action::kNone;
  if (!in_position(reading.yaw, reading.pitch)) {
    lose_face();
    return Action::kNone;
  }
  const bool moved = hold_start_ && (std::abs(reading.yaw - hold_start_->yaw) > kStillDegrees ||
                                     std::abs(reading.pitch - hold_start_->pitch) > kStillDegrees);
  if (!hold_start_ || moved) {
    hold_start_ = reading;
    best_sharpness_ = reading.sharpness;
    kept_pitch_ = reading.pitch;
    progress_ = 0;
    return Action::kKeepFrame;
  }
  progress_ = std::min(1.0, (reading.seconds - hold_start_->seconds) / kHoldSeconds);
  if (progress_ >= 1.0) {
    if (!level_pitch_) level_pitch_ = kept_pitch_;
    ++index_;
    lose_face();
    return Action::kSaveKept;
  }
  if (reading.sharpness <= best_sharpness_) return Action::kNone;
  best_sharpness_ = reading.sharpness;
  kept_pitch_ = reading.pitch;
  return Action::kKeepFrame;
}

void ShotGuide::lose_face() {
  hold_start_.reset();
  progress_ = 0;
}

std::wstring ShotGuide::hint(double yaw, double pitch) const {
  if (finished() || in_position(yaw, pitch)) return L"";
  const double yaw_left = current().yaw - yaw;
  if (std::abs(yaw_left) > yaw_tolerance(current())) {
    return std::format(L"หันไปทาง{}อีก {:.0f}°", yaw_left > 0 ? L"ซ้าย" : L"ขวา", std::abs(yaw_left));
  }
  const double pitch_left = level_pitch_.value_or(0) + current().pitch - pitch;
  return std::format(L"{}อีก {:.0f}°", pitch_left > 0 ? L"เงยขึ้น" : L"ก้มลง", std::abs(pitch_left));
}

}  // namespace cloneface
