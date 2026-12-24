#pragma once

#include <optional>
#include <string>
#include <vector>

namespace cloneface {

struct Shot {
  std::string file_name;
  std::wstring instruction;
  double yaw;    // องศา บวก = หันไปทางซ้ายของตัวเอง
  double pitch;  // องศาเทียบกับรูปหน้าตรง บวก = เงย
};

// มุมของหัวและความคมของภาพในเฟรมหนึ่ง
struct FrameReading {
  double seconds;
  double yaw;
  double pitch;
  double sharpness;
};

// ตัดสินว่าต้องถ่ายมุมไหนและเมื่อไร: อยู่ในมุมและนิ่งครบเวลา แล้วเก็บเฟรมที่คมที่สุด
class ShotGuide {
 public:
  enum class Action {
    kNone,
    kKeepFrame,  // เฟรมนี้คมที่สุดของช่วงที่นิ่งอยู่ ให้จำไว้
    kSaveKept,   // ครบเวลา ให้บันทึกเฟรมที่จำไว้
  };

  ShotGuide();

  Action update(const FrameReading& reading);
  // ไม่เห็นหน้า หรือหน้าอยู่ไม่ถูกที่ ให้เริ่มนับใหม่
  void lose_face();

  bool finished() const { return index_ == shots_.size(); }
  const Shot& current() const { return shots_.at(index_); }
  std::size_t index() const { return index_; }
  std::size_t count() const { return shots_.size(); }
  // 0-1 ระหว่างนิ่งอยู่ในมุม
  double progress() const { return progress_; }
  // คำบอกทิศให้ขยับเข้ามุม ว่างเมื่ออยู่ในมุมแล้ว
  std::wstring hint(double yaw, double pitch) const;

 private:
  bool in_position(double yaw, double pitch) const;

  std::vector<Shot> shots_;
  std::size_t index_ = 0;
  // มุมก้มเงยตอนหน้าตรงขึ้นกับว่ากล้องตั้งสูงแค่ไหน จึงใช้รูปแรกเป็นศูนย์
  std::optional<double> level_pitch_;
  std::optional<FrameReading> hold_start_;
  double best_sharpness_ = 0;
  double kept_pitch_ = 0;
  double progress_ = 0;
};

}  // namespace cloneface
