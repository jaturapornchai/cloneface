#pragma once

#include <Eigen/Core>
#include <cstddef>
#include <string>

namespace cloneface {

// สภาพอากาศ ค่าทั้งหมด 0 ถึง 1
struct Weather {
  float wind, rain, snow;
  float gloom;     // ฟ้าครึ้ม
  bool lightning;
};

std::size_t weather_count();
std::wstring weather_name(std::size_t index);
const Weather& weather(std::size_t index);

// ลมที่แรงขึ้นลงเป็นช่วง ทิศพัดในฉาก ความยาว 0 ถึงประมาณ strength
Eigen::Vector3f wind_at(float strength, double seconds);
// ความสว่างของฟ้าแลบ 0 ถึง 1 แลบเบาๆ นานๆ ครั้ง
float lightning_at(double seconds);

// ผมที่ตามหัวไม่ทันแล้วแกว่งกลับ
class HairInertia {
 public:
  // หัวอยู่ที่ไหนและหันไปทางไหน ณ เวลานั้น เวลาเดิมซ้ำไม่มีผล
  void follow(const Eigen::Matrix3f& rotation, const Eigen::Vector3f& position, double seconds);
  const Eigen::Vector3f& swing() const { return swing_; }  // ระยะที่ปลายผมอยู่ห่างจากที่ควรอยู่ (เมตร)
  const Eigen::Vector3f& twist() const { return twist_; }  // มุมที่ปลายผมหมุนตามไม่ทัน (axis-angle)

 private:
  Eigen::Matrix3f rotation_ = Eigen::Matrix3f::Identity();
  Eigen::Vector3f position_ = Eigen::Vector3f::Zero();
  Eigen::Vector3f swing_ = Eigen::Vector3f::Zero(), swing_speed_ = Eigen::Vector3f::Zero();
  Eigen::Vector3f twist_ = Eigen::Vector3f::Zero(), twist_speed_ = Eigen::Vector3f::Zero();
  double seconds_ = -1;
};

}  // namespace cloneface
