#pragma once

#include <Eigen/Core>
#include <array>
#include <memory>
#include <optional>
#include <vector>

#include "live_face/critter_model.h"
#include "live_face/gpu_model.h"

namespace cloneface {

using CritterModels = std::array<std::shared_ptr<const GpuModel>, kSpeciesCount>;

// ที่เกาะบนตัวละครในแกนของหัวหรือลำตัว และมุมกล้องตอนนี้
struct Surroundings {
  double seconds = 0;
  float rise = 0;        // 0 คือเห็นแค่หน้า 1 คือเห็นพื้น
  float yaw = 0, pitch = 0;
  Eigen::Vector3f eye = Eigen::Vector3f::Zero(), target = Eigen::Vector3f::Zero();
  float tangent = 0;     // ครึ่งความสูงของภาพต่อระยะหนึ่งเมตร
  bool weightless = false;
  Eigen::Matrix4f head = Eigen::Matrix4f::Identity();  // จากท่าปั้นของหัวไปท่าตอนนี้
  Eigen::Vector3f sway = Eigen::Vector3f::Zero();
  Eigen::Vector3f crown = Eigen::Vector3f::Zero(), nose = Eigen::Vector3f::Zero();  // บนหัวในท่าปั้น
  float shoulder = 0;    // ความสูงของบ่า
};

struct CritterFrame {
  Species species;
  std::array<Eigen::Matrix4f, kLimbMatrices> bones;
};

// สัตว์ที่ผลัดกันเข้ามาก่อกวน แมวกับหมาหนึ่งตัว นกกับผีเสื้อหนึ่งตัว
class Critters {
 public:
  // เรียกหลายครั้งในเวลาเดียวกันได้ ได้ท่าเดิม
  std::vector<CritterFrame> step(const Surroundings& around);
  // ให้ตัวนี้เข้ามาทันที
  void call(Species species, double seconds);

 private:
  struct Visit {
    Species species;
    double start;
    float length;
    float side;   // ข้างที่เข้ามา 1 หรือ -1
    bool close;   // เริ่มตอนเห็นแค่หน้า
  };

  void begin(std::size_t lane, Species species, double seconds, const Surroundings& around);

  std::array<std::optional<Visit>, 2> visits_;
  std::array<double, 2> next_{};
  std::array<std::optional<Species>, 2> called_;
  std::uint32_t turn_ = 0;
  bool started_ = false;
};

}  // namespace cloneface
