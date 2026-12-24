#pragma once

#include <ceres/cost_function.h>

#include <Eigen/Core>

#include "build_head/head_fitter.h"

namespace cloneface {

// ลำดับตัวแปรรายรูป: สีหน้า, หมุน 4 ข้อต่อ, เลื่อน
inline constexpr int kRotationCount = 12;
inline constexpr int kTranslationCount = 3;

// ระยะ (พิกเซล) ระหว่างจุดของหัวที่ฉายลงรูปกับจุดที่หาได้ คูณ scales รายจุด
// ตัวแปร: identity, ค่ารายรูป, log ของอัตราส่วนโฟกัสเทียบกับ initial_focal
class ReprojectionCost final : public ceres::CostFunction {
 public:
  // rig และ observation ต้องอยู่นานกว่าตัวนี้ จุดที่ scale เป็นศูนย์ไม่ถูกใช้
  ReprojectionCost(const HeadRig& rig, const Observation& observation, const Eigen::VectorXd& scales);

  bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override;

 private:
  void clear_rows(Eigen::Index i, Eigen::Index id_count, Eigen::Index view_count, double** jacobians) const;

  const HeadRig& rig_;
  const Observation& observation_;
  Eigen::VectorXd scales_;
};

}  // namespace cloneface
