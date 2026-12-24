#pragma once

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cloneface {

// จุดละแถว (x, y, z) หน่วยเมตร
using Points = Eigen::Matrix<float, Eigen::Dynamic, 3, Eigen::RowMajor>;

// ค่าที่กำหนดรูปหน้าและท่าของหัวหนึ่งหัว
struct GnmParameters {
  Eigen::VectorXf identity;     // รูปหน้าของคน
  Eigen::VectorXf expression;   // สีหน้า
  Points rotations;             // axis-angle ต่อข้อต่อ (เรเดียน): neck, head, left_eye, right_eye
  Eigen::RowVector3f translation = Eigen::RowVector3f::Zero();
};

// ส่วนของโมเดลเฉพาะจุดที่เลือก ใช้คำนวณอนุพันธ์ตอน fit
struct HeadRig {
  using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

  Eigen::Matrix3Xd points;
  Eigen::Matrix3Xd joints;
  // หนึ่งแถวต่อหนึ่งพิกัด (x, y, z ของแต่ละจุดเรียงกัน) หนึ่งคอลัมน์ต่อหนึ่งช่อง
  RowMatrix identity_basis;
  RowMatrix expression_basis;
  RowMatrix joint_identity_basis;
  Eigen::MatrixXd skinning_weights;  // ข้อต่อ x จุด
  std::vector<std::int32_t> joint_parents;
};

// โมเดลหัว GNM ของ Google คำนวณแบบเดียวกับ gnm/shape/gnm_common.py
class GnmModel {
 public:
  explicit GnmModel(const std::string& npz_path);

  // ค่าเริ่มต้นของหัวค่าเฉลี่ย ทุกช่องเป็นศูนย์ตามขนาดของโมเดล
  GnmParameters neutral() const;
  // ตำแหน่งจุดทั้งหมดหลังใส่รูปหน้า สีหน้า และท่าทาง
  Points vertices(const GnmParameters& parameters) const;

  // ตำแหน่งข้อต่อของรูปหน้านี้ก่อนหมุน
  Points joints(const Eigen::VectorXf& identity) const;

  Eigen::Index vertex_count() const { return template_vertices_.rows(); }
  // สามเหลี่ยมละ 3 เลขจุด เรียงต่อกัน
  const std::vector<std::int32_t>& triangles() const { return triangles_; }
  // (u, v) ของแต่ละมุมใน triangles() ช่วง 0-1 โดย v ชี้ขึ้น แต่ละชิ้นส่วน (ผิว ตา ฟัน ลิ้น) ใช้ผังซ้อนกัน
  const std::vector<Eigen::Vector2f>& corner_uvs() const { return corner_uvs_; }
  const std::vector<std::string>& identity_names() const { return identity_names_; }
  const std::vector<std::string>& expression_names() const { return expression_names_; }
  const std::vector<std::string>& joint_names() const { return joint_names_; }
  const std::vector<std::int32_t>& joint_parents() const { return joint_parents_; }
  // เลขจุดที่อยู่ตำแหน่งเดียวกันบนอีกซีกของหน้า
  const std::vector<std::int32_t>& mirror_vertices() const { return mirror_vertices_; }
  // ระยะที่จุดขยับเมื่อช่องสีหน้านี้เป็น 1
  Points expression_offsets(Eigen::Index channel) const;
  Eigen::VectorXf joint_weights(int vertex) const { return skinning_weights_.col(vertex); }
  // เลขจุดในกลุ่มที่โมเดลตั้งชื่อไว้ เช่น hockey_mask, nose_region
  std::vector<int> group(const std::string& name) const;
  HeadRig rig(const std::vector<int>& vertices) const;

 private:
  using RowMatrix = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

  void check(const GnmParameters& parameters) const;

  Points template_vertices_;
  Points template_joints_;
  // basis หนึ่งแถวต่อหนึ่งช่อง แต่ละแถวคือ x, y, z ของทุกจุดเรียงต่อกัน
  RowMatrix vertex_identity_basis_;
  RowMatrix joint_identity_basis_;
  RowMatrix expression_basis_;
  RowMatrix skinning_weights_;  // ข้อต่อ x จุด
  std::vector<std::int32_t> joint_parents_;
  std::vector<std::int32_t> triangles_;
  std::vector<Eigen::Vector2f> corner_uvs_;
  std::vector<std::int32_t> mirror_vertices_;
  std::vector<std::string> identity_names_;
  std::vector<std::string> expression_names_;
  std::vector<std::string> joint_names_;
  std::vector<std::string> group_names_;
  RowMatrix groups_;  // กลุ่ม x จุด
};

}  // namespace cloneface
