#pragma once

#include <Eigen/Core>
#include <memory>
#include <string>
#include <vector>

#include "build_head/gpu.h"

namespace cloneface {

// แสงที่ฉากส่องตัวละคร สีเป็น RGB แบบเชิงเส้น
struct SceneLight {
  Eigen::Vector3f key_direction;  // ชี้ไปหาแสงหลัก
  Eigen::Vector3f key_color;
  Eigen::Vector3f rim_direction;  // แสงขอบจากด้านหลัง
  Eigen::Vector3f rim_color;
  float exposure;
};

// ฉากหลัง 3 มิติที่คำนวณด้วย shader ทั้งหมด ยิ่งกล้องนิ่งนานภาพยิ่งเรียบ
class SceneRenderer {
 public:
  SceneRenderer();
  ~SceneRenderer();

  static std::size_t count();
  static std::wstring name(std::size_t index);

  void select(std::size_t index);
  // clip แปลงพิกัดฉากเป็น clip space
  void render(const Eigen::Matrix4f& clip, const Eigen::Vector3f& eye, cv::Size size);

  const SceneLight& light() const;
  const GpuTexture& background() const { return *background_; }    // มี mipmap
  const GpuTexture& environment() const { return *environments_.at(index_); }  // แสงรอบตัวละครทุกทิศ มี mipmap

 private:
  void render_environment();
  void render_preview(const GpuProgram& program, cv::Size size);

  std::size_t index_ = 0;
  std::vector<std::unique_ptr<GpuProgram>> programs_;
  std::vector<std::unique_ptr<GpuTexture>> environments_;  // วาดครั้งเดียวต่อฉาก
  std::unique_ptr<GpuTexture> background_, preview_;
  std::unique_ptr<GpuTarget> background_target_, preview_target_;
  GLuint empty_array_ = 0;
  Eigen::Matrix4f clip_ = Eigen::Matrix4f::Zero();
  int bands_ = -1;  // แถบที่วาดแล้วในมุมนี้ -1 คือยังไม่มีภาพของมุมนี้
};

}  // namespace cloneface
