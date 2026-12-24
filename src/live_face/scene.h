#pragma once

#include <Eigen/Core>
#include <map>
#include <memory>
#include <string>
#include <utility>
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

// อากาศรอบตัวละครในฉากที่เลือก เช่น ในห้องฝนไม่ถึงตัวและลมเบาลง
struct Air {
  float wind = 0, rain = 0, snow = 0;
  float lightning = 0;
  bool foliage = false;     // มีใบไม้และหญ้าให้ลมพัด
  bool weightless = false;  // ผมลอย
  bool window = false;      // มองเห็นอากาศข้างนอกทางหน้าต่าง
  Eigen::Vector2f outside = Eigen::Vector2f::Zero();  // ฝนและหิมะนอกหน้าต่าง
};

// ภาพฉากของมุมมองหนึ่ง ยิ่งกล้องนิ่งนานภาพยิ่งเรียบ
class SceneView {
 public:
  explicit SceneView(cv::Size size);
  ~SceneView() { glDeleteQueries(1, &timer_); }
  const GpuTexture& image() const { return image_; }  // มี mipmap

 private:
  friend class SceneRenderer;
  GpuTexture image_, preview_;
  GpuTarget target_, preview_target_;
  std::size_t scene_ = 0, weather_ = 0;
  Eigen::Matrix4f clip_ = Eigen::Matrix4f::Zero();
  int samples_ = -1;  // จำนวนภาพที่เฉลี่ยแล้วในมุมนี้ -1 คือยังไม่มีภาพของมุมนี้
  int row_ = 0;       // แถวถัดไปที่จะวาด
  int rows_;          // จำนวนแถวต่อเฟรม ปรับตามเวลาที่วัดได้
  GLuint timer_ = 0;
  bool timing_ = false;
};

// ฉากหลัง 3 มิติที่คำนวณด้วย shader ทั้งหมด
class SceneRenderer {
 public:
  SceneRenderer();
  ~SceneRenderer();

  static std::size_t count();
  static std::wstring name(std::size_t index);
  static bool has_weather(std::size_t index);

  // คอมไพล์ฉากไว้ก่อนบน thread อื่นที่ใช้ของบนการ์ดจอร่วมกัน แล้วส่งให้ add
  static std::shared_ptr<const GpuProgram> compile(std::size_t index);
  void add(std::size_t index, std::shared_ptr<const GpuProgram> program) { programs_.at(index) = std::move(program); }
  bool ready(std::size_t index) const { return programs_.at(index) != nullptr; }

  // ฉากที่ยังไม่พร้อมจะคอมไพล์ตรงนี้
  void select(std::size_t scene, std::size_t weather);
  // clip แปลงพิกัดฉากเป็น clip space
  void render(SceneView& view, const Eigen::Matrix4f& clip, const Eigen::Vector3f& eye);

  SceneLight light() const;
  Air air() const;
  const GpuTexture& environment() const { return *environments_.at({scene_, weather_}); }  // แสงรอบตัวละครทุกทิศ มี mipmap

 private:
  void render_environment();
  void use(const GpuProgram& program, const Eigen::Vector3f& eye) const;
  static void render_preview(const GpuProgram& program, SceneView& view);
  static void pace(SceneView& view);

  std::size_t scene_ = 0, weather_ = 0;
  std::vector<std::shared_ptr<const GpuProgram>> programs_;
  std::map<std::pair<std::size_t, std::size_t>, std::unique_ptr<GpuTexture>> environments_;  // ฉาก, อากาศ วาดครั้งเดียว
  GLuint empty_array_ = 0;
};

}  // namespace cloneface
