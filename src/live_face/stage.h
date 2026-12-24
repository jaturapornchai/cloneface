#pragma once

#include <map>
#include <memory>
#include <vector>

#include "live_face/actor_pose.h"
#include "live_face/critters.h"
#include "live_face/face.h"
#include "live_face/gpu_model.h"
#include "live_face/scene.h"
#include "live_face/weather.h"

namespace cloneface {

struct StageView {
  float zoom = 0;   // 0 คือใบหน้า 1 คือเต็มตัว
  float yaw = 0;    // เรเดียน บวกคือเห็นด้านซ้ายของตัวละคร
  float pitch = 0;  // เรเดียน บวกคือมองจากด้านบน
  float shift = 0;  // เลื่อนตัวละครไปทางขวาของภาพ หน่วยเป็นครึ่งความกว้างภาพ
  bool mirrored = true;  // กลับซ้ายขวาเหมือนมองกระจก
  double seconds = 0;    // เวลาของลม ฝน และผมที่ไหว นับจากเปิดโปรแกรม
};

// วาดตัวละครในฉาก
class Stage {
 public:
  Stage();
  ~Stage();

  // model คือชิ้นส่วนที่ส่งขึ้นการ์ดจอไว้แล้ว
  void set_face(const Face& face, std::shared_ptr<const GpuModel> model);
  void set_hair(std::shared_ptr<const GpuModel> model) { hair_ = std::move(model); }
  void set_outfit(std::shared_ptr<const GpuModel> model) { outfit_ = std::move(model); }
  void set_glasses(std::shared_ptr<const GpuModel> model) { glasses_ = std::move(model); }  // ว่างคือไม่ใส่
  void set_critters(const CritterModels& models) { critter_models_ = models; }  // ว่างคือไม่มีสัตว์
  void call_critter(Species species, double seconds) { critters_.call(species, seconds); }
  void set_hair_color(const cv::Vec3f& bgr) { hair_color_ = bgr; }
  void set_scene(std::size_t scene, std::size_t weather) { scene_.select(scene, weather); }
  void add_scene(std::size_t scene, std::shared_ptr<const GpuProgram> program) { scene_.add(scene, std::move(program)); }
  bool scene_ready(std::size_t scene) const { return scene_.ready(scene); }

  // วาดลง framebuffer (0 คือหน้าต่าง) แต่ละ framebuffer มีมุมมองของตัวเอง ฉากหลังจึงเรียบขึ้นเรื่อยๆ แยกกัน
  void draw(ActorPose pose, const StageView& view, GLuint framebuffer, cv::Size size);

 private:
  struct Canvas;  // พื้นที่วาดขนาดเท่า framebuffer

  // strands คือสัดส่วนของเส้นผมที่วาด
  enum class Pieces { kAll, kHairline, kOthers };
  void draw_model(const GpuProgram& program, const GpuModel& model, float strands, Pieces pieces) const;
  void draw_actors(const GpuProgram& program, float strands, Pieces pieces) const;
  void draw_critters(const GpuProgram& program, const std::vector<CritterFrame>& frames, float strands) const;

  SceneRenderer scene_;
  HairInertia inertia_;
  std::shared_ptr<const GpuModel> face_, hair_, outfit_, glasses_;
  CritterModels critter_models_;
  Critters critters_;
  Eigen::Vector3f nose_ = Eigen::Vector3f::Zero();  // ปลายจมูกในท่าปั้น
  cv::Vec3f skin_tone_{1, 1, 1}, hair_color_{1, 1, 1};
  Eigen::Matrix<float, 3, kJointCount> joints_;
  std::vector<std::int32_t> joint_parents_;
  std::unique_ptr<GpuProgram> actor_, hairline_, shadow_, floor_, fall_, backdrop_, glow_, finish_;
  std::unique_ptr<GpuTexture> shadow_map_;
  std::map<GLuint, std::unique_ptr<Canvas>> canvases_;
  GLuint shadow_target_ = 0, empty_array_ = 0, model_array_ = 0;
};

}  // namespace cloneface
