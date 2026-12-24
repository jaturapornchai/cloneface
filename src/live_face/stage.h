#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "live_face/actor_pose.h"
#include "live_face/face.h"
#include "live_face/hair.h"
#include "live_face/outfit.h"
#include "live_face/scene.h"

namespace cloneface {

struct StageView {
  float zoom = 0;   // 0 คือใบหน้า 1 คือเต็มตัว
  float yaw = 0;    // เรเดียน บวกคือเห็นด้านซ้ายของตัวละคร
  float pitch = 0;  // เรเดียน บวกคือมองจากด้านบน
  float shift = 0;  // เลื่อนตัวละครไปทางขวาของภาพ หน่วยเป็นครึ่งความกว้างภาพ
};

// วาดตัวละครในฉาก ภาพกลับซ้ายขวาเหมือนมองกระจก
class Stage {
 public:
  Stage();
  ~Stage();

  void set_face(const Face& face);
  void set_hair(const Hair& hair);
  void set_hair_color(const cv::Vec3f& bgr) { hair_color_ = bgr; }
  void set_outfit(const Outfit& outfit);
  void set_scene(std::size_t index) { scene_.select(index); }

  // วาดลง framebuffer (0 คือหน้าต่าง)
  void draw(const ActorPose& pose, const StageView& view, GLuint framebuffer, cv::Size size);

 private:
  struct Actor;   // ชิ้นส่วนหนึ่งบนการ์ดจอ
  struct Canvas;  // พื้นที่วาดขนาดเท่าหน้าต่าง
  using Actors = std::vector<std::unique_ptr<Actor>>;

  void draw_actors(const GpuProgram& program) const;

  SceneRenderer scene_;
  Actors face_, hair_, outfit_;
  cv::Vec3f skin_tone_{1, 1, 1}, hair_color_{1, 1, 1};
  Eigen::Matrix<float, 3, kJointCount> joints_;
  std::vector<std::int32_t> joint_parents_;
  std::unique_ptr<GpuProgram> actor_, shadow_, floor_, backdrop_, glow_, finish_;
  std::unique_ptr<GpuTexture> shadow_map_;
  std::unique_ptr<Canvas> canvas_;
  GLuint shadow_target_ = 0, empty_array_ = 0;
};

}  // namespace cloneface
