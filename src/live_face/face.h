#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "live_face/model_part.h"

namespace cloneface {

// หัวหนึ่งแบบ ผิวเป็นชิ้นแรกเสมอ
struct Face {
  std::vector<std::string> expression_names;
  Eigen::Matrix<float, 3, kJointCount> joints;
  std::vector<std::int32_t> joint_parents;
  cv::Vec3f skin_tone;  // BGR 0-1
  std::vector<ModelPart> parts;
};

// ผม สีผม และเสื้อผ้าประจำตัวละคร
struct Signature {
  std::size_t hair, hair_color, outfit;
};

// ปั้นหัวตัวละครจากโมเดลหัวกลางของ GNM โดยไม่ใช้รูปถ่าย
class FaceBuilder {
 public:
  // expressions ต้องมีจุดเรียงเหมือน model
  FaceBuilder(const GnmModel& model, const GnmModel& expressions);
  ~FaceBuilder();

  static std::size_t count();
  static const wchar_t* name(std::size_t index);
  static std::optional<Signature> signature(std::size_t index);
  Face build(std::size_t index) const;

 private:
  struct Data;
  std::unique_ptr<Data> data_;
};

// หัวจากรูปถ่ายที่ build_head สร้าง
Face load_photo_face(const std::filesystem::path& glb);

}  // namespace cloneface
