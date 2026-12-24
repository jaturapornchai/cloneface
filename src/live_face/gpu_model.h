#pragma once

#include <memory>
#include <vector>

#include "build_head/gpu.h"
#include "live_face/model_part.h"

namespace cloneface {

constexpr float kShoulderPerch = 0.170f;  // จากกลางตัวถึงที่เกาะบนบ่า

// ชิ้นส่วนของตัวละครบนการ์ดจอ มีเฉพาะของที่ใช้ร่วมกันข้าม context ได้
// จึงสร้างจาก thread อื่นที่มี context ร่วมกันได้ โดยตัววาดไม่ต้องหยุดรอ
class GpuModel {
 public:
  struct Piece {
    explicit Piece(const ModelPart& part);
    ~Piece();
    Piece(const Piece&) = delete;
    Piece& operator=(const Piece&) = delete;

    // หนังศีรษะที่เจาะเป็นไรผม ไม่ใช่เส้นผม
    bool hairline() const { return surface == Surface::kHair && bundle == 0; }

    GLuint vertices = 0, triangles = 0;  // buffer
    GLuint offsets = 0;                  // ระยะขยับตามสีหน้า 0 เมื่อไม่มี
    GLsizei index_count = 0;
    int moving_vertices = 0;  // จำนวนจุดที่ขยับตามสีหน้า
    int bundle = 0;
    GpuTexture texture;
    std::unique_ptr<GpuTexture> relief;
    Surface surface;
    Tone tone;
  };

  explicit GpuModel(const std::vector<ModelPart>& parts);

  // vertex array สำหรับทุกชิ้น เป็นของ context ที่เรียก
  static GLuint make_array();
  static void use(const Piece& piece, GLuint array);

  const std::vector<std::unique_ptr<Piece>>& pieces() const { return pieces_; }
  // ความสูงกลางกระหม่อมและบนบ่า ให้นกเกาะ
  float crown() const { return crown_; }
  float shoulder() const { return shoulder_; }

 private:
  std::vector<std::unique_ptr<Piece>> pieces_;
  float crown_, shoulder_;
};

}  // namespace cloneface
