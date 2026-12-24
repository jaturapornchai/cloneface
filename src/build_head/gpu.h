#pragma once

#include <glad/glad.h>

#include <opencv2/core.hpp>
#include <string>
#include <vector>

#include "build_head/head_fitter.h"
#include "build_head/head_mesh.h"

struct GLFWwindow;

namespace cloneface {

// OpenGL 4.5 บนหน้าต่างที่มองไม่เห็นหรือหน้าต่างจริง ต้องอยู่นานกว่าของทุกอย่างที่สร้างบนการ์ดจอ
class Gpu {
 public:
  Gpu();  // มองไม่เห็น สำหรับงานคำนวณ
  // หน้าต่างจริงที่ปรับขนาดได้ title เป็น UTF-8 position คือมุมซ้ายบนของพื้นที่วาด
  Gpu(const std::string& title, cv::Size size, cv::Point position);
  // context ซ่อนสำหรับ thread อื่น ใช้ buffer และ texture ร่วมกับ shared สร้างบน thread หลัก แล้วให้ thread นั้นเรียก use()
  explicit Gpu(const Gpu& shared);
  ~Gpu();
  Gpu& operator=(const Gpu&) = delete;

  std::string name() const;
  // โยน exception ถ้าคำสั่งก่อนหน้านี้ผิดพลาด เช่น หน่วยความจำการ์ดจอไม่พอ
  void check(const std::string& stage) const;
  GLFWwindow* window() const { return window_; }
  // ให้ thread ที่เรียกใช้ context นี้ หรือคืนก่อน thread จบ
  void use() const;
  static void release();

 private:
  // สร้างหน้าต่างและ context ตาม window hint ที่ตั้งไว้ก่อนเรียก
  void open(cv::Size size, const char* title);

  GLFWwindow* window_ = nullptr;
  bool shares_ = false;
};

class GpuTexture {
 public:
  GpuTexture(GLenum format, cv::Size size, int levels);
  explicit GpuTexture(const cv::Mat& bgr);  // พร้อม mipmap
  ~GpuTexture() { glDeleteTextures(1, &id_); }
  GpuTexture(const GpuTexture&) = delete;
  GpuTexture& operator=(const GpuTexture&) = delete;

  GLuint id() const { return id_; }
  cv::Size size(int level = 0) const;
  int levels() const { return levels_; }
  void bind(GLuint unit) const { glBindTextureUnit(unit, id_); }
  // type เป็น CV_8UC3 หรือ CV_32FC3 (BGR) หรือ CV_32FC1 (ช่องแรก)
  cv::Mat read(int type, int level = 0) const;

 private:
  GLuint id_ = 0;
  cv::Size size_;
  int levels_ = 1;
};

class GpuProgram {
 public:
  GpuProgram(const char* vertex, const char* fragment);
  explicit GpuProgram(const char* compute);
  ~GpuProgram() { glDeleteProgram(id_); }
  GpuProgram(const GpuProgram&) = delete;
  GpuProgram& operator=(const GpuProgram&) = delete;

  void use() const { glUseProgram(id_); }
  GLuint id() const { return id_; }
  GLint at(const char* uniform) const { return glGetUniformLocation(id_, uniform); }

 private:
  GLuint id_ = 0;
};

// จุดและสามเหลี่ยมบนการ์ดจอ แต่ละจุดมี float เรียงกันตาม sizes (location 0, 1, 2, ...)
class GpuMesh {
 public:
  GpuMesh(const std::vector<float>& data, const std::vector<int>& sizes, const std::uint32_t* triangles,
          std::size_t index_count);
  ~GpuMesh();
  GpuMesh(const GpuMesh&) = delete;
  GpuMesh& operator=(const GpuMesh&) = delete;

  void draw() const;

 private:
  GLuint array_ = 0;
  GLuint buffers_[2] = {};
  GLsizei count_ = 0;
};

// พื้นที่วาดลง texture พร้อม depth buffer
class GpuTarget {
 public:
  explicit GpuTarget(const std::vector<const GpuTexture*>& colors);
  ~GpuTarget();
  GpuTarget(const GpuTarget&) = delete;
  GpuTarget& operator=(const GpuTarget&) = delete;

  void bind() const;
  GLuint id() const { return id_; }

 private:
  GLuint id_ = 0;
  GLuint depth_ = 0;
  cv::Size size_;
};

// แปลงพิกัดกล้องเป็น clip space โดยแถวแรกของ texture คือแถวบนของรูป (เรียงแบบคอลัมน์ตาม OpenGL)
Eigen::Matrix4f clip_matrix(const Camera& camera, cv::Size size);

// วาดหัวพร้อมสีจริง ไม่ใส่แสงเพิ่ม
cv::Mat render_parts(const Gpu& gpu, const std::vector<HeadPart>& parts, const Points& vertices,
                     const Camera& camera, cv::Size size);

}  // namespace cloneface
