#include "build_head/gpu.h"

#include <GLFW/glfw3.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace cloneface {
namespace {

GLuint compile(GLenum type, const char* source) {
  const GLuint shader = glCreateShader(type);
  glShaderSource(shader, 1, &source, nullptr);
  glCompileShader(shader);
  GLint compiled = 0;
  glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
  if (!compiled) {
    char log[2048] = {};
    glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
    glDeleteShader(shader);
    throw std::runtime_error(std::string("shader ผิดพลาด: ") + log);
  }
  return shader;
}

GLuint link(const std::vector<GLuint>& shaders) {
  const GLuint program = glCreateProgram();
  for (const GLuint shader : shaders) glAttachShader(program, shader);
  glLinkProgram(program);
  for (const GLuint shader : shaders) glDeleteShader(shader);
  GLint linked = 0;
  glGetProgramiv(program, GL_LINK_STATUS, &linked);
  if (!linked) {
    char log[2048] = {};
    glGetProgramInfoLog(program, sizeof(log), nullptr, log);
    glDeleteProgram(program);
    throw std::runtime_error(std::string("เชื่อม shader ไม่ได้: ") + log);
  }
  return program;
}

constexpr char kPartVertex[] = R"(#version 450
layout(location = 0) in vec2 uv;
layout(location = 1) in vec3 position;
uniform mat4 clip;
out vec2 texture_uv;
void main() { texture_uv = uv; gl_Position = clip * vec4(position, 1); })";

constexpr char kPartFragment[] = R"(#version 450
in vec2 texture_uv;
layout(binding = 0) uniform sampler2D image;
out vec4 color;
void main() { color = vec4(texture(image, texture_uv).rgb, 1); })";

}  // namespace

Gpu::Gpu() {
  if (!glfwInit()) throw std::runtime_error("เริ่ม GLFW ไม่ได้");
  glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
  open({16, 16}, "cloneface");
}

Gpu::Gpu(const std::string& title, cv::Size size, cv::Point position) {
  if (!glfwInit()) throw std::runtime_error("เริ่ม GLFW ไม่ได้");
  glfwWindowHint(GLFW_VISIBLE, GLFW_TRUE);
  glfwWindowHint(GLFW_POSITION_X, position.x);
  glfwWindowHint(GLFW_POSITION_Y, position.y);
  open(size, title.c_str());
}

Gpu::Gpu(const Gpu& shared) : shares_(true) {
  glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
  window_ = glfwCreateWindow(16, 16, "cloneface", nullptr, shared.window_);
  if (window_ == nullptr) throw std::runtime_error("เตรียมการ์ดจอสำหรับ thread ที่สองไม่ได้");
}

void Gpu::use() const {
  glfwMakeContextCurrent(window_);
  glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  glPixelStorei(GL_PACK_ALIGNMENT, 1);
}

void Gpu::release() { glfwMakeContextCurrent(nullptr); }

void Gpu::open(cv::Size size, const char* title) {
  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 5);
  glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
  window_ = glfwCreateWindow(size.width, size.height, title, nullptr, nullptr);
  if (window_ != nullptr) glfwMakeContextCurrent(window_);
  if (window_ == nullptr || !gladLoadGLLoader(reinterpret_cast<GLADloadproc>(glfwGetProcAddress))) {
    glfwTerminate();
    throw std::runtime_error("การ์ดจอหรือไดรเวอร์ไม่รองรับ OpenGL 4.5");
  }
  glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  glPixelStorei(GL_PACK_ALIGNMENT, 1);
}

Gpu::~Gpu() {
  if (shares_) {
    glfwDestroyWindow(window_);
  } else {
    glfwTerminate();
  }
}

std::string Gpu::name() const { return reinterpret_cast<const char*>(glGetString(GL_RENDERER)); }

void Gpu::check(const std::string& stage) const {
  const GLenum error = glGetError();
  if (error == GL_OUT_OF_MEMORY) throw std::runtime_error("หน่วยความจำการ์ดจอไม่พอ (" + stage + ")");
  if (error != GL_NO_ERROR) throw std::runtime_error("OpenGL ผิดพลาด " + std::to_string(error) + " (" + stage + ")");
}

GpuTexture::GpuTexture(GLenum format, cv::Size size, int levels) : size_(size), levels_(levels) {
  glCreateTextures(GL_TEXTURE_2D, 1, &id_);
  glTextureStorage2D(id_, levels, format, size.width, size.height);
  glTextureParameteri(id_, GL_TEXTURE_MIN_FILTER, levels > 1 ? GL_LINEAR_MIPMAP_NEAREST : GL_LINEAR);
  glTextureParameteri(id_, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTextureParameteri(id_, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

GpuTexture::GpuTexture(const cv::Mat& bgr)
    : GpuTexture(GL_RGBA8, bgr.size(), 1 + cvFloor(std::log2(std::max(bgr.cols, bgr.rows)))) {
  const cv::Mat packed = bgr.isContinuous() ? bgr : bgr.clone();
  glTextureSubImage2D(id_, 0, 0, 0, packed.cols, packed.rows, GL_BGR, GL_UNSIGNED_BYTE, packed.data);
  glGenerateTextureMipmap(id_);
  glTextureParameteri(id_, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
}

cv::Size GpuTexture::size(int level) const {
  return {std::max(1, size_.width >> level), std::max(1, size_.height >> level)};
}

cv::Mat GpuTexture::read(int type, int level) const {
  cv::Mat result(size(level), type);
  const GLenum format = result.channels() == 1 ? GL_RED : GL_BGR;
  const GLenum component = result.depth() == CV_8U ? GL_UNSIGNED_BYTE : GL_FLOAT;
  glGetTextureImage(id_, level, format, component, static_cast<GLsizei>(result.total() * result.elemSize()),
                    result.data);
  return result;
}

GpuProgram::GpuProgram(const char* vertex, const char* fragment)
    : id_(link({compile(GL_VERTEX_SHADER, vertex), compile(GL_FRAGMENT_SHADER, fragment)})) {}

GpuProgram::GpuProgram(const char* compute) : id_(link({compile(GL_COMPUTE_SHADER, compute)})) {}

GpuMesh::GpuMesh(const std::vector<float>& data, const std::vector<int>& sizes, const std::uint32_t* triangles,
                 std::size_t index_count)
    : count_(static_cast<GLsizei>(index_count)) {
  glCreateBuffers(2, buffers_);
  glNamedBufferStorage(buffers_[0], static_cast<GLsizeiptr>(data.size() * sizeof(float)), data.data(), 0);
  glNamedBufferStorage(buffers_[1], static_cast<GLsizeiptr>(index_count * sizeof(std::uint32_t)), triangles, 0);
  glCreateVertexArrays(1, &array_);
  const int stride = std::accumulate(sizes.begin(), sizes.end(), 0);
  glVertexArrayVertexBuffer(array_, 0, buffers_[0], 0, stride * static_cast<GLsizei>(sizeof(float)));
  glVertexArrayElementBuffer(array_, buffers_[1]);
  GLuint offset = 0;
  for (GLuint i = 0; i < sizes.size(); ++i) {
    glEnableVertexArrayAttrib(array_, i);
    glVertexArrayAttribFormat(array_, i, sizes[i], GL_FLOAT, GL_FALSE, offset * static_cast<GLuint>(sizeof(float)));
    glVertexArrayAttribBinding(array_, i, 0);
    offset += static_cast<GLuint>(sizes[i]);
  }
}

GpuMesh::~GpuMesh() {
  glDeleteVertexArrays(1, &array_);
  glDeleteBuffers(2, buffers_);
}

void GpuMesh::draw() const {
  glBindVertexArray(array_);
  glDrawElements(GL_TRIANGLES, count_, GL_UNSIGNED_INT, nullptr);
}

GpuTarget::GpuTarget(const std::vector<const GpuTexture*>& colors) : size_(colors.at(0)->size()) {
  glCreateFramebuffers(1, &id_);
  std::vector<GLenum> buffers;
  for (const GpuTexture* color : colors) {
    buffers.push_back(GL_COLOR_ATTACHMENT0 + static_cast<GLenum>(buffers.size()));
    glNamedFramebufferTexture(id_, buffers.back(), color->id(), 0);
  }
  glNamedFramebufferDrawBuffers(id_, static_cast<GLsizei>(buffers.size()), buffers.data());
  glCreateRenderbuffers(1, &depth_);
  glNamedRenderbufferStorage(depth_, GL_DEPTH_COMPONENT32F, size_.width, size_.height);
  glNamedFramebufferRenderbuffer(id_, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth_);
  if (glCheckNamedFramebufferStatus(id_, GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
    throw std::runtime_error("เตรียมพื้นที่วาดบนการ์ดจอไม่ได้");
  }
}

GpuTarget::~GpuTarget() {
  glDeleteFramebuffers(1, &id_);
  glDeleteRenderbuffers(1, &depth_);
}

void GpuTarget::bind() const {
  glBindFramebuffer(GL_FRAMEBUFFER, id_);
  glViewport(0, 0, size_.width, size_.height);
}

Eigen::Matrix4f clip_matrix(const Camera& camera, cv::Size size) {
  constexpr float kNear = 0.05f;
  constexpr float kFar = 20.0f;
  const auto focal = static_cast<float>(camera.focal);
  const auto width = static_cast<float>(size.width);
  const auto height = static_cast<float>(size.height);
  Eigen::Matrix4f clip = Eigen::Matrix4f::Zero();
  clip(0, 0) = 2 * focal / width;
  clip(0, 2) = 1 - 2 * static_cast<float>(camera.center.x) / width;
  clip(1, 1) = -2 * focal / height;
  clip(1, 2) = 1 - 2 * static_cast<float>(camera.center.y) / height;
  clip(2, 2) = -(kFar + kNear) / (kFar - kNear);
  clip(2, 3) = -2 * kFar * kNear / (kFar - kNear);
  clip(3, 2) = -1;
  return clip;
}

cv::Mat render_parts(const Gpu& gpu, const std::vector<HeadPart>& parts, const Points& vertices,
                     const Camera& camera, cv::Size size) {
  constexpr int kSamples = 2;  // วาดใหญ่แล้วย่อ ให้ขอบเรียบ
  const cv::Size large = size * kSamples;
  const Eigen::Matrix4f clip =
      clip_matrix({camera.focal * kSamples, camera.center * static_cast<double>(kSamples)}, large);
  const GpuTexture canvas(GL_RGBA8, large, 1);
  const GpuTarget target({&canvas});
  const GpuProgram program(kPartVertex, kPartFragment);
  target.bind();
  glClearColor(40 / 255.0f, 40 / 255.0f, 40 / 255.0f, 1);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  glEnable(GL_DEPTH_TEST);
  program.use();
  glUniformMatrix4fv(program.at("clip"), 1, GL_FALSE, clip.data());
  for (const HeadPart& part : parts) {
    std::vector<float> data;
    for (std::size_t i = 0; i < part.mesh.vertices.size(); ++i) {
      const auto position = vertices.row(part.mesh.vertices[i]);
      data.insert(data.end(), {part.mesh.uvs[i].x(), part.mesh.uvs[i].y(), position.x(), position.y(), position.z()});
    }
    const GpuMesh mesh(data, {2, 3}, part.mesh.triangles.data(), part.mesh.triangles.size());
    const GpuTexture image(part.texture.empty() ? cv::Mat(1, 1, CV_8UC3, cv::Scalar(part.color)) : part.texture);
    image.bind(0);
    mesh.draw();
  }
  glDisable(GL_DEPTH_TEST);
  cv::Mat result;
  cv::resize(canvas.read(CV_8UC3), result, size, 0, 0, cv::INTER_AREA);
  gpu.check("วาดหัว");
  return result;
}

}  // namespace cloneface
