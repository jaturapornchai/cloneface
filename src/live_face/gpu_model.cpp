#include "live_face/gpu_model.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace cloneface {
namespace {

// position, normal, uv, tint, weights, limb, flex ตรงกับ location ใน stage.cpp
constexpr std::array<int, 7> kSizes = {3, 3, 2, 3, 4, 4, 2};
constexpr int kStride = 21;

template <typename T>
GLuint make_buffer(const std::vector<T>& data) {
  GLuint buffer = 0;
  glCreateBuffers(1, &buffer);
  glNamedBufferStorage(buffer, static_cast<GLsizeiptr>(data.size() * sizeof(T)), data.data(), 0);
  return buffer;
}

std::vector<float> vertex_data(const ModelPart& part) {
  std::vector<float> data;
  data.reserve(static_cast<std::size_t>(part.positions.rows()) * kStride);
  for (Eigen::Index v = 0; v < part.positions.rows(); ++v) {
    const auto at = static_cast<std::size_t>(v);
    for (int k = 0; k < 3; ++k) data.push_back(part.positions(v, k));
    for (int k = 0; k < 3; ++k) data.push_back(part.normals(v, k));
    for (int k = 0; k < 2; ++k) data.push_back(part.uvs[at][k]);
    for (int k = 0; k < 3; ++k) data.push_back(part.tints(v, k));
    for (int k = 0; k < kJointCount; ++k) data.push_back(part.weights(v, k));
    for (int k = 0; k < 4; ++k) data.push_back(part.limbs.rows() == 0 ? 0.0f : part.limbs(v, k));
    for (int k = 0; k < 2; ++k) data.push_back(part.flex.empty() ? 0.0f : part.flex[at][k]);
  }
  return data;
}

std::vector<float> offset_data(const ModelPart& part) {
  std::vector<float> data;
  data.reserve(part.offsets.size() * static_cast<std::size_t>(part.positions.rows()) * 6);
  for (std::size_t c = 0; c < part.offsets.size(); ++c) {
    for (Eigen::Index v = 0; v < part.positions.rows(); ++v) {
      for (int k = 0; k < 3; ++k) data.push_back(part.offsets[c](v, k));
      for (int k = 0; k < 3; ++k) data.push_back(part.normal_offsets[c](v, k));
    }
  }
  return data;
}

// ความสูงของผิวบนสุดในแท่งตั้งรอบ (x, z) นับเฉพาะผิวที่หงายขึ้นอย่างน้อย upward ไม่นับเส้นผมไม่กี่เส้นที่ชี้โด่
float top_at(const std::vector<ModelPart>& parts, float x, float z, float radius, float upward) {
  std::vector<float> heights;
  for (const ModelPart& part : parts) {
    for (Eigen::Index v = 0; v < part.positions.rows(); ++v) {
      if (part.normals(v, 1) >= upward && std::hypot(part.positions(v, 0) - x, part.positions(v, 2) - z) < radius) heights.push_back(part.positions(v, 1));
    }
  }
  if (heights.empty()) return -10;
  const auto high = heights.begin() + static_cast<std::ptrdiff_t>(heights.size() * 97 / 100);
  std::nth_element(heights.begin(), high, heights.end());
  return *high;
}

}  // namespace

GpuModel::Piece::Piece(const ModelPart& part)
    : vertices(make_buffer(vertex_data(part))),
      triangles(make_buffer(part.triangles)),
      index_count(static_cast<GLsizei>(part.triangles.size())),
      bundle(part.bundle),
      texture(part.texture.empty() ? cv::Mat(1, 1, CV_8UC3, cv::Scalar::all(255)) : part.texture),
      surface(part.surface),
      tone(part.tone) {
  glTextureParameteri(texture.id(), GL_TEXTURE_WRAP_S, GL_REPEAT);
  glTextureParameterf(texture.id(), GL_TEXTURE_MAX_ANISOTROPY, 8);
  if (!part.relief.empty()) {
    relief = std::make_unique<GpuTexture>(GL_R16, part.relief.size(), 1 + cvFloor(std::log2(std::max(part.relief.cols, part.relief.rows))));
    glTextureSubImage2D(relief->id(), 0, 0, 0, part.relief.cols, part.relief.rows, GL_RED, GL_UNSIGNED_SHORT, part.relief.data);
    glGenerateTextureMipmap(relief->id());
    glTextureParameteri(relief->id(), GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
  }
  if (part.offsets.empty()) return;
  offsets = make_buffer(offset_data(part));
  moving_vertices = static_cast<int>(part.positions.rows());
}

GpuModel::Piece::~Piece() {
  const GLuint buffers[] = {vertices, triangles, offsets};
  glDeleteBuffers(3, buffers);
}

GpuModel::GpuModel(const std::vector<ModelPart>& parts) : crown_(top_at(parts, 0, 0, 0.03f, -1)), shoulder_(top_at(parts, kShoulderPerch, 0.012f, 0.012f, 0.6f)) {
  for (const ModelPart& part : parts) pieces_.push_back(std::make_unique<Piece>(part));
}

GLuint GpuModel::make_array() {
  GLuint array = 0, offset = 0;
  glCreateVertexArrays(1, &array);
  for (GLuint i = 0; i < kSizes.size(); ++i) {
    glEnableVertexArrayAttrib(array, i);
    glVertexArrayAttribFormat(array, i, kSizes[i], GL_FLOAT, GL_FALSE, offset * static_cast<GLuint>(sizeof(float)));
    glVertexArrayAttribBinding(array, i, 0);
    offset += static_cast<GLuint>(kSizes[i]);
  }
  return array;
}

void GpuModel::use(const Piece& piece, GLuint array) {
  glVertexArrayVertexBuffer(array, 0, piece.vertices, 0, kStride * static_cast<GLsizei>(sizeof(float)));
  glVertexArrayElementBuffer(array, piece.triangles);
  glBindVertexArray(array);
}

}  // namespace cloneface
