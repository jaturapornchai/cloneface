#include "live_face/face.h"

#include <tiny_gltf.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <tuple>

#include "build_head/render.h"
#include "live_face/noise.h"

namespace cloneface {
namespace {

// อ่านเฉพาะรูปแบบที่ build_head เขียน คือค่าเรียงติดกันไม่มีช่องว่าง
template <typename T>
const T* read(const tinygltf::Model& gltf, int index, int component, int type, std::size_t& count) {
  const tinygltf::Accessor& accessor = gltf.accessors.at(static_cast<std::size_t>(index));
  const tinygltf::BufferView& view = gltf.bufferViews.at(static_cast<std::size_t>(accessor.bufferView));
  const std::vector<unsigned char>& bytes = gltf.buffers.at(static_cast<std::size_t>(view.buffer)).data;
  const std::size_t size = accessor.count * static_cast<std::size_t>(tinygltf::GetNumComponentsInType(static_cast<std::uint32_t>(type))) * sizeof(T);
  const std::size_t start = view.byteOffset + accessor.byteOffset;
  if (accessor.componentType != component || accessor.type != type || view.byteStride != 0 ||
      start + size > bytes.size()) {
    throw std::runtime_error("ข้อมูลใน head.glb ไม่ใช่แบบที่ build_head เขียน");
  }
  count = accessor.count;
  return reinterpret_cast<const T*>(bytes.data() + start);
}

Points read_points(const tinygltf::Model& gltf, int index) {
  std::size_t count = 0;
  const float* data = read<float>(gltf, index, TINYGLTF_COMPONENT_TYPE_FLOAT, TINYGLTF_TYPE_VEC3, count);
  return Eigen::Map<const Points>(data, static_cast<Eigen::Index>(count), 3);
}

cv::Mat read_texture(const tinygltf::Model& gltf, const tinygltf::Material& material) {
  const int texture = material.pbrMetallicRoughness.baseColorTexture.index;
  if (texture < 0) {
    cv::Vec3b color;  // glTF เก็บเป็น RGB ค่าแสงจริง
    for (int i = 0; i < 3; ++i) {
      const double value = material.pbrMetallicRoughness.baseColorFactor.at(static_cast<std::size_t>(i));
      color[2 - i] = cv::saturate_cast<uchar>(
          255 * (value <= 0.0031308 ? value * 12.92 : 1.055 * std::pow(value, 1 / 2.4) - 0.055));
    }
    return cv::Mat(1, 1, CV_8UC3, cv::Scalar(color));
  }
  const tinygltf::Image& image =
      gltf.images.at(static_cast<std::size_t>(gltf.textures.at(static_cast<std::size_t>(texture)).source));
  if (image.bits != 8 || (image.component != 3 && image.component != 4)) {
    throw std::runtime_error("ภาพใน head.glb ต้องเป็นภาพสี 8 bit");
  }
  const cv::Mat pixels(image.height, image.width, CV_8UC(image.component), const_cast<unsigned char*>(image.image.data()));
  cv::Mat bgr;
  cv::cvtColor(pixels, bgr, image.component == 3 ? cv::COLOR_RGB2BGR : cv::COLOR_RGBA2BGR);
  return bgr;
}

// glTF ของ build_head ไม่มีทิศผิวตามสีหน้า จึงคำนวณจากรูปทรง โดยรวมจุดที่ซ้ำกันตรงรอยต่อของผัง uv ก่อน
void add_normal_offsets(ModelPart& part) {
  std::map<std::tuple<float, float, float>, std::int32_t> seen;
  std::vector<std::int32_t> welded(static_cast<std::size_t>(part.positions.rows()));
  std::vector<Eigen::Index> first;
  for (Eigen::Index v = 0; v < part.positions.rows(); ++v) {
    const auto [at, added] = seen.try_emplace({part.positions(v, 0), part.positions(v, 1), part.positions(v, 2)}, static_cast<std::int32_t>(first.size()));
    if (added) first.push_back(v);
    welded[static_cast<std::size_t>(v)] = at->second;
  }
  std::vector<std::int32_t> triangles;
  triangles.reserve(part.triangles.size());
  for (const std::uint32_t v : part.triangles) triangles.push_back(welded[v]);
  const auto normals = [&](const Points* offset) {
    Points positions(static_cast<Eigen::Index>(first.size()), 3);
    for (std::size_t i = 0; i < first.size(); ++i) {
      positions.row(static_cast<Eigen::Index>(i)) = part.positions.row(first[i]);
      if (offset) positions.row(static_cast<Eigen::Index>(i)) += offset->row(first[i]);
    }
    return vertex_normals(positions, triangles);
  };
  const Points neutral = normals(nullptr);
  part.normal_offsets.resize(part.offsets.size());
  cv::parallel_for_({0, static_cast<int>(part.offsets.size())}, [&](const cv::Range& range) {
    for (int c = range.start; c < range.end; ++c) {
      const auto channel = static_cast<std::size_t>(c);
      const Points change = normals(&part.offsets[channel]) - neutral;
      Points& result = part.normal_offsets[channel];
      result.resize(part.positions.rows(), 3);
      for (Eigen::Index v = 0; v < result.rows(); ++v) result.row(v) = change.row(welded[static_cast<std::size_t>(v)]);
    }
  });
}

}  // namespace

Face load_photo_face(const std::filesystem::path& glb, const std::wstring& name) {
  tinygltf::Model gltf;
  tinygltf::TinyGLTF loader;
  std::string error, warning;
  if (!loader.LoadBinaryFromFile(&gltf, &error, &warning, glb.string())) {
    throw std::runtime_error("อ่าน " + glb.string() + " ไม่ได้: " + error);
  }
  const tinygltf::Mesh& mesh = gltf.meshes.at(0);
  Face result;
  result.name = name;
  const tinygltf::Value& names = mesh.extras.Get("targetNames");
  for (std::size_t i = 0; i < names.ArrayLen(); ++i) {
    result.expression_names.push_back(names.Get(static_cast<int>(i)).Get<std::string>());
  }

  const std::vector<int>& joints = gltf.skins.at(0).joints;
  if (joints.size() != kJointCount) throw std::runtime_error("head.glb ต้องมีข้อต่อ 4 จุด");
  result.joint_parents.assign(kJointCount, -1);
  for (int j = 0; j < kJointCount; ++j) {
    const tinygltf::Node& node = gltf.nodes.at(static_cast<std::size_t>(joints[static_cast<std::size_t>(j)]));
    for (const int child : node.children) {
      const auto found = std::find(joints.begin(), joints.end(), child);
      if (found != joints.end()) result.joint_parents[static_cast<std::size_t>(found - joints.begin())] = j;
    }
  }
  for (int j = 0; j < kJointCount; ++j) {
    const std::vector<double>& offset = gltf.nodes[static_cast<std::size_t>(joints[static_cast<std::size_t>(j)])].translation;
    result.joints.col(j) = Eigen::Vector3d(offset.at(0), offset.at(1), offset.at(2)).cast<float>();
    const int parent = result.joint_parents[static_cast<std::size_t>(j)];
    if (parent >= 0) result.joints.col(j) += result.joints.col(parent);
  }

  for (const tinygltf::Primitive& primitive : mesh.primitives) {
    const tinygltf::Material& material = gltf.materials.at(static_cast<std::size_t>(primitive.material));
    ModelPart part;
    part.name = material.name;
    part.surface = part.name == "eyes" ? Surface::kEye : Surface::kBaked;
    part.texture = read_texture(gltf, material);
    part.positions = read_points(gltf, primitive.attributes.at("POSITION"));
    part.normals = read_points(gltf, primitive.attributes.at("NORMAL"));
    const auto vertices = static_cast<std::size_t>(part.positions.rows());
    std::size_t count = 0;
    const auto* uvs = read<Eigen::Vector2f>(gltf, primitive.attributes.at("TEXCOORD_0"), TINYGLTF_COMPONENT_TYPE_FLOAT,
                                            TINYGLTF_TYPE_VEC2, count);
    if (count != vertices) throw std::runtime_error("จำนวนจุดใน head.glb ไม่ตรงกัน");
    part.uvs.assign(uvs, uvs + count);
    const float* weights = read<float>(gltf, primitive.attributes.at("WEIGHTS_0"), TINYGLTF_COMPONENT_TYPE_FLOAT,
                                       TINYGLTF_TYPE_VEC4, count);
    if (count != vertices) throw std::runtime_error("จำนวนจุดใน head.glb ไม่ตรงกัน");
    // build_head เขียนน้ำหนักช่องที่ j เป็นของข้อต่อ j เสมอ
    part.weights = Eigen::Map<const JointWeights>(weights, static_cast<Eigen::Index>(count), kJointCount);
    const auto* triangles = read<std::uint32_t>(gltf, primitive.indices, TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT,
                                                TINYGLTF_TYPE_SCALAR, count);
    part.triangles.assign(triangles, triangles + count);
    if (primitive.targets.size() != result.expression_names.size()) {
      throw std::runtime_error("จำนวนช่องสีหน้าใน head.glb ไม่ตรงกับชื่อ");
    }
    for (const auto& target : primitive.targets) {
      part.offsets.push_back(read_points(gltf, target.at("POSITION")));
      if (part.offsets.back().rows() != part.positions.rows()) {
        throw std::runtime_error("จำนวนจุดใน head.glb ไม่ตรงกัน");
      }
    }
    add_normal_offsets(part);
    for (Eigen::Index v = 0; v < part.positions.rows(); ++v) {
      // ไหล่อยู่กับลำตัว ให้คอหมุนโดยไม่ดันเสื้อ
      part.weights.row(v) *= smooth(0.125f, 0.165f, part.positions(v, 1));
    }
    part.tints = Points::Ones(part.positions.rows(), 3);
    result.parts.push_back(std::move(part));
  }
  // สีผิวกลางจากแก้มสองข้าง ให้แขนขาเข้ากับหน้า
  const ModelPart& skin = result.parts.at(0);
  cv::Vec3d sum;
  int samples = 0;
  for (Eigen::Index v = 0; v < skin.positions.rows(); ++v) {
    const Eigen::Vector3f p = skin.positions.row(v).transpose();
    const Eigen::Vector3f eye = result.joints.col(p.x() > 0 ? kLeftEye : kRightEye);
    if (std::abs(p.x() - eye.x()) > 0.012f || std::abs(p.y() - eye.y() + 0.045f) > 0.01f || p.z() < eye.z()) continue;
    const Eigen::Vector2f& uv = skin.uvs[static_cast<std::size_t>(v)];
    sum += skin.texture.at<cv::Vec3b>(std::min(skin.texture.rows - 1, cvFloor(uv.y() * skin.texture.rows)),
                                      std::min(skin.texture.cols - 1, cvFloor(uv.x() * skin.texture.cols)));
    ++samples;
  }
  if (samples == 0) throw std::runtime_error("หาแก้มใน head.glb ไม่เจอ");
  result.skin_tone = sum / (255.0 * samples);
  return result;
}

}  // namespace cloneface
