#include "build_head/glb.h"

#define TINYGLTF_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <tiny_gltf.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>

#include "build_head/render.h"

namespace cloneface {
namespace {

// glTF เก็บสีวัสดุเป็นค่าแสงจริง ไม่ใช่ sRGB
double linear(float srgb) {
  const double value = srgb / 255.0;
  return value <= 0.04045 ? value / 12.92 : std::pow((value + 0.055) / 1.055, 2.4);
}

class Writer {
 public:
  Writer() { gltf_.buffers.emplace_back(); }

  tinygltf::Model& gltf() { return gltf_; }

  int view(const void* data, std::size_t size, int target) {
    std::vector<unsigned char>& bytes = gltf_.buffers[0].data;
    bytes.resize((bytes.size() + 3) / 4 * 4);
    tinygltf::BufferView result;
    result.buffer = 0;
    result.byteOffset = bytes.size();
    result.byteLength = size;
    result.target = target;
    const auto* first = static_cast<const unsigned char*>(data);
    bytes.insert(bytes.end(), first, first + size);
    gltf_.bufferViews.push_back(result);
    return static_cast<int>(gltf_.bufferViews.size()) - 1;
  }

  int accessor(const void* data, std::size_t bytes, std::size_t count, int component, int type, int target) {
    tinygltf::Accessor result;
    result.bufferView = view(data, bytes, target);
    result.componentType = component;
    result.count = count;
    result.type = type;
    gltf_.accessors.push_back(result);
    return static_cast<int>(gltf_.accessors.size()) - 1;
  }

  int floats(const std::vector<float>& values, int type) {
    return accessor(values.data(), values.size() * sizeof(float),
                    values.size() / static_cast<std::size_t>(tinygltf::GetNumComponentsInType(type)),
                    TINYGLTF_COMPONENT_TYPE_FLOAT, type, TINYGLTF_TARGET_ARRAY_BUFFER);
  }

  // glTF บังคับให้บอกขอบเขตของตำแหน่ง
  int positions(const Points& points) {
    const int index = floats({points.data(), points.data() + points.size()}, TINYGLTF_TYPE_VEC3);
    const Eigen::RowVector3d low = points.colwise().minCoeff().cast<double>();
    const Eigen::RowVector3d high = points.colwise().maxCoeff().cast<double>();
    gltf_.accessors.back().minValues = {low.x(), low.y(), low.z()};
    gltf_.accessors.back().maxValues = {high.x(), high.y(), high.z()};
    return index;
  }

  int material(const HeadPart& part) {
    tinygltf::Material result;
    result.name = part.name;
    result.pbrMetallicRoughness.metallicFactor = 0;
    result.pbrMetallicRoughness.roughnessFactor = part.roughness;
    if (part.texture.empty()) {
      result.pbrMetallicRoughness.baseColorFactor = {linear(part.color[2]), linear(part.color[1]),
                                                     linear(part.color[0]), 1.0};
    } else {
      std::vector<unsigned char> jpeg;
      if (!cv::imencode(".jpg", part.texture, jpeg, {cv::IMWRITE_JPEG_QUALITY, 95})) {
        throw std::runtime_error("บีบอัด texture ไม่ได้: " + part.name);
      }
      tinygltf::Image image;
      image.name = part.name;
      image.mimeType = "image/jpeg";
      image.bufferView = view(jpeg.data(), jpeg.size(), 0);
      gltf_.images.push_back(image);
      tinygltf::Texture texture;
      texture.source = static_cast<int>(gltf_.images.size()) - 1;
      texture.sampler = 0;
      gltf_.textures.push_back(texture);
      result.pbrMetallicRoughness.baseColorTexture.index = static_cast<int>(gltf_.textures.size()) - 1;
    }
    gltf_.materials.push_back(result);
    return static_cast<int>(gltf_.materials.size()) - 1;
  }

 private:
  tinygltf::Model gltf_;
};

Points pick(const Points& points, const std::vector<int>& vertices) {
  Points result(static_cast<Eigen::Index>(vertices.size()), 3);
  for (std::size_t i = 0; i < vertices.size(); ++i) result.row(static_cast<Eigen::Index>(i)) = points.row(vertices[i]);
  return result;
}

tinygltf::Primitive primitive(Writer& writer, const GnmModel& model, const Points& vertices, const Points& normals,
                              const std::vector<Points>& offsets, const HeadPart& part) {
  const MeshPart& mesh = part.mesh;
  std::vector<float> uvs, weights;
  std::vector<unsigned char> joints;
  for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
    uvs.insert(uvs.end(), {mesh.uvs[i].x(), mesh.uvs[i].y()});
    const Eigen::VectorXf weight = model.joint_weights(mesh.vertices[i]);
    for (Eigen::Index j = 0; j < 4; ++j) {
      weights.push_back(weight[j]);
      // glTF ให้ช่องที่น้ำหนักเป็นศูนย์ชี้ข้อต่อ 0
      joints.push_back(weight[j] > 0 ? static_cast<unsigned char>(j) : static_cast<unsigned char>(0));
    }
  }
  tinygltf::Primitive result;
  result.mode = TINYGLTF_MODE_TRIANGLES;
  result.attributes["POSITION"] = writer.positions(pick(vertices, mesh.vertices));
  const Points part_normals = pick(normals, mesh.vertices);
  result.attributes["NORMAL"] =
      writer.floats({part_normals.data(), part_normals.data() + part_normals.size()}, TINYGLTF_TYPE_VEC3);
  result.attributes["TEXCOORD_0"] = writer.floats(uvs, TINYGLTF_TYPE_VEC2);
  result.attributes["JOINTS_0"] =
      writer.accessor(joints.data(), joints.size(), mesh.vertices.size(), TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE,
                      TINYGLTF_TYPE_VEC4, TINYGLTF_TARGET_ARRAY_BUFFER);
  result.attributes["WEIGHTS_0"] = writer.floats(weights, TINYGLTF_TYPE_VEC4);
  result.indices = writer.accessor(mesh.triangles.data(), mesh.triangles.size() * sizeof(std::uint32_t),
                                   mesh.triangles.size(), TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT,
                                   TINYGLTF_TYPE_SCALAR, TINYGLTF_TARGET_ELEMENT_ARRAY_BUFFER);
  for (const Points& offset : offsets) {
    result.targets.push_back({{"POSITION", writer.positions(pick(offset, mesh.vertices))}});
  }
  result.material = writer.material(part);
  return result;
}

// ข้อต่อเรียงเลขเดียวกับโมเดล จึงเป็น node 0-3
void add_joints(Writer& writer, const GnmModel& model, const Points& joints) {
  tinygltf::Model& gltf = writer.gltf();
  tinygltf::Skin skin;
  skin.name = "head_rig";
  std::vector<float> inverse_binds;
  for (Eigen::Index j = 0; j < joints.rows(); ++j) {
    const int parent = j == 0 ? -1 : model.joint_parents()[static_cast<std::size_t>(j)];
    Eigen::RowVector3f offset = joints.row(j);
    if (parent >= 0) offset -= joints.row(parent);
    tinygltf::Node node;
    node.name = model.joint_names()[static_cast<std::size_t>(j)];
    node.translation = {offset.x(), offset.y(), offset.z()};
    gltf.nodes.push_back(node);
    if (parent >= 0) gltf.nodes[static_cast<std::size_t>(parent)].children.push_back(static_cast<int>(j));
    skin.joints.push_back(static_cast<int>(j));
    inverse_binds.insert(inverse_binds.end(), {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -joints(j, 0), -joints(j, 1),
                                               -joints(j, 2), 1});
  }
  skin.skeleton = 0;
  skin.inverseBindMatrices = writer.accessor(inverse_binds.data(), inverse_binds.size() * sizeof(float),
                                             static_cast<std::size_t>(joints.rows()), TINYGLTF_COMPONENT_TYPE_FLOAT,
                                             TINYGLTF_TYPE_MAT4, 0);
  gltf.skins.push_back(skin);
}

}  // namespace

void save_glb(const std::filesystem::path& path, const GnmModel& model, const GnmModel& expressions,
              const Eigen::VectorXf& identity, const std::vector<HeadPart>& parts) {
  if (expressions.triangles() != model.triangles()) {
    throw std::invalid_argument("blendshape กับหัวใช้ mesh คนละแบบ");
  }
  GnmParameters parameters = model.neutral();
  parameters.identity = identity;
  const Points vertices = model.vertices(parameters);
  const Points normals = vertex_normals(vertices, model.triangles());
  std::vector<Points> offsets;
  tinygltf::Value::Array names;
  for (std::size_t i = 0; i < expressions.expression_names().size(); ++i) {
    offsets.push_back(expressions.expression_offsets(static_cast<Eigen::Index>(i)));
    names.emplace_back(expressions.expression_names()[i]);
  }

  Writer writer;
  tinygltf::Model& gltf = writer.gltf();
  gltf.asset.version = "2.0";
  gltf.asset.generator = "cloneface build_head";
  tinygltf::Sampler sampler;
  sampler.minFilter = TINYGLTF_TEXTURE_FILTER_LINEAR_MIPMAP_LINEAR;
  sampler.magFilter = TINYGLTF_TEXTURE_FILTER_LINEAR;
  sampler.wrapS = sampler.wrapT = TINYGLTF_TEXTURE_WRAP_CLAMP_TO_EDGE;
  gltf.samplers.push_back(sampler);
  add_joints(writer, model, model.joints(identity));

  tinygltf::Mesh mesh;
  mesh.name = "head";
  for (const HeadPart& part : parts) {
    mesh.primitives.push_back(primitive(writer, model, vertices, normals, offsets, part));
  }
  mesh.weights.assign(offsets.size(), 0.0);
  mesh.extras = tinygltf::Value(tinygltf::Value::Object{{"targetNames", tinygltf::Value(names)}});
  gltf.meshes.push_back(mesh);
  tinygltf::Node node;
  node.name = "head_mesh";
  node.mesh = 0;
  node.skin = 0;
  gltf.nodes.push_back(node);
  tinygltf::Scene scene;
  scene.nodes = {0, static_cast<int>(gltf.nodes.size()) - 1};
  gltf.scenes.push_back(scene);
  gltf.defaultScene = 0;

  std::ofstream file(path, std::ios::binary);
  tinygltf::TinyGLTF writer_io;
  if (!file || !writer_io.WriteGltfSceneToStream(&gltf, file, false, true) || !file.flush()) {
    throw std::runtime_error("บันทึก head.glb ไม่ได้");
  }
}

}  // namespace cloneface
