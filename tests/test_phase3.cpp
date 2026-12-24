// หัวจำลองที่รู้สีจริง: ถ่ายเป็นหลายมุมแสงไม่เท่ากัน ใส่สีกลับลงผิว แล้วเทียบกับสีจริง จากนั้นอ่าน GLB กลับมาเทียบกับโมเดล
#include <windows.h>

#include <tiny_gltf.h>

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include "build_head/glb.h"
#include "build_head/gpu.h"
#include "build_head/head_mesh.h"
#include "build_head/render.h"
#include "build_head/texture.h"

namespace {

// เกณฑ์ตั้งไว้ก่อนรันครั้งแรก หน่วยเป็นระดับสี 0-255 วัดที่ผิวหน้า (hockey_mask)
constexpr double kMaxMedianError = 3;
constexpr double kMaxError95 = 10;
constexpr double kMaxGainError = 0.03;
constexpr double kMaxVertexErrorMm = 0.001;

struct Shot {
  float yaw, pitch;
  float gain;  // ความสว่างของรูปเทียบกับหน้าตรง
};
const std::vector<Shot> kShots = {{0, 0, 1},     {-30, 0, 0.85f}, {30, 0, 1.12f}, {-55, 0, 0.8f},
                                  {55, 0, 1.15f}, {0, 15, 0.95f},  {0, -15, 1.05f}};

bool report(const std::string& name, bool passed, const std::string& detail) {
  std::cout << (passed ? "ผ่าน  " : "ไม่ผ่าน ") << name << ": " << detail << '\n';
  return passed;
}

double percentile(std::vector<double> values, double fraction) {
  const auto at = values.begin() + static_cast<std::ptrdiff_t>(fraction * static_cast<double>(values.size() - 1));
  std::nth_element(values.begin(), at, values.end());
  return *at;
}

// สีผิวที่มีลายกว้างราว 2 ซม. ให้รู้ทันทีถ้าฉายผิดตำแหน่ง ส่วนลูกตาและในปากเป็นเขียวสดที่ต้องไม่เปื้อนผิว
std::vector<cv::Vec3f> true_colors(const cloneface::GnmModel& model, const cloneface::Points& head) {
  std::vector<cv::Vec3f> colors(static_cast<std::size_t>(head.rows()), {0, 255, 0});
  std::vector<int> skin = model.group("skin");
  for (const char* hidden : {"mouth_sock", "eye_sockets"}) {
    for (const int v : model.group(hidden)) std::erase(skin, v);
  }
  for (const int v : skin) {
    const float a = std::sin(head(v, 0) * 300), b = std::sin(head(v, 1) * 300), c = std::cos(head(v, 2) * 200);
    colors[static_cast<std::size_t>(v)] = {110 + 25 * a, 135 + 25 * b, 180 + 20 * c};
  }
  return colors;
}

bool baking_works(const cloneface::Gpu& gpu, const cloneface::GnmModel& model, const Eigen::VectorXf& identity,
                  cv::Mat& texture) {
  cloneface::GnmParameters neutral = model.neutral();
  neutral.identity = identity;
  const std::vector<cv::Vec3f> truth = true_colors(model, model.vertices(neutral));

  std::vector<cloneface::PhotoView> views;
  for (const Shot& shot : kShots) {
    cloneface::GnmParameters parameters = neutral;
    parameters.rotations(1, 0) = -shot.pitch * std::numbers::pi_v<float> / 180;
    parameters.rotations(1, 1) = shot.yaw * std::numbers::pi_v<float> / 180;
    parameters.translation = Eigen::RowVector3f(0, -0.26f, -0.6f);
    std::vector<cv::Vec3f> colors = truth;
    for (cv::Vec3f& color : colors) color *= shot.gain;
    cv::Mat photo(1080, 1920, CV_8UC3, cv::Scalar(255, 0, 255));  // ฉากหลังสีม่วงสด ต้องไม่ติดมาบนผิว
    const cloneface::Camera camera{1600, {960, 540}};
    const cloneface::Points vertices = model.vertices(parameters);
    cloneface::draw_colors(vertices, model.triangles(), colors, camera, photo);
    views.push_back({photo, vertices, camera});
  }
  const cloneface::SkinTexture skin = cloneface::bake_skin(gpu, model, identity, views, 2048);
  texture = skin.image;

  double gain_error = 0;
  for (std::size_t i = 0; i < kShots.size(); ++i) {
    for (int c = 0; c < 3; ++c) {
      gain_error = std::max(gain_error, std::abs(skin.gains[i][c] * kShots[i].gain / skin.gains[0][c] - 1.0));
    }
  }
  const cloneface::MeshPart part = cloneface::select_part(model, "skin");
  std::vector<bool> face(truth.size(), false);
  for (const int v : model.group("hockey_mask")) face[static_cast<std::size_t>(v)] = true;
  std::vector<double> errors;
  int strange = 0;
  for (std::size_t i = 0; i < part.vertices.size(); ++i) {
    const auto v = static_cast<std::size_t>(part.vertices[i]);
    const cv::Point at(static_cast<int>(part.uvs[i].x() * 2048), static_cast<int>(part.uvs[i].y() * 2048));
    const cv::Vec3f color = texture.at<cv::Vec3b>(at);
    if (face[v]) errors.push_back(cv::norm(color - truth[v], cv::NORM_INF));
    // ทุกสีจริงบนผิวมีแดงมากกว่าน้ำเงิน และเขียวไม่เกินแดงมาก ม่วงหรือเขียวสดคือสีที่เปื้อนมา
    strange += color[0] > color[2] + 25 || color[1] > color[2] + 40;
  }
  const double median = percentile(errors, 0.5), error95 = percentile(errors, 0.95);
  bool passed = report("สีผิวหน้าตรงกับสีจริง", median <= kMaxMedianError && error95 <= kMaxError95,
                       "ค่ากลาง " + std::to_string(median) + ", 95% ไม่เกิน " + std::to_string(error95));
  passed &= report("ปรับแสงข้ามรูปให้เท่ากัน", gain_error <= kMaxGainError, "คลาดสูงสุด " + std::to_string(gain_error));
  passed &= report("ฉากหลัง ลูกตา ในปากไม่เปื้อนผิว", strange == 0, std::to_string(strange) + " จุด");
  return passed;
}

template <typename T>
std::vector<T> read(const tinygltf::Model& gltf, int accessor_index) {
  const tinygltf::Accessor& accessor = gltf.accessors.at(static_cast<std::size_t>(accessor_index));
  const tinygltf::BufferView& view = gltf.bufferViews.at(static_cast<std::size_t>(accessor.bufferView));
  std::vector<T> values(accessor.count * static_cast<std::size_t>(tinygltf::GetNumComponentsInType(accessor.type)));
  std::memcpy(values.data(), gltf.buffers.at(0).data.data() + view.byteOffset + accessor.byteOffset,
              values.size() * sizeof(T));
  return values;
}

// คำนวณหัวจากข้อมูลในไฟล์อย่างเดียว แบบที่โปรแกรมอื่นทำ แล้วเทียบกับโมเดล
bool glb_works(const cloneface::GnmModel& model, const cloneface::GnmModel& expressions,
               const Eigen::VectorXf& identity, const cv::Mat& texture, const std::filesystem::path& path) {
  const std::vector<cloneface::HeadPart> parts = cloneface::head_parts(model, texture);
  cloneface::save_glb(path, model, expressions, identity, parts);
  tinygltf::Model gltf;
  tinygltf::TinyGLTF loader;
  std::string error, warning;
  const bool loaded = loader.LoadBinaryFromFile(&gltf, &error, &warning, path.string());
  std::filesystem::remove(path);
  if (!report("อ่าน GLB กลับ", loaded && error.empty() && warning.empty(), error + warning)) return false;

  // อ้าปากและหันหัวกับลูกตา ใช้ทั้ง blendshape และข้อต่อพร้อมกัน
  const auto& names = expressions.expression_names();
  const std::size_t jaw = std::find(names.begin(), names.end(), "jaw_drop") - names.begin();
  cloneface::GnmParameters pose = model.neutral();
  pose.identity = identity;
  pose.rotations.row(1) << 0.1f, 0.4f, 0;
  pose.rotations.row(2) << 0, 0.2f, 0;
  const cloneface::Points rest = model.joints(identity);
  std::vector<Eigen::Affine3f> transforms;
  for (int j = 0; j < 4; ++j) {
    const std::vector<double>& t = gltf.nodes.at(j).translation;
    Eigen::Affine3f local = Eigen::Translation3f(static_cast<float>(t[0]), static_cast<float>(t[1]),
                                                 static_cast<float>(t[2])) * Eigen::Affine3f::Identity();
    const Eigen::Vector3f turn = pose.rotations.row(j);
    if (turn.norm() > 0) local.rotate(Eigen::AngleAxisf(turn.norm(), turn.normalized()));
    int parent = -1;
    for (int k = 0; k < j; ++k) {
      const std::vector<int>& children = gltf.nodes.at(k).children;
      if (std::find(children.begin(), children.end(), j) != children.end()) parent = k;
    }
    transforms.push_back(parent < 0 ? local : transforms[parent] * local);
  }
  const std::vector<float> inverse = read<float>(gltf, gltf.skins.at(0).inverseBindMatrices);

  // โมเดล HEAD ไม่มีช่อง jaw_drop ตรงๆ จึงคำนวณค่าคาดหวังจาก OPENXR_HEAD โดยบวกส่วนต่างของรูปหน้าก่อนหมุน
  cloneface::GnmParameters still = model.neutral();
  still.identity = identity;
  cloneface::Points expected = model.vertices(still) + expressions.expression_offsets(static_cast<Eigen::Index>(jaw));
  std::vector<Eigen::Affine3f> world;
  for (int j = 0; j < 4; ++j) {
    const int parent = j == 0 ? -1 : model.joint_parents()[static_cast<std::size_t>(j)];
    const Eigen::Vector3f pivot = rest.row(j);
    const Eigen::Vector3f turn = pose.rotations.row(j);
    Eigen::Affine3f spin = Eigen::Affine3f::Identity();
    if (turn.norm() > 0) {
      spin = Eigen::Translation3f(pivot) * Eigen::AngleAxisf(turn.norm(), turn.normalized()) *
             Eigen::Translation3f(-pivot);
    }
    world.push_back(parent < 0 ? spin : world[parent] * spin);
  }
  for (Eigen::Index v = 0; v < expected.rows(); ++v) {
    const Eigen::VectorXf weights = model.joint_weights(static_cast<int>(v));
    const Eigen::Vector3f p = expected.row(v);
    Eigen::Vector3f moved = Eigen::Vector3f::Zero();
    for (int j = 0; j < 4; ++j) moved += weights[j] * (world[j] * p);
    expected.row(v) = moved;
  }

  double worst = 0;
  std::size_t triangles = 0;
  bool complete = gltf.meshes.at(0).primitives.size() == parts.size();
  for (std::size_t i = 0; i < parts.size() && complete; ++i) {
    const tinygltf::Primitive& primitive = gltf.meshes[0].primitives[i];
    complete &= primitive.targets.size() == names.size();
    const std::vector<float> position = read<float>(gltf, primitive.attributes.at("POSITION"));
    const std::vector<float> moved = read<float>(gltf, primitive.targets.at(jaw).at("POSITION"));
    const std::vector<float> weights = read<float>(gltf, primitive.attributes.at("WEIGHTS_0"));
    const std::vector<unsigned char> joints = read<unsigned char>(gltf, primitive.attributes.at("JOINTS_0"));
    triangles += read<std::uint32_t>(gltf, primitive.indices).size() / 3;
    for (std::size_t v = 0; v < position.size() / 3; ++v) {
      const Eigen::Vector3f p = Eigen::Map<const Eigen::Vector3f>(&position[3 * v]) +
                                Eigen::Map<const Eigen::Vector3f>(&moved[3 * v]);
      Eigen::Vector3f result = Eigen::Vector3f::Zero();
      for (std::size_t k = 4 * v; k < 4 * v + 4; ++k) {
        const Eigen::Map<const Eigen::Matrix4f> bind(&inverse[16 * joints[k]]);
        result += weights[k] * (transforms[joints[k]] * (bind * p.homogeneous()).head<3>());
      }
      worst = std::max<double>(worst, (result.transpose() - expected.row(parts[i].mesh.vertices[v])).norm());
    }
  }
  const tinygltf::Value& stored = gltf.meshes[0].extras.Get("targetNames");
  complete &= stored.IsArray() && stored.ArrayLen() == names.size();
  for (std::size_t i = 0; i < names.size() && complete; ++i) {
    complete &= stored.Get(static_cast<int>(i)).Get<std::string>() == names[i];
  }
  const std::size_t hidden = model.group("eye_interiors").empty() ? 0 : cloneface::select_part(model, "eye_interiors").triangles.size() / 3;
  complete &= triangles + hidden == model.triangles().size() / 3;
  complete &= gltf.images.size() == 2 && gltf.images[0].width == texture.cols;
  bool passed = report("GLB มีครบ", complete, std::to_string(names.size()) + " blendshape, " +
                                                  std::to_string(triangles) + " สามเหลี่ยม, " +
                                                  std::to_string(gltf.images.size()) + " ภาพ");
  passed &= report("อ้าปากและหันหัวจาก GLB ตรงกับโมเดล", worst * 1000 <= kMaxVertexErrorMm,
                   "คลาดสูงสุด " + std::to_string(worst * 1000) + " มม.");
  return passed;
}

}  // namespace

int main(int argc, char** argv) {
  SetConsoleOutputCP(CP_UTF8);
  try {
    if (argc < 2) throw std::invalid_argument("ใช้: test_phase3 <โฟลเดอร์โปรเจกต์>");
    const std::string root = argv[1];
    const cloneface::GnmModel model(root + "/models/gnm/gnm_head.npz");
    const cloneface::GnmModel expressions(root + "/models/gnm/gnm_openxr_head.npz");
    std::mt19937 random(7);
    std::normal_distribution<float> normal(0, 0.7f);
    const Eigen::VectorXf identity =
        Eigen::VectorXf::NullaryExpr(model.neutral().identity.size(), [&] { return normal(random); });
    const cloneface::Gpu gpu;
    std::cout << "การ์ดจอ: " << gpu.name() << '\n';
    cv::Mat texture;
    bool passed = baking_works(gpu, model, identity, texture);
    passed &= glb_works(model, expressions, identity, texture,
                        std::filesystem::path(root) / "build" / "test_phase3.glb");
    return passed ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "ผิดพลาด: " << error.what() << '\n';
    return 1;
  }
}
