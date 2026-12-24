#include "core/gnm_model.h"

#include <algorithm>
#include <stdexcept>

#include "core/kinematics.h"
#include "core/npz.h"

namespace cloneface {
namespace {

using RowMatrix3f = Eigen::Matrix<float, 3, 3, Eigen::RowMajor>;

// ยุบมิติหลังแรกเข้าด้วยกัน เช่น (253, 17821, 3) เป็น 253 x 53463
template <typename Matrix>
Matrix load(const NpzFile& file, const std::string& name) {
  const NdArray<float> array = file.floats(name);
  const auto rows = static_cast<Eigen::Index>(array.shape.at(0));
  const auto cols = static_cast<Eigen::Index>(array.data.size()) / rows;
  if constexpr (Matrix::ColsAtCompileTime != Eigen::Dynamic) {
    if (cols != Matrix::ColsAtCompileTime) throw std::runtime_error("ขนาดของ " + name + " ไม่ถูกต้อง");
  }
  return Eigen::Map<const Matrix>(array.data.data(), rows, cols);
}

// บวกผลรวมถ่วงน้ำหนักของ basis เข้ากับจุด ข้ามช่องที่เป็นศูนย์เพราะตอน live ใช้ทีละไม่กี่ช่อง
template <typename Weights, typename Basis>
void add_basis(const Weights& weights, const Basis& basis, Points& points) {
  Eigen::Map<Eigen::RowVectorXf> flat(points.data(), points.size());
  for (Eigen::Index i = 0; i < weights.size(); ++i) {
    if (weights[i] != 0.0f) flat += weights[i] * basis.row(i);
  }
}

}  // namespace

GnmModel::GnmModel(const std::string& npz_path) {
  const NpzFile file(npz_path);
  template_vertices_ = load<Points>(file, "template_vertex_positions");
  template_joints_ = load<Points>(file, "template_joint_positions");
  vertex_identity_basis_ = load<RowMatrix>(file, "vertex_identity_basis");
  joint_identity_basis_ = load<RowMatrix>(file, "joint_identity_basis");
  expression_basis_ = load<RowMatrix>(file, "expression_basis");
  skinning_weights_ = load<RowMatrix>(file, "skinning_weights");
  joint_parents_ = file.ints("joint_parent_indices").data;
  triangles_ = file.ints("triangles").data;
  const NdArray<float> uvs = file.floats("triangle_uvs");
  for (std::size_t i = 0; i + 1 < uvs.data.size(); i += 2) corner_uvs_.emplace_back(uvs.data[i], uvs.data[i + 1]);
  mirror_vertices_ = file.ints("mirror_indices").data;
  identity_names_ = file.strings("identity_names");
  expression_names_ = file.strings("expression_names");
  joint_names_ = file.strings("joint_names");
  group_names_ = file.strings("vertex_group_names");
  groups_ = load<RowMatrix>(file, "vertex_groups");

  const Eigen::Index joints = template_joints_.rows();
  const Eigen::Index coordinates = template_vertices_.size();
  if (static_cast<Eigen::Index>(joint_parents_.size()) != joints ||
      vertex_identity_basis_.cols() != coordinates || expression_basis_.cols() != coordinates ||
      joint_identity_basis_.rows() != vertex_identity_basis_.rows() ||
      joint_identity_basis_.cols() != joints * 3 || skinning_weights_.rows() != joints ||
      skinning_weights_.cols() != template_vertices_.rows() ||
      corner_uvs_.size() != triangles_.size() ||
      static_cast<Eigen::Index>(mirror_vertices_.size()) != template_vertices_.rows() ||
      static_cast<Eigen::Index>(identity_names_.size()) != vertex_identity_basis_.rows() ||
      static_cast<Eigen::Index>(expression_names_.size()) != expression_basis_.rows() ||
      static_cast<Eigen::Index>(joint_names_.size()) != joints ||
      static_cast<Eigen::Index>(group_names_.size()) != groups_.rows() ||
      groups_.cols() != template_vertices_.rows()) {
    throw std::runtime_error("ขนาดข้อมูลในโมเดลไม่สอดคล้องกัน: " + npz_path);
  }
  // GNM v4 มีช่องนี้แต่เป็นศูนย์ทั้งหมด จึงไม่คำนวณ และไม่ยอมให้โมเดลที่มีค่าจริงผ่านไปแบบผลผิด
  if (!load<RowMatrix>(file, "pose_correctives_regressor").isZero(0)) {
    throw std::runtime_error("ยังไม่รองรับโมเดลที่มี pose correctives: " + npz_path);
  }
  for (std::size_t i = 1; i < joint_parents_.size(); ++i) {
    if (joint_parents_[i] < 0 || joint_parents_[i] >= static_cast<std::int32_t>(i)) {
      throw std::runtime_error("ลำดับข้อต่อในโมเดลไม่ถูกต้อง: " + npz_path);
    }
  }
}

GnmParameters GnmModel::neutral() const {
  GnmParameters result;
  result.identity = Eigen::VectorXf::Zero(vertex_identity_basis_.rows());
  result.expression = Eigen::VectorXf::Zero(expression_basis_.rows());
  result.rotations = Points::Zero(template_joints_.rows(), 3);
  return result;
}

void GnmModel::check(const GnmParameters& parameters) const {
  if (parameters.identity.size() != vertex_identity_basis_.rows() ||
      parameters.expression.size() != expression_basis_.rows() ||
      parameters.rotations.rows() != template_joints_.rows()) {
    throw std::invalid_argument("ขนาดของค่าที่ส่งเข้าไม่ตรงกับโมเดล");
  }
}

Points GnmModel::vertices(const GnmParameters& parameters) const {
  check(parameters);
  const Eigen::Index joint_count = template_joints_.rows();

  // หัวก่อนหมุนข้อต่อ
  Points bind = template_vertices_;
  add_basis(parameters.identity, vertex_identity_basis_, bind);
  add_basis(parameters.expression, expression_basis_, bind);

  const std::vector<JointTransform<float>> world =
      joint_transforms<float>(joints(parameters.identity).transpose(), parameters.rotations.transpose(), joint_parents_);
  Eigen::Matrix<float, Eigen::Dynamic, 12, Eigen::RowMajor> transforms(joint_count, 12);
  for (Eigen::Index j = 0; j < joint_count; ++j) {
    const JointTransform<float>& transform = world[static_cast<std::size_t>(j)];
    Eigen::Map<RowMatrix3f>(transforms.row(j).data()) = transform.leftCols<3>();
    transforms.row(j).tail<3>() = transform.col(3).transpose() + parameters.translation;
  }

  // linear blend skinning: เฉลี่ยการแปลงของข้อต่อตามน้ำหนักของแต่ละจุด
  Points result(bind.rows(), 3);
  for (Eigen::Index v = 0; v < bind.rows(); ++v) {
    const Eigen::Matrix<float, 1, 12> blended = skinning_weights_.col(v).transpose() * transforms;
    const Eigen::Map<const RowMatrix3f> rotation(blended.data());
    result.row(v) = (rotation * bind.row(v).transpose()).transpose() + blended.tail<3>();
  }
  return result;
}

Points GnmModel::joints(const Eigen::VectorXf& identity) const {
  Points result = template_joints_;
  add_basis(identity, joint_identity_basis_, result);
  return result;
}

Points GnmModel::expression_offsets(Eigen::Index channel) const {
  return Eigen::Map<const Points>(expression_basis_.row(channel).data(), template_vertices_.rows(), 3);
}

std::vector<int> GnmModel::group(const std::string& name) const {
  const auto found = std::find(group_names_.begin(), group_names_.end(), name);
  if (found == group_names_.end()) throw std::invalid_argument("ไม่มีกลุ่มจุดชื่อ " + name);
  const Eigen::Index row = found - group_names_.begin();
  std::vector<int> result;
  for (Eigen::Index v = 0; v < groups_.cols(); ++v) {
    if (groups_(row, v) > 0.5f) result.push_back(static_cast<int>(v));
  }
  return result;
}

HeadRig GnmModel::rig(const std::vector<int>& vertices) const {
  const auto count = static_cast<Eigen::Index>(vertices.size());
  HeadRig result;
  result.points.resize(3, count);
  result.identity_basis.resize(3 * count, vertex_identity_basis_.rows());
  result.expression_basis.resize(3 * count, expression_basis_.rows());
  result.skinning_weights.resize(skinning_weights_.rows(), count);
  for (Eigen::Index i = 0; i < count; ++i) {
    const int v = vertices[static_cast<std::size_t>(i)];
    if (v < 0 || v >= template_vertices_.rows()) throw std::invalid_argument("เลขจุดเกินขนาดโมเดล");
    result.points.col(i) = template_vertices_.row(v).transpose().cast<double>();
    result.identity_basis.middleRows<3>(3 * i) =
        vertex_identity_basis_.middleCols<3>(3 * v).transpose().cast<double>();
    result.expression_basis.middleRows<3>(3 * i) =
        expression_basis_.middleCols<3>(3 * v).transpose().cast<double>();
    result.skinning_weights.col(i) = skinning_weights_.col(v).cast<double>();
  }
  result.joints = template_joints_.transpose().cast<double>();
  result.joint_identity_basis = joint_identity_basis_.transpose().cast<double>();
  result.joint_parents = joint_parents_;
  return result;
}

}  // namespace cloneface
