#include "live_face/face_geometry.h"

#include <Eigen/LU>
#include <Eigen/SVD>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numbers>
#include <stdexcept>

namespace cloneface {
namespace {

constexpr int kVertexFloats = 5;  // x, y, z, u, v
// กล้องสมมติของ MediaPipe: มุมรับภาพแนวตั้ง 63 องศา ระนาบใกล้ 1 ซม.
constexpr float kVerticalFov = 63.0f * std::numbers::pi_v<float> / 180;

// ตัวอ่าน protobuf เท่าที่ไฟล์นี้ใช้: varint, 32 bit และข้อความย่อย
class ProtoReader {
 public:
  ProtoReader(const char* data, std::size_t size) : at_(data), end_(data + size) {}

  bool next() {
    if (at_ == end_) return false;
    const std::uint64_t key = varint();
    field_ = static_cast<int>(key >> 3);
    type_ = static_cast<int>(key & 7);
    return true;
  }
  int field() const { return field_; }

  float number() {
    if (type_ != 5) throw std::runtime_error("ข้อมูลหน้ามาตรฐานของ MediaPipe เสีย");
    float value;
    std::memcpy(&value, take(4), 4);
    return value;
  }
  std::uint64_t integer() {
    if (type_ != 0) throw std::runtime_error("ข้อมูลหน้ามาตรฐานของ MediaPipe เสีย");
    return varint();
  }
  ProtoReader message() {
    if (type_ != 2) throw std::runtime_error("ข้อมูลหน้ามาตรฐานของ MediaPipe เสีย");
    const auto size = static_cast<std::size_t>(varint());
    return {take(size), size};
  }
  void skip() {
    if (type_ == 0) varint();
    else if (type_ == 2) message();
    else number();
  }

 private:
  std::uint64_t varint() {
    std::uint64_t value = 0;
    for (int shift = 0; shift < 64; shift += 7) {
      const auto byte = static_cast<unsigned char>(*take(1));
      value |= static_cast<std::uint64_t>(byte & 0x7f) << shift;
      if (!(byte & 0x80)) return value;
    }
    throw std::runtime_error("ข้อมูลหน้ามาตรฐานของ MediaPipe เสีย");
  }
  const char* take(std::size_t size) {
    if (static_cast<std::size_t>(end_ - at_) < size) throw std::runtime_error("ข้อมูลหน้ามาตรฐานของ MediaPipe ไม่ครบ");
    const char* result = at_;
    at_ += size;
    return result;
  }

  const char* at_;
  const char* end_;
  int field_ = 0;
  int type_ = 0;
};

}  // namespace

FaceGeometry::FaceGeometry(const std::vector<char>& metadata) {
  std::vector<float> vertices;
  std::vector<std::pair<std::size_t, float>> basis;
  ProtoReader file(metadata.data(), metadata.size());
  while (file.next()) {
    if (file.field() == 1) {  // canonical_mesh
      ProtoReader mesh = file.message();
      while (mesh.next()) {
        if (mesh.field() == 3) vertices.push_back(mesh.number());
        else mesh.skip();
      }
    } else if (file.field() == 2) {  // procrustes_landmark_basis
      ProtoReader landmark = file.message();
      std::pair<std::size_t, float> entry{0, 0.0f};
      while (landmark.next()) {
        if (landmark.field() == 1) entry.first = static_cast<std::size_t>(landmark.integer());
        else if (landmark.field() == 2) entry.second = landmark.number();
        else landmark.skip();
      }
      basis.push_back(entry);
    } else {
      file.skip();
    }
  }
  const std::size_t count = vertices.size() / kVertexFloats;
  if (count == 0 || basis.empty()) throw std::runtime_error("ไฟล์โมเดล MediaPipe ไม่มีหน้ามาตรฐาน");
  canonical_ = Eigen::Map<const Eigen::Matrix<float, kVertexFloats, Eigen::Dynamic>>(
                   vertices.data(), kVertexFloats, static_cast<Eigen::Index>(count))
                   .topRows<3>();
  weights_ = Eigen::VectorXf::Zero(static_cast<Eigen::Index>(count));
  for (const auto& [index, weight] : basis) {
    if (index >= count) throw std::runtime_error("ไฟล์โมเดล MediaPipe มีเลขจุดเกิน");
    weights_[static_cast<Eigen::Index>(index)] = weight;
  }
}

// ย่อขยาย + หมุน + เลื่อน ที่ทำให้หน้ามาตรฐานใกล้ targets ที่สุด (weighted Procrustes)
Eigen::Matrix4f FaceGeometry::align(const Eigen::Matrix3Xf& targets) const {
  const float total = weights_.sum();
  const Eigen::Vector3f source_center = canonical_ * weights_ / total;
  const Eigen::Vector3f target_center = targets * weights_ / total;
  const Eigen::Matrix3Xf source = canonical_.colwise() - source_center;
  const Eigen::Matrix3Xf target = targets.colwise() - target_center;
  const Eigen::Matrix3f covariance = target * weights_.asDiagonal() * source.transpose();
  const Eigen::JacobiSVD<Eigen::Matrix3f> svd(covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3f left = svd.matrixU();
  if ((left * svd.matrixV().transpose()).determinant() < 0) left.col(2) *= -1;  // ห้ามกลับด้าน
  const Eigen::Matrix3f rotation = left * svd.matrixV().transpose();
  const float scale = (rotation.transpose() * covariance).trace() /
                      (source.colwise().squaredNorm() * weights_).value();
  Eigen::Matrix4f result = Eigen::Matrix4f::Identity();
  result.topLeftCorner<3, 3>() = scale * rotation;
  result.topRightCorner<3, 1>() = target_center - scale * rotation * source_center;
  return result;
}

Eigen::Matrix4f FaceGeometry::pose(const std::vector<cv::Point3f>& points, cv::Size image) const {
  const Eigen::Index count = canonical_.cols();
  if (static_cast<Eigen::Index>(points.size()) < count) throw std::invalid_argument("จุดบนหน้าไม่ครบ");
  // พิกเซล -> ระนาบใกล้ของกล้อง (ระยะ 1 ซม.)
  const float unit = 2 * std::tan(kVerticalFov / 2) / static_cast<float>(image.height);
  Eigen::Matrix3Xf screen(3, count);
  for (Eigen::Index i = 0; i < count; ++i) {
    const cv::Point3f& p = points[static_cast<std::size_t>(i)];
    screen.col(i) = unit * Eigen::Vector3f(p.x - static_cast<float>(image.width) / 2,
                                           static_cast<float>(image.height) / 2 - p.y, p.z);
  }
  const float depth = screen.row(2).mean();
  const auto unproject = [&](float scale) {
    Eigen::Matrix3Xf metric = screen;
    metric.row(2) = (screen.row(2).array() - depth + 1) / scale;
    metric.row(0) = metric.row(0).cwiseProduct(metric.row(2));
    metric.row(1) = metric.row(1).cwiseProduct(metric.row(2));
    metric.row(2) *= -1;  // จาก z ไปข้างหน้ากล้อง เป็น z เข้าหากล้อง
    return metric;
  };
  const auto scale_of = [&](const Eigen::Matrix3Xf& metric) { return align(metric).col(0).norm(); };
  Eigen::Matrix3Xf flat = screen;
  flat.row(2) *= -1;
  const float first = scale_of(flat);
  const float second = scale_of(unproject(first));
  return align(unproject(first * second));
}

}  // namespace cloneface
