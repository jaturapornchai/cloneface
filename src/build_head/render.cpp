#include "build_head/render.h"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cloneface {
namespace {

const cv::Vec3f kSkin(190, 205, 225);  // BGR

double edge(const cv::Point2d& a, const cv::Point2d& b, const cv::Point2d& p) {
  return (b - a).cross(p - a);
}

// เรียก paint(พิกเซล, เลขจุดทั้งสาม, น้ำหนักของแต่ละจุด) ที่ผิวใกล้กล้องที่สุดเท่าที่พบจนถึงตอนนั้น
template <typename Paint>
void rasterize(const Points& vertices, const std::vector<std::int32_t>& triangles, const Camera& camera,
               const cv::Size& size, const Paint& paint) {
  std::vector<cv::Point2d> projected;
  for (Eigen::Index v = 0; v < vertices.rows(); ++v) {
    projected.push_back(camera.project(vertices.row(v).transpose().cast<double>()));
  }
  // เก็บ 1/ระยะ ซึ่งเปลี่ยนเป็นเส้นตรงบนรูป ค่ามากกว่า = ใกล้กว่า
  cv::Mat1d nearest(size, 0.0);
  for (std::size_t t = 0; t < triangles.size(); t += 3) {
    const std::int32_t* v = &triangles[t];
    if (std::max({vertices(v[0], 2), vertices(v[1], 2), vertices(v[2], 2)}) > -0.01f) continue;
    const cv::Point2d p[3] = {projected[v[0]], projected[v[1]], projected[v[2]]};
    const double area = edge(p[0], p[1], p[2]);
    if (area >= 0) continue;  // หันหลังให้กล้อง (แกน y ของรูปชี้ลง)
    const int left = std::max(0, cvCeil(std::min({p[0].x, p[1].x, p[2].x}) - 0.5));
    const int right = std::min(size.width - 1, cvFloor(std::max({p[0].x, p[1].x, p[2].x}) - 0.5));
    const int top = std::max(0, cvCeil(std::min({p[0].y, p[1].y, p[2].y}) - 0.5));
    const int bottom = std::min(size.height - 1, cvFloor(std::max({p[0].y, p[1].y, p[2].y}) - 0.5));
    for (int y = top; y <= bottom; ++y) {
      for (int x = left; x <= right; ++x) {
        const cv::Point2d pixel(x + 0.5, y + 0.5);
        const cv::Vec3d w(edge(p[1], p[2], pixel) / area, edge(p[2], p[0], pixel) / area,
                          edge(p[0], p[1], pixel) / area);
        if (w[0] < 0 || w[1] < 0 || w[2] < 0) continue;
        double inverse_depth = 0;
        for (int k = 0; k < 3; ++k) inverse_depth -= w[k] / vertices(v[k], 2);
        if (inverse_depth <= nearest(y, x)) continue;
        nearest(y, x) = inverse_depth;
        paint(cv::Point(x, y), v, w);
      }
    }
  }
}

void check(const cv::Mat& canvas) {
  if (canvas.type() != CV_8UC3) throw std::invalid_argument("canvas ต้องเป็นรูปสี 8 bit");
}

}  // namespace

Points vertex_normals(const Points& vertices, const std::vector<std::int32_t>& triangles) {
  Points normals = Points::Zero(vertices.rows(), 3);
  for (std::size_t t = 0; t < triangles.size(); t += 3) {
    const Eigen::RowVector3f a = vertices.row(triangles[t]);
    const Eigen::RowVector3f normal = (vertices.row(triangles[t + 1]) - a).cross(vertices.row(triangles[t + 2]) - a);
    for (std::size_t k = 0; k < 3; ++k) normals.row(triangles[t + k]) += normal;
  }
  normals.rowwise().normalize();
  return normals;
}

void draw_head(const Points& vertices, const std::vector<std::int32_t>& triangles, const Camera& camera,
               double opacity, cv::Mat& canvas) {
  check(canvas);
  const Points normals = vertex_normals(vertices, triangles);
  const Eigen::RowVector3f light = Eigen::RowVector3f(-0.4f, 0.5f, 1.0f).normalized();
  cv::Mat1f shade(canvas.size(), 0.0f);  // 0 = ไม่มีหัวตรงนี้
  rasterize(vertices, triangles, camera, canvas.size(),
            [&](const cv::Point& pixel, const std::int32_t* v, const cv::Vec3d& w) {
              Eigen::RowVector3f normal = Eigen::RowVector3f::Zero();
              for (int k = 0; k < 3; ++k) normal += static_cast<float>(w[k]) * normals.row(v[k]);
              shade(pixel) = 0.25f + 0.75f * std::max(0.0f, normal.normalized().dot(light));
            });
  for (int y = 0; y < canvas.rows; ++y) {
    for (int x = 0; x < canvas.cols; ++x) {
      if (shade(y, x) == 0.0f) continue;
      auto& pixel = canvas.at<cv::Vec3b>(y, x);
      pixel = cv::Vec3f(pixel) * (1.0 - opacity) + kSkin * (shade(y, x) * opacity);
    }
  }
}

void draw_colors(const Points& vertices, const std::vector<std::int32_t>& triangles,
                 const std::vector<cv::Vec3f>& colors, const Camera& camera, cv::Mat& canvas) {
  check(canvas);
  rasterize(vertices, triangles, camera, canvas.size(),
            [&](const cv::Point& pixel, const std::int32_t* v, const cv::Vec3d& w) {
              const cv::Vec3f color = colors[v[0]] * w[0] + colors[v[1]] * w[1] + colors[v[2]] * w[2];
              canvas.at<cv::Vec3b>(pixel) = color;
            });
}

}  // namespace cloneface
