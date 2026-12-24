#include "live_face/sdf.h"

#include <array>
#include <opencv2/core.hpp>

#include "live_face/noise.h"

namespace cloneface {
namespace {

Eigen::Vector3f gradient(const Sdf& surface, const Eigen::Vector3f& p, float step) {
  Eigen::Vector3f result;
  for (int axis = 0; axis < 3; ++axis) {
    const Eigen::Vector3f offset = step * Eigen::Vector3f::Unit(axis);
    result[axis] = surface(p + offset) - surface(p - offset);
  }
  const float length = result.norm();
  return length > 1e-9f ? Eigen::Vector3f(result / length) : Eigen::Vector3f::UnitY();
}

}  // namespace

ModelPart mesh_sdf(const Sdf& surface, const Sdf& occluder, const Eigen::Vector3f& low, const Eigen::Vector3f& high,
                   float cell) {
  constexpr int kBlock = 8;
  const Eigen::Vector3i blocks = ((high - low) / (cell * kBlock)).array().ceil().cast<int>();
  const Eigen::Vector3i size = blocks * kBlock + Eigen::Vector3i::Ones();
  const auto index = [&](int x, int y, int z) {
    return static_cast<std::size_t>(x) + static_cast<std::size_t>(size.x()) *
           (static_cast<std::size_t>(y) + static_cast<std::size_t>(size.y()) * static_cast<std::size_t>(z));
  };
  const auto place = [&](float x, float y, float z) { return Eigen::Vector3f(low + cell * Eigen::Vector3f(x, y, z)); };

  // บล็อกที่อยู่ไกลผิวไม่ต้องคำนวณทีละจุด
  std::vector<float> values(index(0, 0, size.z()), 1.0f);
  const float reach = 1.35f * cell * kBlock * 0.5f * std::sqrt(3.0f);
  cv::parallel_for_({0, blocks.z()}, [&](const cv::Range& range) {
    for (int bz = range.start; bz < range.end; ++bz) {
      for (int by = 0; by < blocks.y(); ++by) {
        for (int bx = 0; bx < blocks.x(); ++bx) {
          const auto center = [](int b) { return (static_cast<float>(b) + 0.5f) * kBlock; };
          const float middle = surface(place(center(bx), center(by), center(bz)));
          const bool far_away = std::abs(middle) > reach;
          for (int z = bz * kBlock; z < (bz + 1) * kBlock + (bz + 1 == blocks.z()); ++z) {
            for (int y = by * kBlock; y < (by + 1) * kBlock + (by + 1 == blocks.y()); ++y) {
              for (int x = bx * kBlock; x < (bx + 1) * kBlock + (bx + 1 == blocks.x()); ++x) {
                values[index(x, y, z)] = far_away ? middle : surface(place(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)));
              }
            }
          }
        }
      }
    }
  });

  // หนึ่งจุดต่อหนึ่งช่องที่ผิวตัดผ่าน (surface nets)
  std::vector<std::int32_t> vertex(values.size(), -1);
  std::vector<Eigen::Vector3f> positions;
  for (int z = 0; z + 1 < size.z(); ++z) {
    for (int y = 0; y + 1 < size.y(); ++y) {
      for (int x = 0; x + 1 < size.x(); ++x) {
        std::array<float, 8> corner;
        int inside = 0;
        for (int i = 0; i < 8; ++i) {
          corner[static_cast<std::size_t>(i)] = values[index(x + (i & 1), y + ((i >> 1) & 1), z + (i >> 2))];
          inside += corner[static_cast<std::size_t>(i)] < 0;
        }
        if (inside == 0 || inside == 8) continue;
        Eigen::Vector3f sum = Eigen::Vector3f::Zero();
        int crossings = 0;
        for (int a = 0; a < 8; ++a) {
          for (int axis = 0; axis < 3; ++axis) {
            const int b = a | (1 << axis);
            if (b == a) continue;
            const float va = corner[static_cast<std::size_t>(a)], vb = corner[static_cast<std::size_t>(b)];
            if ((va < 0) == (vb < 0)) continue;
            Eigen::Vector3f at(static_cast<float>(a & 1), static_cast<float>((a >> 1) & 1), static_cast<float>(a >> 2));
            at[axis] += va / (va - vb);
            sum += at;
            ++crossings;
          }
        }
        vertex[index(x, y, z)] = static_cast<std::int32_t>(positions.size());
        const Eigen::Vector3f local = sum / static_cast<float>(crossings);
        positions.push_back(place(static_cast<float>(x) + local.x(), static_cast<float>(y) + local.y(), static_cast<float>(z) + local.z()));
      }
    }
  }

  ModelPart part;
  for (int z = 1; z + 1 < size.z(); ++z) {
    for (int y = 1; y + 1 < size.y(); ++y) {
      for (int x = 1; x + 1 < size.x(); ++x) {
        const bool here = values[index(x, y, z)] < 0;
        const std::array<std::array<std::size_t, 5>, 3> around = {{
            {index(x + 1, y, z), index(x, y - 1, z - 1), index(x, y, z - 1), index(x, y, z), index(x, y - 1, z)},
            {index(x, y + 1, z), index(x - 1, y, z - 1), index(x - 1, y, z), index(x, y, z), index(x, y, z - 1)},
            {index(x, y, z + 1), index(x - 1, y - 1, z), index(x, y - 1, z), index(x, y, z), index(x - 1, y, z)},
        }};
        for (const auto& edge : around) {
          if (here == (values[edge[0]] < 0)) continue;
          std::array<std::uint32_t, 4> q;
          bool complete = true;
          for (std::size_t i = 0; i < 4; ++i) {
            complete &= vertex[edge[i + 1]] >= 0;
            q[i] = static_cast<std::uint32_t>(vertex[edge[i + 1]]);
          }
          if (!complete) continue;
          if (!here) std::swap(q[1], q[3]);
          part.triangles.insert(part.triangles.end(), {q[0], q[1], q[2], q[0], q[2], q[3]});
        }
      }
    }
  }

  const auto count = static_cast<Eigen::Index>(positions.size());
  part.positions.resize(count, 3);
  part.normals.resize(count, 3);
  part.tints.resize(count, 3);
  part.weights = JointWeights::Zero(count, kJointCount);
  part.uvs.assign(positions.size(), Eigen::Vector2f(0.5f, 0.5f));
  cv::parallel_for_({0, static_cast<int>(count)}, [&](const cv::Range& range) {
    for (int i = range.start; i < range.end; ++i) {
      Eigen::Vector3f p = positions[static_cast<std::size_t>(i)];
      const Eigen::Vector3f normal = gradient(surface, p, 0.6f * cell);
      p -= std::clamp(surface(p), -0.5f * cell, 0.5f * cell) * normal;
      float open = 1;
      for (const float distance : {0.012f, 0.03f, 0.07f}) {
        open -= 0.36f * std::clamp(1 - occluder(p + distance * normal) / distance, 0.0f, 1.0f);
      }
      part.positions.row(i) = p.transpose();
      part.normals.row(i) = normal.transpose();
      part.tints.row(i).setConstant(std::max(0.12f, open));
    }
  });
  return part;
}

}  // namespace cloneface
