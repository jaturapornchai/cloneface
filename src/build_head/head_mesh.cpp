#include "build_head/head_mesh.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <tuple>

namespace cloneface {
namespace {

// ลูกตาวาดจากรัศมีบนผัง uv ของผิวนอก ซึ่งมีรูม่านตาอยู่กลางภาพพอดี
cv::Mat eye_texture() {
  constexpr int kSize = 1024;
  constexpr float kIrisRadius = 0.13f;
  constexpr float kPupilRadius = 0.05f;
  const cv::Vec3f sclera(168, 172, 182), iris(22, 33, 52), rim(14, 18, 26), pupil(8, 8, 8);
  const auto step = [](float edge, float value) {
    const float t = std::clamp((value - edge) / 0.008f + 0.5f, 0.0f, 1.0f);
    return t * t * (3 - 2 * t);
  };
  cv::Mat3b image(kSize, kSize);
  image.forEach([&](cv::Vec3b& pixel, const int* at) {
    const float radius = std::hypot((at[1] + 0.5f) / kSize - 0.5f, (at[0] + 0.5f) / kSize - 0.5f);
    cv::Vec3f color = pupil + (iris - pupil) * step(kPupilRadius, radius);
    color += (rim - color) * (0.7f * step(kIrisRadius * 0.88f, radius));
    pixel = color + (sclera - color) * step(kIrisRadius, radius);
  });
  return image;
}

}  // namespace

MeshPart select_part(const GnmModel& model, const std::string& group) {
  std::vector<bool> inside(static_cast<std::size_t>(model.vertex_count()), false);
  for (const int v : model.group(group)) inside[static_cast<std::size_t>(v)] = true;

  MeshPart part;
  std::map<std::tuple<int, float, float>, std::uint32_t> known;
  const std::vector<std::int32_t>& triangles = model.triangles();
  for (std::size_t t = 0; t < triangles.size(); t += 3) {
    if (!inside[triangles[t]] || !inside[triangles[t + 1]] || !inside[triangles[t + 2]]) continue;
    for (std::size_t corner = t; corner < t + 3; ++corner) {
      const Eigen::Vector2f uv = model.corner_uvs()[corner];
      const auto [found, added] = known.try_emplace({triangles[corner], uv.x(), uv.y()},
                                                    static_cast<std::uint32_t>(part.vertices.size()));
      if (added) {
        part.vertices.push_back(triangles[corner]);
        part.uvs.emplace_back(uv.x(), 1.0f - uv.y());
      }
      part.triangles.push_back(found->second);
    }
  }
  return part;
}

std::vector<HeadPart> head_parts(const GnmModel& model, const cv::Mat& skin_texture) {
  // ไม่ส่งออก eye_interiors เพราะม่านตาวาดไว้บนผิวนอกของลูกตาแล้ว
  return {
      {"skin", select_part(model, "skin"), skin_texture, {}, 0.6f},
      {"eyes", select_part(model, "eye_exteriors"), eye_texture(), {}, 0.1f},
      {"teeth", select_part(model, "teeth"), {}, {190, 215, 225}, 0.3f},
      {"gums", select_part(model, "gums"), {}, {105, 100, 175}, 0.4f},
      {"tongue", select_part(model, "tongue"), {}, {110, 105, 185}, 0.5f},
  };
}

}  // namespace cloneface
