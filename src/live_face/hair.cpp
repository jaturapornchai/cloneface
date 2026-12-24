#include "live_face/hair.h"

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "build_head/render.h"
#include "live_face/noise.h"
#include "live_face/outfit.h"

namespace cloneface {
namespace {

using Eigen::Vector3f;

enum class Cut { kSpiky, kBob, kLong, kPonytail, kMohawk, kBuzz, kMessy, kNone };

struct HairStyle {
  const wchar_t* name;
  Cut cut;
  float spacing;  // ระยะห่างระหว่างช่อผม
  float width;    // ครึ่งความกว้างของช่อ
  int strands;    // เส้นต่อช่อ
  int rows;       // ช่วงต่อเส้น
  float thickness = 0.00024f;  // ครึ่งความกว้างของเส้น
};

constexpr std::array<HairStyle, 8> kStyles = {{
    {L"สั้นตั้ง", Cut::kSpiky, 0.0062f, 0.0052f, 34, 7},
    {L"บ๊อบ", Cut::kBob, 0.0064f, 0.0066f, 30, 13},
    {L"ยาวลอน", Cut::kLong, 0.0064f, 0.0066f, 30, 16},
    {L"หางม้า", Cut::kPonytail, 0.0070f, 0.0070f, 34, 13},
    {L"โมฮอว์ก", Cut::kMohawk, 0.0052f, 0.0070f, 60, 8},
    {L"เกรียนเถิก", Cut::kBuzz, 0, 0, 0, 3, 0.00013f},
    {L"หน้าม้าฟู", Cut::kMessy, 0.0066f, 0.0060f, 36, 10},
    {L"ไม่มีผม", Cut::kNone, 0, 0, 0, 0},
}};

const Vector3f kEyesInModel(0, 0.3031f, 0.0989f);  // กึ่งกลางระหว่างตาของโมเดลกลาง
const Vector3f kTie(0, 0.352f, -0.082f);           // จุดรัดหางม้า

// สูงกว่าแนวไรผมเท่าไร ติดลบคือผิวที่ไม่มีผม
float above_hairline(const Vector3f& p, Cut cut) {
  constexpr std::array<std::array<float, 2>, 8> kLine = {{{-0.10f, 0.222f}, {-0.05f, 0.232f}, {-0.015f, 0.262f}, {0.0f, 0.312f},
                                                           {0.040f, 0.312f}, {0.062f, 0.327f}, {0.090f, 0.353f}, {0.125f, 0.366f}}};
  constexpr std::array<std::array<float, 2>, 8> kReceded = {{{-0.10f, 0.222f}, {-0.05f, 0.232f}, {-0.015f, 0.262f}, {0.0f, 0.312f},
                                                              {0.040f, 0.312f}, {0.060f, 0.338f}, {0.078f, 0.374f}, {0.110f, 0.392f}}};
  const auto& line = cut == Cut::kBuzz ? kReceded : kLine;
  if (p.z() <= line.front()[0]) return p.y() - line.front()[1];
  for (std::size_t i = 1; i < line.size(); ++i) {
    if (p.z() > line[i][0]) continue;
    const float t = (p.z() - line[i - 1][0]) / (line[i][0] - line[i - 1][0]);
    return p.y() - (line[i - 1][1] + t * (line[i][1] - line[i - 1][1]));
  }
  return p.y() - line.back()[1];
}

bool on_ear_tip(const Vector3f& p) { return std::abs(p.x()) > 0.084f && p.y() > 0.29f; }

class Barber {
 public:
  Barber(const HairStyle& style, const Face& face)
      : style_(style),
        skin_(face.parts.at(0)),
        shift_(kEyesInModel - 0.5f * (face.joints.col(kLeftEye) + face.joints.col(kRightEye))) {
    for (Eigen::Index v = 0; v < skin_.positions.rows(); ++v) {
      const Eigen::Vector2f& uv = skin_.uvs[static_cast<std::size_t>(v)];
      if (uv.x() > 0.86f && uv.y() < 0.10f) continue;  // ในปาก
      // ปลายหูแหลมโผล่พ้นผม ผมไม่ต้องพาดอ้อม
      if (skin_.positions(v, 1) > 0.10f && std::abs(skin_.positions(v, 0)) < 0.090f) outside_.push_back(static_cast<int>(v));
    }
  }

  std::vector<ModelPart> work() {
    std::vector<ModelPart> parts;
    parts.push_back(cap());
    if (style_.cut == Cut::kBuzz) {
      add_buzz();
      parts.push_back(finish());
      return parts;
    }
    const std::vector<Vector3f> roots = choose_roots();
    std::vector<std::vector<Vector3f>> spines(roots.size());
    std::vector<float> widths(roots.size());
    cv::parallel_for_({0, static_cast<int>(roots.size())}, [&](const cv::Range& range) {
      for (int i = range.start; i < range.end; ++i) {
        const auto index = static_cast<std::size_t>(i);
        spines[index] = grow(roots[index], static_cast<std::uint32_t>(i));
        widths[index] = style_.width * (0.8f + 0.5f * random_at(static_cast<std::uint32_t>(i) + 5000));
      }
    });
    for (std::size_t i = 0; i < spines.size(); ++i) add_lock(spines[i], widths[i], static_cast<std::uint32_t>(i));
    if (style_.cut == Cut::kPonytail) add_tail();
    parts.push_back(finish());
    if (style_.cut == Cut::kPonytail) parts.push_back(band());
    return parts;
  }

 private:
  Vector3f row(const Points& points, int v) const { return points.row(v).transpose(); }

  float part_line() const { return style_.cut == Cut::kBob ? 0.020f : 0.0f; }

  int nearest(const Vector3f& p) const {
    int best = outside_.front();
    float distance = 1e9f;
    for (const int v : outside_) {
      const float d = (skin_.positions.row(v).transpose() - p).squaredNorm();
      if (d < distance) {
        distance = d;
        best = v;
      }
    }
    return best;
  }

  // หนังศีรษะสีผม เก็บความหนาแน่นของตอผมไว้ใน uv.x (2 ขึ้นไป) ให้ตัววาดเจาะเป็นไรผม
  ModelPart cap() const {
    ModelPart part;
    part.positions.resize(skin_.positions.rows(), 3);
    part.normals = skin_.normals;
    part.weights = skin_.weights;
    part.tints = Points::Constant(skin_.positions.rows(), 3, 0.55f);
    std::vector<float> height(skin_.uvs.size());
    for (Eigen::Index v = 0; v < skin_.positions.rows(); ++v) {
      const Vector3f p = skin_.positions.row(v).transpose();
      height[static_cast<std::size_t>(v)] = on_ear_tip(p) ? -1.0f : above_hairline(p + shift_, style_.cut);
      part.positions.row(v) = skin_.positions.row(v) + 0.0009f * skin_.normals.row(v);
      part.uvs.emplace_back(2 + (shaved(p + shift_) ? 0.60f : 0.99f) * (on_ear_tip(p) ? 0.0f : density(p + shift_)), 0.1f);
    }
    for (std::size_t t = 0; t < skin_.triangles.size(); t += 3) {
      const std::uint32_t* v = &skin_.triangles[t];
      if (std::min({height[v[0]], height[v[1]], height[v[2]]}) > -0.012f) part.triangles.insert(part.triangles.end(), v, v + 3);
    }
    dress(part);
    return part;
  }

  std::vector<Vector3f> choose_roots() const {
    // จุดของหัวห่างเกินไป จึงสุ่มเพิ่มบนสามเหลี่ยมด้วย
    std::vector<Vector3f> points;
    std::vector<int> candidates;
    const auto consider = [&](const Vector3f& root) {
      const Vector3f p = root + shift_;
      if (above_hairline(p, style_.cut) < 0.002f || on_ear_tip(p)) return;
      if (style_.cut == Cut::kMohawk && std::abs(p.x()) > 0.013f) return;
      candidates.push_back(static_cast<int>(points.size()));
      points.push_back(root);
    };
    for (std::size_t t = 0; t < skin_.triangles.size(); t += 3) {
      const auto corner = [&](std::size_t k) { return row(skin_.positions, static_cast<int>(skin_.triangles[t + k])); };
      const Vector3f a = corner(0), b = corner(1), c = corner(2);
      const auto seed = static_cast<std::uint32_t>(t);
      for (std::uint32_t k = 0; k < 3; ++k) {
        float u = random_at(seed * 2 + k * 7919 + 11), v = random_at(seed * 2 + k * 7919 + 12);
        if (u + v > 1) u = 1 - u, v = 1 - v;
        consider(a + u * (b - a) + v * (c - a));
      }
    }
    // สลับลำดับแบบคงที่ แล้วเก็บเฉพาะจุดที่ห่างจากจุดก่อนหน้าพอ
    std::sort(candidates.begin(), candidates.end(), [](int a, int b) {
      return std::pair(random_at(static_cast<std::uint32_t>(a)), a) < std::pair(random_at(static_cast<std::uint32_t>(b)), b);
    });
    std::vector<Vector3f> roots;
    for (const int v : candidates) {
      const Vector3f& p = points[static_cast<std::size_t>(v)];
      // รอบแสกผมต้องถี่กว่า ไม่ให้เห็นหนังศีรษะเป็นแถบ
      const bool parted = style_.cut == Cut::kLong || style_.cut == Cut::kBob;
      const float spacing = style_.spacing * (parted && p.y() + shift_.y() > 0.36f && std::abs(p.x() - part_line()) < 0.016f ? 0.55f : 1.0f);
      const bool clear = std::all_of(roots.begin(), roots.end(), [&](const Vector3f& other) { return (other - p).norm() >= spacing; });
      if (clear) roots.push_back(p);
    }
    return roots;
  }

  std::vector<Vector3f> grow(const Vector3f& root, std::uint32_t seed) const {
    constexpr int kSteps = 18;
    const Vector3f q = root + shift_;
    const Vector3f normal = row(skin_.normals, nearest(root));
    const auto chance = [seed](std::uint32_t n) { return random_at(seed * 16 + n + 77); };
    const float side = q.x() - part_line() + 0.006f * (chance(9) - 0.5f) > 0 ? 1.0f : -1.0f;
    const float front = smooth(0.045f, 0.095f, q.z());
    const float top = smooth(0.335f, 0.385f, q.y());

    bool fringe = false;
    float length = 0.05f, lift = 0.2f, gravity = 0.1f, curl = 0;
    Vector3f flow;
    const Vector3f crown(0, 0.40f, -0.015f);
    switch (style_.cut) {
      case Cut::kSpiky:
        // ผมด้านบนปัดไปข้างหน้าเฉียงข้างเดียว ลมหวีเดียวกันทั้งหัว
        flow = (1 - 0.75f * top) * (q - crown).normalized() + top * Vector3f(0.55f, 0.25f, 0.75f) + 0.35f * Vector3f(noise(q * 38), 0, noise(q * 38 + Vector3f(9, 0, 4)));
        length = 0.012f + 0.028f * top + 0.006f * front + 0.008f * chance(1);
        lift = 0.02f + 0.55f * top + 0.35f * front;
        gravity = 12.0f * (1 - top);
        break;
      case Cut::kBob: {
        const Vector3f part(part_line(), 0.40f, std::clamp(q.z(), -0.02f, 0.10f));
        flow = q - part + Vector3f(0.010f * (chance(8) - 0.5f), 0, 0);
        // ผมหน้าปัดข้างเหนือคิ้ว ให้เห็นคิ้วขยับ
        fringe = front > 0.55f && std::abs(q.x()) < 0.052f;
        if (fringe) flow = Vector3f(0.8f * side, -0.55f, 0.15f);
        length = fringe ? 0.054f + 0.016f * chance(1) : (q.y() - 0.190f) * 1.10f + 0.055f * top + 0.012f * chance(1);
        lift = 0.12f;
        gravity = 14.0f;
        curl = fringe ? 0 : -0.35f;  // ปลายงุ้มเข้า
        break;
      }
      case Cut::kLong: {
        const Vector3f part(part_line(), 0.40f, std::clamp(q.z(), -0.02f, 0.11f));
        flow = q - part + Vector3f(0.02f * side, 0, 0);
        length = (q.y() - 0.02f - 0.125f * smooth(0.0f, -0.05f, q.z())) * 1.08f + 0.05f * top + 0.05f * chance(1);
        lift = 0.14f;
        gravity = 14.0f;
        curl = 1;
        break;
      }
      case Cut::kMessy: {
        fringe = q.z() > 0.055f && std::abs(q.x()) < 0.062f;
        // กลางหัวปัดมาข้างหน้า ไม่แตกเป็นกระจุกที่ขวัญ
        flow = Vector3f(q.x() - 0.006f, 0, q.z() + 0.015f).normalized() + top * Vector3f(0.25f, 0, 0.9f) + Vector3f(0, -0.15f, 0) + 0.45f * Vector3f(noise(q * 45), 0, noise(q * 45 + Vector3f(5, 0, 2)));
        if (fringe) flow = Vector3f(5.0f * q.x() + 0.7f * noise(q * 60), -0.35f, 0.9f);
        // ปลายหน้าม้าจบเหนือคิ้ว ด้านข้างจบเหนือหู
        length = (fringe ? 0.021f + 1.0f * (q.y() - 0.350f) : 0.020f + 0.55f * std::max(0.0f, q.y() - 0.30f)) + 0.014f * chance(1);
        lift = 0.14f + 0.22f * top;
        gravity = fringe ? 24.0f : 20.0f;
        break;
      }
      case Cut::kPonytail:
        flow = kTie - q;
        length = (kTie - q).norm() * 1.18f;
        lift = 0.05f;
        gravity = 0;
        break;
      default:
        flow = Vector3f(0.10f * (chance(2) - 0.5f), 0.3f, -0.25f + 0.55f * front);
        length = 0.060f + 0.022f * chance(1);
        lift = 1.5f;
        gravity = 0;
    }
    const bool parted = style_.cut == Cut::kBob || style_.cut == Cut::kLong;
    if (parted) flow.x() = side * std::max(0.010f, std::abs(flow.x()));  // แต่ละช่อลงข้างเดียวตลอด
    flow = (flow - flow.dot(normal) * normal).normalized();
    Vector3f direction = (flow + lift * normal + 0.18f * Vector3f(chance(3) - 0.5f, chance(4) - 0.5f, chance(5) - 0.5f)).normalized();

    const float layer = (0.0035f + 0.0085f * chance(6)) * (style_.cut == Cut::kSpiky || style_.cut == Cut::kMessy ? 0.30f + 0.70f * top : 1.0f);  // ช่อผมซ้อนกันหลายชั้น
    std::vector<Vector3f> spine{root - 0.002f * normal};
    Vector3f p = root;
    const float phase = 6.28f * chance(7);
    for (int s = 1; s <= kSteps; ++s) {
      const float t = static_cast<float>(s) / kSteps;
      // ช่วงโคนสั้นกว่าช่วงปลาย ผมจึงโผล่พ้นหนังศีรษะทันที
      const auto reached = [&](int n) { return length * std::pow(static_cast<float>(n) / kSteps, 1.4f); };
      const float step = reached(s) - reached(s - 1);
      if (style_.cut == Cut::kPonytail) direction = (0.6f * direction + 0.4f * (kTie - shift_ - p).normalized()).normalized();
      direction += gravity * step * Vector3f(0, -1, 0);
      const Vector3f here = p + shift_;
      if (parted && !fringe && here.y() < 0.345f && here.z() > 0.045f) direction += Vector3f(0, 0, -0.42f);  // ไม่บังหน้า
      if (curl < 0 && t > 0.7f) direction += Vector3f(-0.12f * side, 0, -curl * (here.z() < 0 ? 0.3f : -0.1f));
      direction.normalize();
      p += step * direction;
      // เปิดตาไว้เสมอ เพราะสายตาคือส่วนที่บอกอารมณ์มากที่สุด
      const float open = smooth(0.365f, 0.325f, p.y() + shift_.y()) * smooth(0.02f, 0.06f, p.z() + shift_.z());
      if (parted && !fringe) p.x() += side * open * std::max(0.0f, 0.066f - std::abs(p.x()));
      if (curl > 0) {
        const float wave = 0.0042f * smooth(0.25f, 0.6f, t);
        p += wave * Vector3f(std::cos(phase + 15 * t), 0, std::sin(phase + 15 * t));
      }
      for (int again = 0; again < 2; ++again) {
        const int v = nearest(p);
        const Vector3f out = row(skin_.normals, v);
        const Vector3f away = p - row(skin_.positions, v);
        const float depth = layer * std::min(1.0f, reached(s) / 0.010f) - out.dot(away);
        if (away.norm() > 0.05f) continue;
        // ผมยาวแนบหนังศีรษะจนพ้นช่วงกว้างสุดของหัว แล้วค่อยห้อยตรง
        const bool hugging = parted && here.y() > 0.265f;
        if (depth > 0 || hugging) p += (depth > 0 ? 1.0f : 0.6f) * depth * out;
      }
      if (p.y() < 0.17f) {
        const float depth = 0.026f + layer - body_distance(p);
        if (depth > 0) {
          constexpr float kStep = 0.002f;
          Vector3f out;
          for (int axis = 0; axis < 3; ++axis) out[axis] = body_distance(p + kStep * Vector3f::Unit(axis)) - body_distance(p - kStep * Vector3f::Unit(axis));
          p += depth * out.normalized();
          // ผมที่ตกถึงไหล่แยกลงหน้าอกหรือหลัง ไม่กองบนบ่า
          direction += Vector3f(-0.25f * side, -0.20f, here.z() > -0.012f ? 0.55f : -0.55f);
        }
      }
      direction = (0.75f * direction + 0.25f * (p - spine.back()).normalized()).normalized();
      spine.push_back(p);
    }
    return spine;
  }

  // ช่อหนึ่งคือเส้นผมหลายเส้นที่ลู่เข้าหากันไปทางปลาย
  void add_lock(const std::vector<Vector3f>& spine, float width, std::uint32_t seed) {
    const auto count = static_cast<int>(spine.size());
    std::vector<Vector3f> across(spine.size()), up(spine.size());
    std::vector<float> reached(spine.size(), 0.0f);
    for (int s = 0; s < count; ++s) {
      const auto index = static_cast<std::size_t>(s);
      const Vector3f tangent = (spine[std::min(index + 1, spine.size() - 1)] - spine[index == 0 ? 0 : index - 1]).normalized();
      const Vector3f out = spine[index].y() + shift_.y() > 0.24f ? row(skin_.normals, nearest(spine[index]))
                                                                  : Vector3f(spine[index].x(), 0, spine[index].z() + 0.02f).normalized();
      Vector3f next = tangent.cross(out);
      next = next.norm() > 0.05f ? next.normalized() : Vector3f(tangent.cross(Vector3f::UnitZ()).normalized());
      if (s > 0) {
        if (next.dot(across[index - 1]) < 0) next = -next;
        next = (0.6f * across[index - 1] + 0.4f * next).normalized();
        reached[index] = reached[index - 1] + (spine[index] - spine[index - 1]).norm();
      }
      across[index] = next;
      up[index] = next.cross(tangent).normalized();
      if (up[index].dot(out) < 0) up[index] = -up[index];
    }
    const bool falling = style_.cut == Cut::kLong || style_.cut == Cut::kBob || style_.cut == Cut::kPonytail;
    const float lock_shade = 0.80f + 0.34f * random_at(seed + 900);
    for (int k = 0; k < style_.strands; ++k) {
      const std::uint32_t own = seed * 4099 + static_cast<std::uint32_t>(k) * 13 + 7;
      const auto chance = [own](std::uint32_t n) { return random_at(own + n); };
      const float angle = 6.2831853f * chance(0), radius = std::sqrt(chance(1));
      const float end = 0.70f + 0.30f * std::sqrt(chance(2)), stray = chance(3) < 0.07f ? 0.010f : 0.0012f;
      const Vector3f drift = stray * Vector3f(chance(4) - 0.5f, chance(5) - 0.3f, chance(6) - 0.5f);
      const float twist = 1.7f * (chance(7) - 0.5f), shade = lock_shade * (0.74f + 0.52f * chance(8));
      std::vector<StrandPoint> strand;
      for (int s = 0; s <= style_.rows; ++s) {
        const float t = static_cast<float>(s) / static_cast<float>(style_.rows), along = t * end;
        const float at = std::min(along * static_cast<float>(count - 1), static_cast<float>(count) - 1.001f);
        const auto index = static_cast<std::size_t>(at);
        const float f = at - static_cast<float>(index);
        const auto between = [&](const std::vector<Vector3f>& list) { return Vector3f((1 - f) * list[index] + f * list[index + 1]); };
        const Vector3f wide = between(across).normalized(), high = between(up).normalized();
        const float spread = width * (falling ? (0.80f + 0.35f * std::sin(3.0f * along)) * (1 - 0.55f * along * along * along) : 1.15f - 0.95f * std::pow(along, 1.2f));
        const Vector3f offset = radius * (std::cos(angle) * wide + 0.55f * std::sin(angle) * high);
        StrandPoint point;
        point.position = between(spine) + spread * offset + along * along * drift;
        point.normal = (0.8f * high + offset).normalized();
        point.across = (std::cos(twist) * wide + std::sin(twist) * high).normalized();
        point.reached = (1 - f) * reached[index] + f * reached[index + 1];
        // โคนและใต้ช่อได้แสงน้อยกว่า
        point.shade = shade * (0.38f + 0.62f * smooth(0, 0.32f, along)) * (0.72f + 0.28f * radius * std::sin(angle));
        strand.push_back(point);
      }
      add_strand(strand, random_at(seed + 300), chance(9));
    }
  }

  struct StrandPoint {
    Vector3f position, normal, across;
    float reached = 0, shade = 1;
  };

  void add_strand(const std::vector<StrandPoint>& strand, float phase, float column) {
    const float last = static_cast<float>(strand.size() - 1);
    for (std::size_t s = 0; s < strand.size(); ++s) {
      const StrandPoint& point = strand[s];
      const float t = static_cast<float>(s) / last, half = style_.thickness * (1 - 0.80f * t * t * t);
      const auto k = static_cast<std::uint32_t>(positions_.size());
      for (const float side : {-1.0f, 1.0f}) {
        positions_.push_back(point.position + side * half * point.across);
        normals_.push_back(point.normal);
        uvs_.emplace_back(column + 0.002f * side, t);
        tints_.push_back(point.shade);
        flex_.emplace_back(point.reached * point.reached / (point.reached + 0.04f), phase);
      }
      if (s + 1 < strand.size()) triangles_.insert(triangles_.end(), {k, k + 1, k + 2, k + 1, k + 3, k + 2});
    }
  }

  // ผมเกรียน: เส้นสั้นทั่วหัว แนบไปตามแนวขวัญ
  void add_buzz() {
    constexpr float kPerArea = 1.15e6f;  // เส้นต่อตารางเมตร
    std::uint32_t seed = 1;
    for (std::size_t t = 0; t < skin_.triangles.size(); t += 3) {
      const auto corner = [&](const Points& rows, std::size_t k) { return row(rows, static_cast<int>(skin_.triangles[t + k])); };
      const Vector3f a = corner(skin_.positions, 0), b = corner(skin_.positions, 1), c = corner(skin_.positions, 2);
      if (density(a + shift_) + density(b + shift_) + density(c + shift_) <= 0) continue;
      const int tries = static_cast<int>(0.5f * (b - a).cross(c - a).norm() * kPerArea + random_at(static_cast<std::uint32_t>(t) + 5));
      for (int i = 0; i < tries; ++i, seed += 11) {
        float x = random_at(seed), y = random_at(seed + 1);
        if (x + y > 1) x = 1 - x, y = 1 - y;
        const Vector3f root = (1 - x - y) * a + x * b + y * c, p = root + shift_;
        if (on_ear_tip(p) || random_at(seed + 2) >= density(p)) continue;
        const Vector3f normal = ((1 - x - y) * corner(skin_.normals, 0) + x * corner(skin_.normals, 1) + y * corner(skin_.normals, 2)).normalized();
        const float top = smooth(0.335f, 0.385f, p.y()), side = p.x() > 0 ? 1.0f : -1.0f;
        Vector3f flow = Vector3f(0.10f * side, -1.0f + 0.7f * top, 0.25f + 0.55f * top) + 0.55f * Vector3f(random_at(seed + 3) - 0.5f, random_at(seed + 4) - 0.5f, random_at(seed + 5) - 0.5f);
        flow = (flow - flow.dot(normal) * normal).normalized();
        const float length = (0.0052f - 0.0026f * top) * (0.75f + 0.5f * random_at(seed + 6)) * smooth(0.0f, 0.020f, above_hairline(p, style_.cut) + 0.006f);
        const Vector3f across = flow.cross(normal);
        const float shade = 0.45f + 1.5f * std::pow(random_at(seed + 7), 2.0f);  // ปนเส้นหงอก
        std::vector<StrandPoint> strand;
        for (int s = 0; s <= style_.rows; ++s) {
          const float u = static_cast<float>(s) / static_cast<float>(style_.rows);
          strand.push_back({root + length * (u * flow + (0.85f * u - 0.35f * u * u) * normal), (normal + 0.3f * flow).normalized(), across, length * u, shade * (0.6f + 0.4f * u)});
        }
        add_strand(strand, 0, random_at(seed + 8));
      }
    }
  }

  bool shaved(const Vector3f& p) const {
    return style_.cut == Cut::kBuzz || (style_.cut == Cut::kMohawk && std::abs(p.x()) > 0.016f);
  }

  float density(const Vector3f& p) const {
    const float edge = smooth(-0.004f, 0.012f, above_hairline(p, style_.cut));
    if (style_.cut != Cut::kBuzz) return edge;
    // กลางหัวบาง ด้านข้างหนา
    const float top = smooth(0.348f, 0.378f, p.y() + 0.12f * std::max(0.0f, p.z() - 0.03f));
    return edge * (1 - 0.55f * top);
  }

  void add_tail() {
    constexpr int kLocks = 46, kSteps = 22;
    const Vector3f tie = kTie - shift_;
    for (int i = 0; i < kLocks; ++i) {
      const auto seed = static_cast<std::uint32_t>(i) + 4000;
      const float angle = 6.2831853f * random_at(seed), spread = std::sqrt(random_at(seed + 100));
      const float length = 0.27f + 0.06f * random_at(seed + 200);
      std::vector<Vector3f> spine;
      for (int s = 0; s <= kSteps; ++s) {
        const float t = static_cast<float>(s) / kSteps;
        const Vector3f center = tie + Vector3f(0, 0.030f * std::sin(t * 3.0f) - length * std::pow(t, 1.35f), -0.012f - 0.075f * std::sin(std::min(1.0f, t * 1.5f) * 1.5f));
        const float radius = spread * (0.008f + 0.026f * std::sin(std::min(1.0f, 0.12f + t) * 2.6f));
        const float swirl = angle + 0.7f * std::sin(5 * t + 6 * random_at(seed + 400));
        spine.push_back(center + radius * Vector3f(std::cos(swirl), 0.1f, std::sin(swirl)));
      }
      add_lock(spine, 0.0095f, seed);
    }
  }

  // สลับลำดับเส้น ให้ช่วงต้นเป็นตัวอย่างที่กระจายทั่วทุกช่อ
  std::vector<std::uint32_t> scattered(std::size_t bundle) const {
    const std::size_t count = triangles_.size() / bundle;
    auto step = static_cast<std::size_t>(0.6180339887 * static_cast<double>(count)) + 1;
    while (std::gcd(step, count) != 1) ++step;
    std::vector<std::uint32_t> result;
    result.reserve(triangles_.size());
    for (std::size_t i = 0, strand = 0; i < count; ++i, strand = (strand + step) % count) {
      const auto from = triangles_.begin() + static_cast<std::ptrdiff_t>(strand * bundle);
      result.insert(result.end(), from, from + static_cast<std::ptrdiff_t>(bundle));
    }
    return result;
  }

  ModelPart finish() const {
    ModelPart part;
    const auto count = static_cast<Eigen::Index>(positions_.size());
    part.positions.resize(count, 3);
    part.tints.resize(count, 3);
    part.normals.resize(count, 3);
    part.weights = JointWeights::Zero(count, kJointCount);
    for (Eigen::Index v = 0; v < count; ++v) {
      const Vector3f& p = positions_[static_cast<std::size_t>(v)];
      part.positions.row(v) = p.transpose();
      part.normals.row(v) = normals_[static_cast<std::size_t>(v)].transpose();
      part.tints.row(v).setConstant(tints_[static_cast<std::size_t>(v)]);
      part.weights(v, kHead) = smooth(0.0f, 0.20f, p.y());  // ปลายผมยาวพาดอยู่กับไหล่
    }
    part.uvs = uvs_;
    part.bundle = style_.rows * 6;
    part.triangles = scattered(static_cast<std::size_t>(part.bundle));
    part.flex = flex_;
    dress(part);
    return part;
  }

  ModelPart band() const {
    constexpr int kAround = 24, kSides = 10;
    ModelPart part;
    const auto count = static_cast<Eigen::Index>(kAround * kSides);
    part.positions.resize(count, 3);
    part.normals.resize(count, 3);
    part.tints = Points::Ones(count, 3);
    part.weights = JointWeights::Zero(count, kJointCount);
    part.weights.col(kHead).setOnes();
    part.uvs.assign(static_cast<std::size_t>(count), Eigen::Vector2f(0.5f, 0.5f));
    const Vector3f axis = Vector3f(0, 0.35f, -1).normalized(), x = Vector3f::UnitX(), y = axis.cross(x);
    for (int i = 0; i < kAround; ++i) {
      const float a = 6.2831853f * static_cast<float>(i) / kAround;
      const Vector3f out = std::cos(a) * x + std::sin(a) * y;
      for (int k = 0; k < kSides; ++k) {
        const float b = 6.2831853f * static_cast<float>(k) / kSides;
        const Vector3f normal = std::cos(b) * out + std::sin(b) * axis;
        const Eigen::Index v = i * kSides + k;
        part.positions.row(v) = (kTie - shift_ + 0.012f * axis + 0.0195f * out + 0.0065f * normal).transpose();
        part.normals.row(v) = normal.transpose();
        const auto at = [](int ring, int side) { return static_cast<std::uint32_t>((ring % kAround) * kSides + side % kSides); };
        part.triangles.insert(part.triangles.end(), {at(i, k), at(i + 1, k), at(i, k + 1), at(i, k + 1), at(i + 1, k), at(i + 1, k + 1)});
      }
    }
    part.name = "hair_band";
    part.texture = cv::Mat(1, 1, CV_8UC3, cv::Scalar(60, 60, 205));
    part.surface = Surface::kCloth;
    return part;
  }

  static void dress(ModelPart& part) {
    static const cv::Mat strands = [] {
      cv::Mat3b image(256, 512);
      image.forEach([](cv::Vec3b& pixel, const int* at) {
        const float u = static_cast<float>(at[1]), v = static_cast<float>(at[0]) / 256;
        const float value = 0.86f + 0.16f * noise({u * 0.23f, v * 2.0f, 1}) + 0.12f * noise({u * 0.71f, v * 3.0f, 2});
        pixel = cv::Vec3b::all(cv::saturate_cast<uchar>(255 * value));
      });
      return cv::Mat(image);
    }();
    part.name = "hair";
    part.texture = strands;
    part.surface = Surface::kHair;
    part.tone = Tone::kHair;
  }

  const HairStyle& style_;
  const ModelPart& skin_;
  Vector3f shift_;  // จากพิกัดของหน้านี้ไปพิกัดโมเดลกลาง
  std::vector<int> outside_;
  std::vector<Vector3f> positions_, normals_;
  std::vector<Eigen::Vector2f> uvs_, flex_;
  std::vector<float> tints_;
  std::vector<std::uint32_t> triangles_;
};

}  // namespace

std::size_t hair_count() { return kStyles.size(); }
const wchar_t* hair_name(std::size_t index) { return kStyles.at(index).name; }

Hair build_hair(std::size_t index, const Face& face) {
  const HairStyle& style = kStyles.at(index);
  Hair hair;
  if (style.cut != Cut::kNone) hair.parts = Barber(style, face).work();
  return hair;
}

const std::vector<HairColor>& hair_colors() {
  static const std::vector<HairColor> colors = {
      {L"ดำ", {0.050f, 0.045f, 0.045f}},   {L"น้ำตาล", {0.09f, 0.17f, 0.32f}}, {L"ทอง", {0.34f, 0.62f, 0.88f}},
      {L"แดงส้ม", {0.09f, 0.22f, 0.74f}}, {L"เงิน", {0.82f, 0.78f, 0.76f}},     {L"ชมพู", {0.66f, 0.46f, 0.94f}},
      {L"น้ำเงิน", {0.72f, 0.34f, 0.12f}},  {L"เขียว", {0.34f, 0.62f, 0.18f}},   {L"เทาเข้ม", {0.33f, 0.31f, 0.30f}},
  };
  return colors;
}

}  // namespace cloneface
