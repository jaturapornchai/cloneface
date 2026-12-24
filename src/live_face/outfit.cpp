#include "live_face/outfit.h"

#include <array>
#include <stdexcept>

#include "live_face/noise.h"
#include "live_face/sdf.h"

namespace cloneface {
namespace {

using Eigen::Vector3f;
using namespace sdf;

// ข้อต่อซีกซ้ายของร่าง ซีกขวาได้จากการกลับ x
const Vector3f kShoulder(0.160f, 0.082f, -0.014f), kElbow(0.226f, -0.175f, -0.028f), kWrist(0.250f, -0.405f, 0.026f);
const Vector3f kHip(0.082f, -0.42f, -0.006f), kKnee(0.096f, -0.80f, 0.010f), kAnkle(0.104f, -1.145f, -0.020f);

Vector3f half(const Vector3f& p) { return {std::abs(p.x()), p.y(), p.z()}; }

float torso(const Vector3f& p) {
  const Vector3f h = half(p);
  float d = ellipsoid(p, {0, -0.055f, -0.014f}, {0.150f, 0.165f, 0.100f});
  d = join(d, ellipsoid(p, {0, -0.25f, -0.004f}, {0.120f, 0.19f, 0.086f}), 0.05f);
  d = join(d, ellipsoid(p, {0, -0.385f, -0.010f}, {0.142f, 0.115f, 0.104f}), 0.05f);
  d = join(d, limb(h, {0.0f, 0.088f, -0.018f}, kShoulder, 0.070f, 0.056f), 0.05f);
  return join(d, limb(p, {0, 0.16f, -0.012f}, {0, 0.06f, -0.016f}, 0.052f, 0.095f), 0.04f);
}

float arm(const Vector3f& p, float shoulder, float elbow, float wrist) {
  const Vector3f h = half(p);
  return join(limb(h, kShoulder, kElbow, shoulder, elbow), limb(h, kElbow, kWrist, elbow, wrist), 0.02f);
}

// แขนที่ตัดปลายไว้ก่อนถึงมือ ให้ปลอกแขนหรือถุงมือมาต่อ
float sleeve(const Vector3f& p, float shoulder, float elbow, float wrist, float length) {
  return cut(arm(p, shoulder, elbow, wrist), (half(p) - kElbow).dot((kWrist - kElbow).normalized()) - length, 0.008f);
}

float leg(const Vector3f& p, float hip, float knee, float ankle) {
  const Vector3f h = half(p);
  const float d = join(limb(h, kHip, kKnee, hip, knee), limb(h, kKnee, kAnkle, knee, ankle), 0.03f);
  return join(d, ellipsoid(h, {0.100f, -0.90f, -0.012f}, {knee * 0.98f, 0.13f, knee * 1.1f}), 0.03f);
}

float hand(const Vector3f& p) {
  const Vector3f h = half(p);
  float d = limb(h, kWrist, {0.253f, -0.435f, 0.030f}, 0.024f, 0.022f);
  d = join(d, box(h, {0.253f, -0.462f, 0.034f}, {0.013f, 0.040f, 0.036f}, 0.012f), 0.022f);
  constexpr std::array<float, 4> kLengths = {0.066f, 0.075f, 0.069f, 0.054f};
  for (int i = 0; i < 4; ++i) {
    const float length = kLengths[static_cast<std::size_t>(i)];
    const float z = 0.059f - 0.0172f * static_cast<float>(i);
    const Vector3f root(0.253f, -0.492f - 0.004f * std::sin(static_cast<float>(i) * 1.05f), z);
    const Vector3f middle = root + length * 0.52f * Vector3f(-0.12f, -1.0f, 0.06f);
    const Vector3f tip = middle + length * 0.50f * Vector3f(-0.42f, -0.90f, 0.05f);
    d = join(d, join(limb(h, root, middle, 0.0092f, 0.0084f), limb(h, middle, tip, 0.0084f, 0.0070f), 0.003f), 0.007f);
  }
  const float thumb = join(limb(h, {0.249f, -0.440f, 0.056f}, {0.238f, -0.476f, 0.082f}, 0.0135f, 0.0105f),
                           limb(h, {0.238f, -0.476f, 0.082f}, {0.231f, -0.507f, 0.086f}, 0.0105f, 0.0080f), 0.004f);
  return join(d, thumb, 0.014f);
}

float bare_body(const Vector3f& p) {
  float d = join(torso(p), arm(p, 0.044f, 0.034f, 0.025f), 0.03f);
  d = join(d, leg(p, 0.078f, 0.050f, 0.036f), 0.02f);
  return std::min(d, hand(p));
}

// พื้นรองเท้าเป็นรูปรอยเท้าหนา
float sole(const Vector3f& p, float grow, float top) {
  const Vector3f h = half(p);
  const Eigen::Vector2f q(h.x() - 0.110f, h.z() - 0.045f);
  const float along = std::clamp(q.y(), -0.075f, 0.082f);
  const float width = 0.036f + 0.010f * smooth(-0.04f, 0.07f, along);
  const float flat = std::hypot(q.x() - 0.004f * smooth(0, 0.08f, along), q.y() - along) - width - grow;
  const float height = std::abs(p.y() - 0.5f * (kFloor + top)) - 0.5f * (top - kFloor);
  return cut(flat, height, 0.008f);
}

float shoe(const Vector3f& p) {
  const Vector3f h = half(p);
  float d = ellipsoid(h, {0.112f, -1.195f, 0.090f}, {0.046f, 0.042f, 0.076f});
  d = join(d, ellipsoid(h, {0.107f, -1.185f, -0.010f}, {0.040f, 0.055f, 0.066f}), 0.05f);
  d = join(d, limb(h, {0.105f, -1.125f, -0.016f}, {0.108f, -1.17f, 0.045f}, 0.043f, 0.034f), 0.035f);
  return cut(d, kFloor + 0.018f - p.y(), 0.006f);
}

float laces(const Vector3f& p) {
  const Vector3f h = half(p);
  float d = 1;
  for (int i = 0; i < 5; ++i) {
    const float t = static_cast<float>(i) / 4;
    const Vector3f center(0.109f, -1.112f - 0.040f * t, 0.027f + 0.062f * t);
    const float tilt = i % 2 ? 0.004f : -0.004f;
    d = std::min(d, limb(h, center + Vector3f(-0.022f, -0.004f, tilt), center + Vector3f(0.022f, -0.004f, -tilt), 0.0030f, 0.0030f));
  }
  return d;
}

// รอยยับของผ้า: ลอนตามแนวขวางแขนขา และลอนใหญ่ไม่เป็นระเบียบ
float folds(const Vector3f& p, float squeeze) {
  const Vector3f bent = p + 0.018f * Vector3f(noise(p * 14), noise(p * 14 + Vector3f(5, 0, 0)), noise(p * 14 + Vector3f(0, 9, 0)));
  const float across = noise({bent.x() * 13, bent.y() * 46, bent.z() * 13});
  const float large = noise(bent * 11 + Vector3f(3, 1, 7));
  return 0.0042f * squeeze * (1 - 2 * std::abs(across)) + 0.0034f * large;
}

float near_joint(const Vector3f& p, const Vector3f& joint, float reach) {
  return std::exp(-(half(p) - joint).squaredNorm() / (reach * reach));
}

class Tailor {
 public:
  explicit Tailor(std::wstring name) { outfit_.name = std::move(name); }

  Tailor& add(const Sdf& shape, const Vector3f& low, const Vector3f& high, float cell, const cv::Vec3f& bgr, Surface surface,
              Tone tone = Tone::kOwn) {
    pieces_.push_back({shape, low, high, cell, bgr, surface, tone});
    return *this;
  }

  Outfit finish() {
    // เงาในซอกคิดจากทุกชิ้นรวมกัน เช่นใต้ชายเสื้อบนกางเกง
    const std::vector<Piece>& pieces = pieces_;
    const Sdf all = [&pieces](const Vector3f& p) {
      float d = std::max(0.02f, p.y() - kFloor);
      for (const Piece& piece : pieces) {
        const float outside = ((p - piece.high).cwiseMax(piece.low - p)).maxCoeff();
        if (outside < 0.08f) d = std::min(d, std::max(piece.shape(p), outside));
      }
      return d;
    };
    for (const Piece& piece : pieces_) {
      ModelPart part = mesh_sdf(piece.shape, all, piece.low, piece.high, piece.cell);
      part.name = "outfit";
      part.texture = cv::Mat(1, 1, CV_8UC3, cv::Scalar(piece.bgr * 255.0f));
      part.surface = piece.surface;
      part.tone = piece.tone;
      outfit_.parts.push_back(std::move(part));
    }
    return std::move(outfit_);
  }

 private:
  struct Piece {
    Sdf shape;
    Vector3f low, high;
    float cell;
    cv::Vec3f bgr;
    Surface surface;
    Tone tone;
  };
  Outfit outfit_;
  std::vector<Piece> pieces_;
};

const Vector3f kTopLow(-0.36f, -0.50f, -0.24f), kTopHigh(0.36f, 0.24f, 0.24f);
const Vector3f kLegLow(-0.26f, kFloor - 0.01f, -0.20f), kLegHigh(0.26f, -0.28f, 0.22f);
const Vector3f kFootLow(-0.19f, kFloor - 0.01f, -0.10f), kFootHigh(0.19f, -1.05f, 0.20f);
const Vector3f kHandLow(-0.30f, -0.60f, -0.03f), kHandHigh(0.30f, -0.37f, 0.12f);

float collar_height(const Vector3f& p) { return 0.146f - 0.24f * p.z(); }

Outfit hoodie() {
  Tailor tailor(L"ฮู้ดกับยีนส์");
  const auto shell = [](const Vector3f& p) {
    const float bend = near_joint(p, kElbow, 0.09f) + near_joint(p, {0.245f, -0.36f, 0.015f}, 0.07f);
    const float waist = smooth(-0.24f, -0.38f, p.y()) * (std::abs(p.x()) < 0.17f ? 1.0f : 0.0f);
    float d = join(torso(p) - 0.016f - 0.010f * smooth(-0.15f, -0.33f, p.y()), sleeve(p, 0.058f, 0.050f, 0.041f, 0.215f), 0.045f);
    d -= folds(p, 0.35f + 1.3f * bend + 0.8f * waist);
    return cut(d, -0.405f - p.y() - (std::abs(p.x()) > 0.19f ? 1.0f : 0.0f), 0.012f);
  };
  const auto pocket = [shell](const Vector3f& p) {
    const float slope = (std::abs(p.x()) - 0.098f + 0.55f * std::max(0.0f, p.y() + 0.30f)) * 0.85f;
    const float flat = std::max({slope, p.y() + 0.235f, -0.385f - p.y(), 0.02f - p.z()});
    return cut(shell(p) - 0.0055f, flat, 0.006f);
  };
  const auto ribs = [](const Vector3f& p) {
    const float line = 0.0011f * std::sin(std::atan2(p.x(), p.z() + 0.01f) * 130);
    const float hem = cut(ellipsoid(p, {0, -0.40f, -0.008f}, {0.160f, 0.30f, 0.122f}) - line, std::abs(p.y() + 0.424f) - 0.026f, 0.010f);
    const Vector3f h = half(p);
    const Vector3f along = (kWrist - kElbow).normalized();
    const float at = (h - kElbow).dot(along);
    const Vector3f out = h - kElbow - at * along;
    const float cuff = cut(out.norm() - 0.0335f - 0.0009f * std::sin(std::atan2(out.x(), out.z()) * 34), std::abs(at - 0.225f) - 0.020f, 0.008f);
    return std::min(hem, cuff);
  };
  const auto hood = [](const Vector3f& p) {
    const float back = smooth(0.06f, -0.09f, p.z());
    const Vector3f center(0, collar_height(p) + 0.010f + 0.012f * back, -0.030f - 0.014f * back);
    float d = ring(p, center, 0.082f + 0.012f * back, 0.086f + 0.022f * back, 0.017f + 0.020f * back);
    d = join(d, ellipsoid(p, {0, 0.085f, -0.128f}, {0.075f, 0.085f, 0.030f}), 0.04f);
    return d - 0.7f * folds(p, 0.6f);
  };
  const auto strings = [](const Vector3f& p) {
    const Vector3f h = half(p);
    float d = limb(h, {0.030f, 0.118f, 0.086f}, {0.036f, 0.040f, 0.114f}, 0.0030f, 0.0030f);
    d = std::min(d, limb(h, {0.036f, 0.040f, 0.114f}, {0.035f, -0.045f, 0.113f}, 0.0030f, 0.0030f));
    return std::min(d, limb(h, {0.035f, -0.045f, 0.113f}, {0.035f, -0.062f, 0.112f}, 0.0046f, 0.0046f));
  };
  const auto jeans = [](const Vector3f& p) {
    const float bend = near_joint(p, kKnee, 0.10f) + 1.6f * near_joint(p, {0.104f, -1.11f, -0.01f}, 0.075f);
    float d = join(torso(p) - 0.006f, leg(p, 0.088f, 0.062f, 0.054f), 0.03f);
    d = cut(d, p.y() + 0.33f, 0.01f) - folds(p, 0.25f + 1.2f * bend);
    const Vector3f h = half(p);
    d += 0.0016f * std::exp(-std::pow((h.z() + 0.004f) / 0.0025f, 2.0f)) * (h.x() > 0.10f ? 1.0f : 0.0f);  // ตะเข็บข้าง
    return cut(d, -1.150f - p.y(), 0.008f);
  };
  const cv::Vec3f teal(0.42f, 0.34f, 0.10f);
  tailor.add(shell, kTopLow, kTopHigh, 0.0036f, teal, Surface::kCloth)
      .add(pocket, {-0.14f, -0.41f, 0.02f}, {0.14f, -0.21f, 0.18f}, 0.003f, teal * 0.94f, Surface::kCloth)
      .add(ribs, {-0.32f, -0.48f, -0.18f}, {0.32f, -0.33f, 0.18f}, 0.0024f, teal * 0.80f, Surface::kCloth)
      .add(hood, {-0.17f, -0.02f, -0.22f}, {0.17f, 0.25f, 0.12f}, 0.003f, teal, Surface::kCloth)
      .add(strings, {-0.05f, -0.08f, 0.07f}, {0.05f, 0.13f, 0.13f}, 0.0016f, {0.88f, 0.90f, 0.92f}, Surface::kCloth)
      .add(jeans, kLegLow, kLegHigh, 0.0036f, {0.42f, 0.27f, 0.16f}, Surface::kDenim)
      .add(shoe, kFootLow, kFootHigh, 0.0026f, {0.26f, 0.24f, 0.80f}, Surface::kLeather)
      .add([](const Vector3f& p) { return sole(p, 0.004f, kFloor + 0.026f); }, kFootLow, kFootHigh, 0.0026f, {0.90f, 0.92f, 0.93f}, Surface::kLeather)
      .add(laces, kFootLow, kFootHigh, 0.0018f, {0.92f, 0.94f, 0.95f}, Surface::kCloth)
      .add(hand, kHandLow, kHandHigh, 0.0022f, {1, 1, 1}, Surface::kSkin, Tone::kSkin);
  return tailor.finish();
}

Outfit armor() {
  Tailor tailor(L"เกราะอัศวิน");
  const auto greave_leg = [](const Vector3f& p) { return leg(p, 0.083f, 0.056f, 0.044f); };  // ผ้ากับเกราะแข้งใช้ขาเดียวกัน ผ้าจึงไม่ทะลุ
  const auto suit = [greave_leg](const Vector3f& p) {
    float d = join(torso(p) - 0.006f, sleeve(p, 0.050f, 0.041f, 0.033f, 0.232f), 0.03f);
    return join(d, greave_leg(p), 0.03f) - folds(p, 0.7f);
  };
  const auto plate = [](const Vector3f& p) {
    const float ridge = 0.012f * std::exp(-std::abs(p.x()) / 0.022f) * smooth(0.02f, 0.07f, p.z());
    const float shape = torso(p) - 0.017f - ridge;
    const float armhole = 0.074f - (half(p) - Vector3f(0.196f, 0.045f, -0.014f)).norm();
    return cut(cut(shape, std::max(p.y() - collar_height(p) + 0.014f, -0.235f - p.y() - 0.35f * std::abs(p.x())), 0.008f), armhole, 0.010f);
  };
  const auto fauld = [](const Vector3f& p) {  // แผ่นเหล็กซ้อนรอบสะโพก
    float d = 1;
    for (int i = 0; i < 3; ++i) {
      const float top = -0.262f - 0.046f * static_cast<float>(i);
      const float grow = 0.018f + 0.006f * static_cast<float>(i) + 0.10f * std::max(0.0f, top - p.y());
      d = std::min(d, cut(torso(p) - grow, std::max(p.y() - top, top - 0.056f - p.y()), 0.005f));
    }
    return d;
  };
  const auto guards = [greave_leg](const Vector3f& p) {
    const Vector3f h = half(p);
    float d = 1;
    for (int i = 0; i < 4; ++i) {  // แผ่นไหล่ซ้อนลงมา
      const float t = static_cast<float>(i);
      const Vector3f center = kShoulder + Vector3f(0.014f + 0.007f * t, 0.012f - 0.034f * t, 0);
      const float size = 0.080f - 0.005f * t;
      const float shell = std::max(ellipsoid(h, center, {size, size * 0.86f, size * 1.05f}), -ellipsoid(h, center, Vector3f(size, size * 0.86f, size * 1.05f) * 0.93f));
      d = std::min(d, cut(shell, center.y() - 0.030f - p.y(), 0.004f));
    }
    const Vector3f along = (kWrist - kElbow).normalized();
    const float at = (h - kElbow).dot(along);
    const float around = (h - kElbow - at * along).norm();
    d = std::min(d, cut(around - 0.052f + 0.045f * at, std::abs(at - 0.128f) - 0.088f, 0.006f));  // ปลอกแขน
    d = std::min(d, ellipsoid(h, kElbow + Vector3f(0.012f, 0, -0.016f), {0.044f, 0.050f, 0.050f}));
    const Vector3f shin = (kAnkle - kKnee).normalized();
    const float down = (h - kKnee).dot(shin);
    const float crest = 0.010f * std::exp(-std::abs(h.x() - 0.10f) / 0.014f) * smooth(0, 0.05f, p.z());
    d = std::min(d, cut(greave_leg(p) - 0.0115f - crest, std::abs(down - 0.185f) - 0.115f, 0.006f));  // เกราะแข้ง
    return std::min(d, ellipsoid(h, kKnee + Vector3f(0, 0.005f, 0.026f), {0.053f, 0.060f, 0.050f}));
  };
  const auto trim = [plate](const Vector3f& p) {
    const Vector3f h = half(p);
    float d = ring(p, {0, collar_height(p) - 0.006f, -0.014f}, 0.090f, 0.088f, 0.0075f);
    const float bottom = std::abs(p.y() + 0.235f + 0.35f * std::abs(p.x()));
    d = std::min(d, cut(plate(p) - 0.003f, bottom - 0.007f, 0.003f));
    for (int i = 0; i < 4; ++i) {
      const float t = static_cast<float>(i);
      const Vector3f center = kShoulder + Vector3f(0.014f + 0.007f * t, 0.012f - 0.034f * t, 0);
      const float size = 0.081f - 0.005f * t;
      const float shell = std::abs(ellipsoid(h, center, {size, size * 0.86f, size * 1.05f})) - 0.003f;
      d = std::min(d, cut(shell, std::abs(p.y() - center.y() + 0.028f) - 0.0035f, 0.002f));
    }
    // ตราบนอก
    const float emblem = std::abs(p.x()) * 1.2f + std::abs(p.y() + 0.030f) * 0.75f - 0.030f;
    d = std::min(d, cut(plate(p) - 0.005f, std::max(emblem, 0.02f - p.z()), 0.003f));
    const float belt = cut(torso(p) - 0.024f, std::abs(p.y() + 0.252f) - 0.004f, 0.003f);
    return std::min(d, std::max(belt, 0.09f - p.z() - std::abs(p.x())));
  };
  const auto cape = [](const Vector3f& p) {
    const float down = std::clamp((0.115f - p.y()) / 1.18f, 0.0f, 1.0f);
    const float width = 0.150f + 0.15f * down;
    const float wave = (0.006f + 0.026f * down) * std::sin(p.x() * (52 - 14 * down) + 1.3f * noise({p.x() * 5, p.y() * 3, 0}));
    const float z = -0.135f - 0.13f * down + 0.9f * p.x() * p.x() + wave;
    const float sheet = (std::abs(p.z() - z) - 0.006f) * 0.62f;
    return cut(sheet, std::max({std::abs(p.x()) - width, p.y() - 0.118f, -1.075f - 0.012f * noise(p * 20) - p.y()}), 0.004f);
  };
  const auto boots = [](const Vector3f& p) {
    return join(shoe(p) - 0.005f, sole(p, 0.005f, kFloor + 0.022f), 0.006f);
  };
  const cv::Vec3f steel(0.74f, 0.71f, 0.68f), gold(0.28f, 0.62f, 0.90f);
  tailor.add(suit, {-0.36f, -1.20f, -0.20f}, {0.36f, 0.20f, 0.20f}, 0.0042f, {0.13f, 0.12f, 0.15f}, Surface::kLeather)
      .add(plate, kTopLow, kTopHigh, 0.0032f, steel, Surface::kMetal)
      .add(fauld, {-0.24f, -0.45f, -0.20f}, {0.24f, -0.24f, 0.20f}, 0.0030f, steel * 0.92f, Surface::kMetal)
      .add(guards, {-0.36f, -1.20f, -0.16f}, {0.36f, 0.20f, 0.16f}, 0.0032f, steel, Surface::kMetal)
      .add(trim, {-0.30f, -0.32f, -0.18f}, {0.30f, 0.20f, 0.20f}, 0.0024f, gold, Surface::kMetal)
      .add(cape, {-0.34f, -1.12f, -0.36f}, {0.34f, 0.14f, -0.02f}, 0.0042f, {0.12f, 0.08f, 0.52f}, Surface::kCloth)
      .add(boots, kFootLow, kFootHigh, 0.0028f, steel * 0.85f, Surface::kMetal)
      .add([](const Vector3f& p) { return hand(p) - 0.003f; }, kHandLow, kHandHigh, 0.0024f, {0.14f, 0.13f, 0.17f}, Surface::kLeather);
  return tailor.finish();
}

Outfit space_suit() {
  Tailor tailor(L"ชุดอวกาศ");
  const auto suit = [](const Vector3f& p) {
    const Vector3f h = half(p);
    const auto rolls = [](float along, float count) { return 0.0055f * std::abs(std::sin(along * count)); };
    const float on_arm = (h - kShoulder).dot((kWrist - kShoulder).normalized());
    const float on_leg = -(p.y() - kHip.y());
    const float arm_rolls = rolls(on_arm, 62) * (near_joint(p, kElbow, 0.085f) + near_joint(p, kShoulder + Vector3f(0.025f, -0.06f, 0), 0.05f));
    const float leg_rolls = rolls(on_leg, 58) * (near_joint(p, kKnee, 0.10f) + near_joint(p, {0.09f, -0.50f, 0}, 0.06f));
    float d = join(torso(p) - 0.030f, sleeve(p, 0.068f, 0.060f, 0.050f, 0.205f) - arm_rolls, 0.03f);
    d = join(d, leg(p, 0.100f, 0.080f, 0.068f) - leg_rolls, 0.025f) - 0.8f * folds(p, 0.35f);
    return cut(d, std::max(-1.115f - p.y(), p.y() - collar_height(p) + 0.006f), 0.01f);
  };
  const auto metal = [](const Vector3f& p) {
    const Vector3f h = half(p);
    float d = ring(p, {0, collar_height(p) - 0.004f, -0.012f}, 0.098f, 0.098f, 0.0150f);
    d = std::min(d, ring(p, {0, collar_height(p) + 0.018f, -0.012f}, 0.093f, 0.093f, 0.0070f));
    const Vector3f along = (kWrist - kElbow).normalized();
    const float at = (h - kElbow).dot(along);
    const float around = (h - kElbow - at * along).norm();
    d = std::min(d, cut(std::abs(around - 0.047f) - 0.006f, std::abs(at - 0.208f) - 0.011f, 0.004f));
    const float shin = std::hypot(h.x() - 0.103f, h.z() + 0.016f);
    return std::min(d, cut(std::abs(shin - 0.066f) - 0.006f, std::abs(p.y() + 1.105f) - 0.012f, 0.004f));
  };
  const auto pack = [](const Vector3f& p) {
    float d = box(p, {0, -0.10f, -0.185f}, {0.135f, 0.185f, 0.065f}, 0.030f);
    d = join(d, box(p, {0, -0.02f, -0.235f}, {0.085f, 0.075f, 0.035f}, 0.018f), 0.008f);
    return std::min(d, limb(half(p), {0.090f, 0.12f, -0.17f}, {0.090f, -0.24f, -0.225f}, 0.026f, 0.026f));
  };
  const auto console = [](const Vector3f& p) {
    float d = box(p, {0, -0.075f, 0.128f}, {0.070f, 0.046f, 0.024f}, 0.008f);
    d = std::max(d, -box(p, {0, -0.066f, 0.155f}, {0.058f, 0.026f, 0.006f}, 0.003f));
    const Vector3f h = half(p);
    d = std::min(d, limb(h, {0.066f, -0.10f, 0.125f}, {0.120f, -0.16f, 0.085f}, 0.0085f, 0.0085f));
    return std::min(d, limb(h, {0.120f, -0.16f, 0.085f}, {0.155f, -0.15f, -0.04f}, 0.0085f, 0.0085f));
  };
  const auto lamps = [](const Vector3f& p) {
    float d = box(p, {0, -0.066f, 0.150f}, {0.055f, 0.022f, 0.002f}, 0.002f);
    for (int i = 0; i < 4; ++i) {
      d = std::min(d, ellipsoid(p, {-0.042f + 0.028f * static_cast<float>(i), -0.106f, 0.151f}, {0.007f, 0.007f, 0.004f}));
    }
    return d;
  };
  const auto stripes = [suit](const Vector3f& p) {
    const Vector3f h = half(p);
    const float on_arm = (h - kShoulder).dot((kElbow - kShoulder).normalized());
    const float band = std::min(std::abs(on_arm - 0.115f) - 0.010f, std::abs(on_arm - 0.148f) - 0.005f);
    float d = cut(suit(p) - 0.0022f, std::max(band, 0.176f - h.x()), 0.002f);
    const float thigh = std::min(std::abs(p.y() + 0.600f) - 0.012f, std::abs(p.y() + 0.632f) - 0.005f);
    return std::min(d, cut(suit(p) - 0.0022f, std::max(thigh, h.x() - 0.19f), 0.002f));
  };
  const auto gloves = [](const Vector3f& p) {
    const Vector3f h = half(p);
    return join(hand(p) - 0.0065f, limb(h, {0.246f, -0.385f, 0.024f}, {0.252f, -0.425f, 0.029f}, 0.040f, 0.030f), 0.012f);
  };
  const auto boots = [](const Vector3f& p) {
    const Vector3f h = half(p);
    float d = join(shoe(p) - 0.013f, limb(h, {0.104f, -1.105f, -0.016f}, {0.105f, -1.16f, -0.012f}, 0.062f, 0.055f), 0.02f);
    d = std::min(d, sole(p, 0.015f, kFloor + 0.034f) - 0.0018f * std::sin(p.z() * 260));
    return cut(d, kFloor - p.y(), 0.004f);
  };
  tailor.add(suit, {-0.38f, -1.16f, -0.22f}, {0.38f, 0.22f, 0.22f}, 0.0040f, {0.86f, 0.87f, 0.88f}, Surface::kCloth)
      .add(metal, {-0.34f, -1.14f, -0.14f}, {0.34f, 0.22f, 0.12f}, 0.0028f, {0.66f, 0.63f, 0.60f}, Surface::kMetal)
      .add(pack, {-0.17f, -0.32f, -0.30f}, {0.17f, 0.17f, -0.10f}, 0.0036f, {0.80f, 0.81f, 0.82f}, Surface::kLeather)
      .add(console, {-0.18f, -0.19f, -0.06f}, {0.18f, -0.01f, 0.17f}, 0.0024f, {0.26f, 0.24f, 0.23f}, Surface::kLeather)
      .add(lamps, {-0.06f, -0.12f, 0.13f}, {0.06f, -0.03f, 0.16f}, 0.0014f, {0.95f, 0.70f, 0.20f}, Surface::kGlow)
      .add(stripes, {-0.34f, -0.68f, -0.18f}, {0.34f, 0.02f, 0.18f}, 0.0030f, {0.12f, 0.36f, 0.92f}, Surface::kCloth)
      .add(gloves, kHandLow - Vector3f::Constant(0.02f), kHandHigh + Vector3f::Constant(0.02f), 0.0026f, {0.30f, 0.29f, 0.30f}, Surface::kLeather)
      .add(boots, kFootLow - Vector3f(0.02f, 0, 0.02f), kFootHigh + Vector3f(0.02f, 0.02f, 0.03f), 0.0030f, {0.32f, 0.31f, 0.32f}, Surface::kLeather);
  return tailor.finish();
}

Outfit dress() {
  Tailor tailor(L"เดรส");
  const auto bodice = [](const Vector3f& p) {
    const Vector3f h = half(p);
    const Vector3f puff = kShoulder + Vector3f(0.022f, -0.030f, 0);
    const float gather = 0.0035f * std::sin(std::atan2(h.z() - puff.z(), h.x() - puff.x()) * 22) * smooth(0.02f, 0.06f, (h - puff).norm());
    float d = join(torso(p) - 0.009f, ellipsoid(h, puff, {0.068f, 0.076f, 0.074f}) - gather, 0.02f) - 0.45f * folds(p, 0.4f);
    d = cut(d, -0.275f - p.y(), 0.01f);
    return cut(d, 0.012f - 0.10f * 1.0f - p.y() - (h.x() < 0.155f ? 1.0f : 0.0f), 0.008f);
  };
  const auto skirt = [](const Vector3f& p) {
    const float down = std::clamp((-0.255f - p.y()) / 0.47f, 0.0f, 1.0f);
    const float angle = std::atan2(p.x(), p.z() + 0.004f);
    const float pleat = (0.002f + 0.017f * down) * std::sin(angle * 18 + 0.8f * std::sin(angle * 3 + 4 * down));
    const float radius = 0.118f + 0.150f * std::pow(down, 0.75f) + pleat;
    const float around = std::hypot(p.x() * 0.92f, (p.z() + 0.004f) * (1.18f - 0.12f * down)) - radius;
    const float thick = down > 0.12f ? std::abs(around + 0.009f) - 0.009f : around;
    return cut(0.72f * thick, std::max(p.y() + 0.250f, -0.725f - p.y()), 0.004f);
  };
  const auto accents = [](const Vector3f& p) {
    const Vector3f h = half(p);
    float d = cut(torso(p) - 0.017f, std::abs(p.y() + 0.262f) - 0.016f, 0.006f);  // เข็มขัดผ้า
    // ปกเสื้อ
    const float outline = std::hypot(p.x(), p.z() + 0.010f) - 0.112f - 0.012f * std::cos(std::atan2(h.x(), p.z()) * 3);
    const float opening = 0.010f - h.x() + 0.12f * std::max(0.0f, collar_height(p) - p.y());
    d = std::min(d, cut(torso(p) - 0.015f, std::max({outline, p.y() - collar_height(p) - 0.006f, p.z() > 0 ? opening : 0.045f - p.y()}), 0.004f));
    d = std::min(d, cut(ring(p, {0, collar_height(p) + 0.002f, -0.010f}, 0.080f, 0.080f, 0.009f), p.z() > 0 ? opening : -1.0f, 0.003f));
    const float arm_at = (h - kShoulder).dot((kElbow - kShoulder).normalized());
    const float arm_out = (h - kShoulder - arm_at * (kElbow - kShoulder).normalized()).norm();
    return std::min(d, cut(arm_out - 0.050f, std::abs(arm_at - 0.106f) - 0.009f, 0.004f));
  };
  const auto ribbon = [](const Vector3f& p) {
    const Vector3f h = half(p);
    float d = ellipsoid(p, {0, 0.094f, 0.103f}, {0.011f, 0.012f, 0.009f});
    d = std::min(d, ellipsoid(h, {0.027f, 0.098f, 0.100f}, {0.024f, 0.016f, 0.0075f}) + 0.0022f * std::sin(h.x() * 420) * smooth(0.03f, 0.01f, h.x()));
    return std::min(d, limb(h, {0.006f, 0.088f, 0.105f}, {0.020f, 0.028f, 0.116f}, 0.0045f, 0.0080f));
  };
  const auto skin = [](const Vector3f& p) {
    float d = join(arm(p, 0.044f, 0.034f, 0.025f), hand(p), 0.012f);
    return std::min(d, cut(leg(p, 0.076f, 0.050f, 0.035f), std::max(p.y() + 0.45f, -0.96f - p.y()), 0.004f));
  };
  const auto socks = [](const Vector3f& p) {
    const float rib = 0.0007f * std::sin(std::atan2(half(p).x() - 0.10f, p.z()) * 44);
    const float cuff = 0.0035f * smooth(0.020f, 0.014f, std::abs(p.y() + 0.915f));
    return cut(leg(p, 0.076f, 0.050f, 0.035f) - 0.0045f - rib - cuff, std::max(p.y() + 0.895f, -1.19f - p.y()), 0.004f);
  };
  const auto shoes = [](const Vector3f& p) {
    const Vector3f h = half(p);
    const float opening = ellipsoid(h, {0.107f, -1.135f, 0.030f}, {0.036f, 0.050f, 0.062f});
    float d = cut(shoe(p) + 0.001f, -opening, 0.006f);
    d = std::min(d, cut(std::abs(shoe(p) - 0.002f) - 0.0025f, std::abs(p.z() - 0.030f) - 0.008f, 0.003f));
    d = std::min(d, cut(d, p.y() + 1.13f, 0.005f));
    return std::min(d, sole(p, 0.001f, kFloor + 0.020f));
  };
  const cv::Vec3f rose(0.44f, 0.30f, 0.78f), cream(0.86f, 0.92f, 0.95f);
  tailor.add(bodice, kTopLow, kTopHigh, 0.0034f, rose, Surface::kCloth)
      .add(skirt, {-0.34f, -0.75f, -0.32f}, {0.34f, -0.24f, 0.32f}, 0.0030f, rose, Surface::kCloth)
      .add(accents, {-0.28f, -0.30f, -0.16f}, {0.28f, 0.21f, 0.16f}, 0.0026f, cream, Surface::kCloth)
      .add(ribbon, {-0.06f, 0.0f, 0.07f}, {0.06f, 0.13f, 0.14f}, 0.0018f, {0.50f, 0.22f, 0.20f}, Surface::kCloth)
      .add(skin, {-0.32f, -0.98f, -0.12f}, {0.32f, 0.14f, 0.14f}, 0.0026f, {1, 1, 1}, Surface::kSkin, Tone::kSkin)
      .add(socks, {-0.18f, -1.21f, -0.10f}, {0.18f, -0.88f, 0.10f}, 0.0026f, cream, Surface::kCloth)
      .add(shoes, kFootLow, kFootHigh, 0.0024f, {0.14f, 0.10f, 0.22f}, Surface::kLeather);
  return tailor.finish();
}

}  // namespace

std::size_t outfit_count() { return 4; }

Outfit build_outfit(std::size_t index) {
  switch (index) {
    case 0: return hoodie();
    case 1: return dress();
    case 2: return armor();
    case 3: return space_suit();
    default: throw std::out_of_range("ไม่มีเสื้อผ้าชุดนี้");
  }
}

float body_distance(const Vector3f& p) { return join(torso(p), arm(p, 0.058f, 0.045f, 0.035f), 0.03f); }

}  // namespace cloneface
