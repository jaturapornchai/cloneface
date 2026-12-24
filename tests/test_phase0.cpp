// ตรวจไฟล์โมเดลและตัวหาจุดของ Phase 0
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <string>

#include "core/landmark_model.h"
#include "core/npz.h"

namespace {

constexpr std::size_t kFacePoints = 663;  // ที่เหลืออีก 66 จุดคือลิ้น

int failures = 0;

void expect(bool condition, const std::string& description) {
  std::cout << (condition ? "ผ่าน    " : "ไม่ผ่าน  ") << description << '\n';
  if (!condition) ++failures;
}

float max_difference(const float* a, const float* b, std::size_t count) {
  float result = 0;
  for (std::size_t i = 0; i < count; ++i) result = std::max(result, std::abs(a[i] - b[i]));
  return result;
}

// blendshape ของ OPENXR_HEAD จะใช้กับหน้าที่ fit ด้วย HEAD ได้ ต่อเมื่อ mesh เรียงจุดเหมือนกัน
void test_head_variants(const std::string& root) {
  const cloneface::NpzFile head(root + "/models/gnm/gnm_head.npz");
  const cloneface::NpzFile openxr(root + "/models/gnm/gnm_openxr_head.npz");

  const auto head_template = head.floats("template_vertex_positions");
  const auto openxr_template = openxr.floats("template_vertex_positions");
  expect(head_template.shape == std::vector<std::size_t>{17821, 3}, "HEAD มี 17,821 จุด");
  expect(openxr.floats("expression_basis").shape == std::vector<std::size_t>{68, 17821, 3},
         "OPENXR_HEAD มี 68 blendshape");
  expect(head.ints("triangles").data == openxr.ints("triangles").data, "สามเหลี่ยมเรียงเหมือนกัน");
  const float template_gap = max_difference(head_template.data.data(), openxr_template.data.data(),
                                            head_template.data.size());
  std::cout << "        template ต่างกันมากสุด " << template_gap << '\n';
  expect(template_gap < 1e-6f, "หัวค่าเฉลี่ยเหมือนกัน");

  const auto head_basis = head.floats("vertex_identity_basis");
  const auto openxr_basis = openxr.floats("vertex_identity_basis");
  const auto head_names = head.strings("identity_names");
  const auto openxr_names = openxr.strings("identity_names");
  const std::size_t stride = head_basis.data.size() / head_names.size();
  float basis_gap = 0;
  std::size_t matched = 0;
  for (std::size_t i = 0; i < openxr_names.size(); ++i) {
    const auto it = std::find(head_names.begin(), head_names.end(), openxr_names[i]);
    if (it == head_names.end()) continue;
    ++matched;
    const auto j = static_cast<std::size_t>(it - head_names.begin());
    basis_gap = std::max(basis_gap, max_difference(&openxr_basis.data[i * stride],
                                                   &head_basis.data[j * stride], stride));
  }
  std::cout << "        identity: HEAD " << head_names.size() << ", OPENXR_HEAD "
            << openxr_names.size() << ", ชื่อตรงกัน " << matched << ", ต่างกันมากสุด " << basis_gap << '\n';
  expect(matched == openxr_names.size() && basis_gap < 1e-6f,
         "identity ของ OPENXR_HEAD เป็นส่วนย่อยของ HEAD");
}

void test_landmarks(const std::string& root) {
  cloneface::LandmarkModel model(root + "/models/glr_head_small/model.tflite",
                                 root + "/models/glr_metadata.json");
  expect(model.vertex_indices().size() == 729, "metadata มี 729 จุด");
  expect(std::all_of(model.vertex_indices().begin(), model.vertex_indices().end(),
                     [](int index) { return index >= 0 && index < 17821; }),
         "เลข vertex อยู่ในหัว GNM ทุกจุด");

  const cv::Mat image = cv::imread(root + "/tests/data/face_01.jpg");
  const cloneface::Landmarks original = model.detect(image);
  expect(original.points.size() == 729 && original.sigmas.size() == 729, "ได้ 729 จุดพร้อม sigma");

  // วางรูปเดิมในกรอบที่ใหญ่กว่า จุดต้องเลื่อนตามเท่ากัน จึงจับความผิดของการแปลงพิกัดได้
  const cv::Point2f offset(150, 60);
  cv::Mat canvas(image.rows + 200, image.cols + 260, image.type(), cv::Scalar::all(0));
  image.copyTo(canvas(cv::Rect(cv::Point(offset), image.size())));
  const cloneface::Landmarks moved = model.detect(canvas);
  double error = 0;
  for (std::size_t i = 0; i < kFacePoints; ++i) {
    error += cv::norm(moved.points[i] - offset - original.points[i]) / static_cast<double>(kFacePoints);
  }
  std::cout << "        เลื่อนรูปแล้วจุดคลาดเฉลี่ย " << error << " พิกเซล\n";
  // GLR-Small ให้จุดต่างกันราว 1 พิกเซลอยู่แล้วเมื่อกรอบตัดขยับ จึงเผื่อไว้ 2
  expect(error < 2.0, "พิกัดเลื่อนตามรูป");
}

}  // namespace

int main(int argc, char** argv) {
  SetConsoleOutputCP(CP_UTF8);
  if (argc != 2) {
    std::cerr << "ใช้: test_phase0 <โฟลเดอร์โปรเจกต์>\n";
    return 2;
  }
  try {
    test_head_variants(argv[1]);
    test_landmarks(argv[1]);
  } catch (const std::exception& error) {
    std::cerr << "ผิดพลาด: " << error.what() << '\n';
    return 1;
  }
  return failures == 0 ? 0 : 1;
}
