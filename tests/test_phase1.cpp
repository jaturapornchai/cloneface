// เทียบ mesh ของเรากับค่าอ้างอิงจากโค้ด GNM ของ Google (tests/make_gnm_reference.py)
#include <windows.h>

#include <chrono>
#include <exception>
#include <iostream>
#include <string>

#include "core/gnm_model.h"
#include "core/npz.h"

namespace {

constexpr float kTolerance = 1e-6f;  // เมตร = 0.001 มม.

Eigen::VectorXf vector_from(const cloneface::NpzFile& file, const std::string& name) {
  const auto array = file.floats(name);
  return Eigen::Map<const Eigen::VectorXf>(array.data.data(),
                                           static_cast<Eigen::Index>(array.data.size()));
}

cloneface::Points points_from(const cloneface::NpzFile& file, const std::string& name) {
  const auto array = file.floats(name);
  return Eigen::Map<const cloneface::Points>(array.data.data(),
                                             static_cast<Eigen::Index>(array.shape.at(0)), 3);
}

int compare_variant(const std::string& root, const cloneface::NpzFile& reference,
                    const std::string& variant) {
  const cloneface::GnmModel model(root + "/models/gnm/" + variant + ".npz");
  int failures = 0;
  for (const std::string test_case :
       {"neutral", "identity", "expression", "rotation", "translation", "combined"}) {
    const std::string prefix = variant + "_" + test_case + "_";
    cloneface::GnmParameters parameters;
    parameters.identity = vector_from(reference, prefix + "identity");
    parameters.expression = vector_from(reference, prefix + "expression");
    parameters.rotations = points_from(reference, prefix + "rotations");
    parameters.translation = vector_from(reference, prefix + "translation").transpose();
    const cloneface::Points expected = points_from(reference, prefix + "vertices");

    const auto start = std::chrono::steady_clock::now();
    const cloneface::Points actual = model.vertices(parameters);
    const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;

    // ขนาดผิดหรือมี NaN ต้องไม่ผ่าน จึงเช็กแบบ "ต้องน้อยกว่าเกณฑ์"
    const bool same_size = actual.rows() == expected.rows();
    const float error =
        same_size ? (actual - expected).rowwise().norm().maxCoeff<Eigen::PropagateNaN>() : -1.0f;
    const bool passed = same_size && error <= kTolerance;
    std::cout << (passed ? "ผ่าน    " : "ไม่ผ่าน  ") << variant << " " << test_case << ": คลาดมากสุด "
              << error * 1000 << " มม. (" << elapsed.count() << " ms)\n";
    if (!passed) ++failures;
  }
  return failures;
}

}  // namespace

int main(int argc, char** argv) {
  SetConsoleOutputCP(CP_UTF8);
  if (argc != 2) {
    std::cerr << "ใช้: test_phase1 <โฟลเดอร์โปรเจกต์>\n";
    return 2;
  }
  try {
    const std::string root = argv[1];
    const cloneface::NpzFile reference(root + "/tests/reference/gnm_mesh.npz");
    const int failures = compare_variant(root, reference, "gnm_head") +
                         compare_variant(root, reference, "gnm_openxr_head");
    return failures == 0 ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "ผิดพลาด: " << error.what() << '\n';
    return 1;
  }
}
