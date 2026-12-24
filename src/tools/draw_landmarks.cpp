// วาด 729 จุดลงบนรูป เพื่อตรวจด้วยตาว่าโมเดลจับถูกตำแหน่ง
// ใช้: draw_landmarks <model.tflite> <glr_metadata.json> <รูปเข้า> <รูปออก>
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <exception>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "core/landmark_model.h"

int main(int argc, char** argv) {
  SetConsoleOutputCP(CP_UTF8);
  if (argc != 5) {
    std::cerr << "ใช้: draw_landmarks <model.tflite> <glr_metadata.json> <รูปเข้า> <รูปออก>\n";
    return 2;
  }
  try {
    using Clock = std::chrono::steady_clock;
    const auto elapsed_ms = [](Clock::time_point since) {
      return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - since).count();
    };

    cv::Mat image = cv::imread(argv[3], cv::IMREAD_COLOR);
    if (image.empty()) throw std::runtime_error(std::string("เปิดรูปไม่ได้: ") + argv[3]);

    auto start = Clock::now();
    cloneface::LandmarkModel model(argv[1], argv[2]);
    std::cout << "โหลดโมเดล " << elapsed_ms(start) << " ms\n";

    start = Clock::now();
    const cloneface::Landmarks landmarks = model.detect(image);
    std::cout << "หา " << landmarks.points.size() << " จุด " << elapsed_ms(start) << " ms\n";

    // ขยายรูปเล็กก่อนวาด ให้แยกจุดที่อยู่ชิดกันได้
    const int zoom = std::max(1, 1200 / std::max(image.cols, image.rows));
    cv::resize(image, image, {}, zoom, zoom, cv::INTER_CUBIC);
    for (const cv::Point2f& point : landmarks.points) {
      cv::circle(image, point * static_cast<float>(zoom), 2, {0, 255, 0}, cv::FILLED, cv::LINE_AA);
    }
    if (!cv::imwrite(argv[4], image)) throw std::runtime_error(std::string("บันทึกรูปไม่ได้: ") + argv[4]);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "ผิดพลาด: " << error.what() << '\n';
    return 1;
  }
}
