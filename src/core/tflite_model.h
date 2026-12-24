#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cloneface {

// โมเดล .tflite ที่มีช่องรับข้อมูลช่องเดียว รันบน CPU ด้วย LiteRT
class TfliteModel {
 public:
  TfliteModel(const std::string& path, int threads);
  // bytes คือเนื้อไฟล์ .tflite ทั้งไฟล์
  TfliteModel(std::vector<char> bytes, int threads);
  ~TfliteModel();
  TfliteModel(TfliteModel&&) noexcept;
  TfliteModel& operator=(TfliteModel&&) noexcept;

  void set_input(const float* values, std::size_t count);
  void set_input(const std::uint8_t* values, std::size_t count);
  void run();
  std::vector<float> output(const std::string& name) const;

 private:
  struct Runtime;

  std::unique_ptr<Runtime> runtime_;
};

}  // namespace cloneface
