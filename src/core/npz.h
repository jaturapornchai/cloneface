#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace cloneface {

// array หนึ่งตัวจากไฟล์ .npz เก็บแบบ row-major
template <typename T>
struct NdArray {
  std::vector<std::size_t> shape;
  std::vector<T> data;
};

// อ่านไฟล์ .npz (zip ของ .npy) เข้าหน่วยความจำ รองรับเฉพาะชนิดที่ไฟล์ GNM ใช้
class NpzFile {
 public:
  explicit NpzFile(const std::string& path);

  NdArray<float> floats(const std::string& name) const;
  NdArray<std::int32_t> ints(const std::string& name) const;
  // ชื่อต่างๆ ใน GNM เป็น ASCII ที่เก็บแบบ UTF-32
  std::vector<std::string> strings(const std::string& name) const;

 private:
  struct Entry {
    std::string descr;
    std::vector<std::size_t> shape;
    std::vector<char> bytes;
  };

  const Entry& entry(const std::string& name) const;
  template <typename T>
  NdArray<T> read(const std::string& name, const std::string& descr) const;

  std::string path_;
  std::map<std::string, Entry> entries_;
};

}  // namespace cloneface
