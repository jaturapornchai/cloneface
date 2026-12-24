#include "core/npz.h"

#include <cstring>
#include <regex>
#include <stdexcept>

#include "core/zip.h"

namespace cloneface {
namespace {

std::size_t element_count(const std::vector<std::size_t>& shape) {
  std::size_t count = 1;
  for (const std::size_t dim : shape) count *= dim;
  return count;
}

// ขนาดต่อ element จาก descr เช่น "<f4" = 4, "<U9" = 36 (อักขระละ 4 byte)
std::size_t element_size(const std::string& descr) {
  const std::size_t digits = std::stoul(descr.substr(2));
  return descr[1] == 'U' ? digits * 4 : digits;
}

}  // namespace

NpzFile::NpzFile(const std::string& path) : path_(path) {
  for (const auto& [file_name, raw] : read_zip(path)) {
    if (raw.size() < 12 || std::memcmp(raw.data(), "\x93NUMPY", 6) != 0) {
      throw std::runtime_error("ข้อมูลใน .npz เสีย: " + path + " / " + file_name);
    }

    // หัวไฟล์ .npy: รุ่น 1 ใช้ความยาว 2 byte, รุ่น 2 ขึ้นไปใช้ 4 byte
    std::uint32_t header_length = 0;
    const std::size_t length_bytes = raw[6] == 1 ? 2 : 4;
    std::memcpy(&header_length, raw.data() + 8, length_bytes);
    const std::size_t data_begin = 8 + length_bytes + header_length;
    if (data_begin > raw.size()) throw std::runtime_error("หัวไฟล์ .npy เสีย: " + path);
    const std::string header(raw.data() + 8 + length_bytes, header_length);

    static const std::regex kDescr("'descr': *'([^']+)'");
    static const std::regex kShape("'shape': *\\(([^)]*)\\)");
    std::smatch descr;
    std::smatch shape;
    if (!std::regex_search(header, descr, kDescr) || !std::regex_search(header, shape, kShape) ||
        header.find("'fortran_order': False") == std::string::npos) {
      throw std::runtime_error("รูปแบบ .npy ที่ไม่รองรับ: " + header);
    }

    Entry entry;
    entry.descr = descr[1];
    const std::string dims = shape[1];
    static const std::regex kNumber("\\d+");
    for (std::sregex_iterator it(dims.begin(), dims.end(), kNumber), end; it != end; ++it) {
      entry.shape.push_back(std::stoull(it->str()));
    }
    entry.bytes.assign(raw.begin() + static_cast<std::ptrdiff_t>(data_begin), raw.end());
    if (entry.bytes.size() != element_count(entry.shape) * element_size(entry.descr)) {
      throw std::runtime_error("ขนาดข้อมูลไม่ตรงกับ shape: " + path + " / " + file_name);
    }

    std::string name = file_name;
    name.resize(name.size() - std::strlen(".npy"));
    entries_.emplace(std::move(name), std::move(entry));
  }
}

const NpzFile::Entry& NpzFile::entry(const std::string& name) const {
  const auto it = entries_.find(name);
  if (it == entries_.end()) throw std::runtime_error("ไม่มี " + name + " ใน " + path_);
  return it->second;
}

template <typename T>
NdArray<T> NpzFile::read(const std::string& name, const std::string& descr) const {
  const Entry& source = entry(name);
  if (source.descr != descr) {
    throw std::runtime_error(name + " เป็นชนิด " + source.descr + " ไม่ใช่ " + descr);
  }
  NdArray<T> result{source.shape, std::vector<T>(element_count(source.shape))};
  std::memcpy(result.data.data(), source.bytes.data(), source.bytes.size());
  return result;
}

NdArray<float> NpzFile::floats(const std::string& name) const { return read<float>(name, "<f4"); }

NdArray<std::int32_t> NpzFile::ints(const std::string& name) const {
  return read<std::int32_t>(name, "<i4");
}

std::vector<std::string> NpzFile::strings(const std::string& name) const {
  const Entry& source = entry(name);
  if (source.descr.substr(0, 2) != "<U") throw std::runtime_error(name + " ไม่ใช่ข้อความ");
  const std::size_t width = element_size(source.descr);
  std::vector<std::string> result(element_count(source.shape));
  for (std::size_t i = 0; i < result.size(); ++i) {
    for (std::size_t j = 0; j < width; j += 4) {
      const char c = source.bytes[i * width + j];
      if (c == '\0') break;
      result[i].push_back(c);
    }
  }
  return result;
}

}  // namespace cloneface
