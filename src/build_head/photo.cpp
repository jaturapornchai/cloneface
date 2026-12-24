#include "build_head/photo.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cwctype>
#include <fstream>
#include <iterator>
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>
#include <string>

namespace cloneface {
namespace {

constexpr double kFilmDiagonalMm = 43.27;  // เส้นทแยงของฟิล์ม 36x24 มม.
constexpr std::uint16_t kExifFolderTag = 0x8769;
constexpr std::uint16_t kFocal35mmTag = 0xA405;

std::string display(const std::filesystem::path& path) {
  const std::u8string text = path.u8string();
  return {text.begin(), text.end()};
}

// อ่านตัวเลขจาก EXIF โดยไม่ออกนอกข้อมูล เพราะไฟล์มาจากภายนอก
class ExifReader {
 public:
  explicit ExifReader(const std::vector<unsigned char>& bytes) : bytes_(bytes) {
    // บางรูปมีคำว่า Exif\0\0 นำหน้าส่วน TIFF
    if (bytes.size() >= 6 && std::string(bytes.begin(), bytes.begin() + 4) == "Exif") start_ = 6;
    little_ = bytes.size() > start_ && bytes[start_] == 'I';
  }

  std::optional<std::uint32_t> number(std::size_t offset, int size) const {
    const std::size_t begin = start_ + offset;
    if (begin > bytes_.size() || bytes_.size() - begin < static_cast<std::size_t>(size)) return {};
    std::uint32_t value = 0;
    for (int i = 0; i < size; ++i) {
      const int shift = 8 * (little_ ? i : size - 1 - i);
      value |= static_cast<std::uint32_t>(bytes_[begin + static_cast<std::size_t>(i)]) << shift;
    }
    return value;
  }

  // ค่าของ tag ในตารางที่ offset ชนิด SHORT หรือ LONG
  std::optional<std::uint32_t> tag(std::size_t folder, std::uint16_t wanted) const {
    const auto count = number(folder, 2);
    for (std::uint32_t i = 0; count && i < *count; ++i) {
      const std::size_t entry = folder + 2 + 12ull * i;
      const auto name = number(entry, 2);
      const auto type = number(entry + 2, 2);
      if (!name || !type) return {};
      if (*name == wanted) return number(entry + 8, *type == 3 ? 2 : 4);
    }
    return {};
  }

 private:
  const std::vector<unsigned char>& bytes_;
  std::size_t start_ = 0;
  bool little_ = false;
};

}  // namespace

std::optional<double> focal_35mm(const std::vector<unsigned char>& exif) {
  const ExifReader reader(exif);
  const auto first = reader.number(4, 4);
  if (!first) return {};
  const auto folder = reader.tag(*first, kExifFolderTag);
  if (!folder) return {};
  const auto focal = reader.tag(*folder, kFocal35mmTag);
  if (!focal || *focal == 0 || *focal > 2000) return {};
  return static_cast<double>(*focal);
}

Photo load_photo(const std::filesystem::path& path) {
  // อ่านไฟล์เอง เพราะ cv::imread เปิดชื่อไฟล์ภาษาไทยบน Windows ไม่ได้
  std::ifstream file(path, std::ios::binary);
  const std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(file)), {});
  Photo photo;
  std::vector<int> types;
  std::vector<std::vector<unsigned char>> metadata;
  if (!bytes.empty()) photo.image = cv::imdecodeWithMetadata(bytes, types, metadata, cv::IMREAD_COLOR);
  if (photo.image.empty()) throw std::runtime_error("เปิดรูปไม่ได้: " + display(path));
  for (std::size_t i = 0; i < types.size() && i < metadata.size(); ++i) {
    if (types[i] != cv::IMAGE_METADATA_EXIF) continue;
    if (const auto focal = focal_35mm(metadata[i])) {
      photo.focal = *focal * std::hypot(photo.image.cols, photo.image.rows) / kFilmDiagonalMm;
    }
  }
  return photo;
}

std::vector<std::filesystem::path> list_photos(const std::filesystem::path& folder) {
  std::vector<std::filesystem::path> result;
  if (!std::filesystem::is_directory(folder)) return result;
  for (const auto& entry : std::filesystem::directory_iterator(folder)) {
    std::wstring extension = entry.path().extension().wstring();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](wchar_t c) { return static_cast<wchar_t>(std::towlower(c)); });
    if (extension == L".jpg" || extension == L".jpeg" || extension == L".png") result.push_back(entry.path());
  }
  std::sort(result.begin(), result.end());
  return result;
}

void save_image(const std::filesystem::path& path, const cv::Mat& image) {
  std::vector<unsigned char> bytes;
  const bool encoded = cv::imencode(path.extension().string(), image, bytes, {cv::IMWRITE_JPEG_QUALITY, 97});
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  if (!encoded || !file.flush()) throw std::runtime_error("บันทึกรูปไม่ได้: " + display(path));
}

}  // namespace cloneface
