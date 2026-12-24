#pragma once

#include <filesystem>
#include <opencv2/core.hpp>
#include <optional>
#include <vector>

namespace cloneface {

struct Photo {
  cv::Mat image;                // BGR หมุนตาม EXIF แล้ว
  std::optional<double> focal;  // พิกเซล ถ้า EXIF บอก
};

Photo load_photo(const std::filesystem::path& path);
// รูป .jpg .jpeg .png ในโฟลเดอร์ เรียงตามชื่อ
std::vector<std::filesystem::path> list_photos(const std::filesystem::path& folder);
void save_image(const std::filesystem::path& path, const cv::Mat& image);

// ทางยาวโฟกัสเทียบฟิล์ม 35 มม. จากข้อมูล EXIF ดิบ ไม่มีหรือไฟล์เสียคืนค่าว่าง
std::optional<double> focal_35mm(const std::vector<unsigned char>& exif);

}  // namespace cloneface
