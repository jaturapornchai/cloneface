#include "core/zip.h"

#include <miniz.h>

#include <memory>
#include <stdexcept>

namespace cloneface {
namespace {

struct ZipCloser {
  void operator()(mz_zip_archive* zip) const {
    mz_zip_reader_end(zip);
    delete zip;
  }
};

}  // namespace

std::map<std::string, std::vector<char>> read_zip(const std::string& path) {
  std::unique_ptr<mz_zip_archive, ZipCloser> zip(new mz_zip_archive);
  mz_zip_zero_struct(zip.get());
  if (!mz_zip_reader_init_file(zip.get(), path.c_str(), 0)) throw std::runtime_error("เปิดไฟล์ไม่ได้: " + path);
  std::map<std::string, std::vector<char>> files;
  const mz_uint count = mz_zip_reader_get_num_files(zip.get());
  for (mz_uint i = 0; i < count; ++i) {
    mz_zip_archive_file_stat stat;
    if (!mz_zip_reader_file_stat(zip.get(), i, &stat)) throw std::runtime_error("อ่านรายการในไฟล์ไม่ได้: " + path);
    std::vector<char> bytes(static_cast<std::size_t>(stat.m_uncomp_size));
    if (!mz_zip_reader_extract_to_mem(zip.get(), i, bytes.data(), bytes.size(), 0)) {
      throw std::runtime_error("ข้อมูลในไฟล์เสีย: " + path + " / " + stat.m_filename);
    }
    files.emplace(stat.m_filename, std::move(bytes));
  }
  return files;
}

}  // namespace cloneface
