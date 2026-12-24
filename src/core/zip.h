#pragma once

#include <map>
#include <string>
#include <vector>

namespace cloneface {

// อ่านทุกไฟล์ใน zip เข้าหน่วยความจำ (.npz และ .task ของ MediaPipe เป็น zip)
std::map<std::string, std::vector<char>> read_zip(const std::string& path);

}  // namespace cloneface
