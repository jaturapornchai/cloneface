#pragma once

#include <map>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

#include "core/tflite_model.h"

namespace cloneface {

float sigmoid(float value);

// หยิบไฟล์ในชุดโมเดล .task ออกมาหนึ่งไฟล์
std::vector<char> take(std::map<std::string, std::vector<char>>& files, const std::string& name);

// ตัดภาพตามกรอบเอียงแล้วย่อขยายให้เต็มสี่เหลี่ยมจัตุรัส
cv::Mat crop(const cv::Mat& rgb, const cv::RotatedRect& region, int size, int border);

void set_image(TfliteModel& model, const cv::Mat& rgb, double scale, double offset);

// สัดส่วนพื้นที่ที่สองกรอบทับกัน
float overlap(const cv::Rect2f& a, const cv::Rect2f& b);

}  // namespace cloneface
