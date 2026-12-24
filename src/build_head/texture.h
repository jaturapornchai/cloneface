#pragma once

#include <opencv2/core.hpp>
#include <vector>

#include "build_head/gpu.h"
#include "build_head/head_fitter.h"
#include "core/gnm_model.h"

namespace cloneface {

// รูปหนึ่งใบกับหัวที่ fit แล้วในท่าของรูปนั้น
struct PhotoView {
  cv::Mat image;  // BGR
  Points vertices;
  Camera camera;
};

struct SkinTexture {
  cv::Mat image;                 // BGR ตามผัง uv ของผิว มุมซ้ายบนคือ (0, 0)
  std::vector<cv::Vec3f> gains;  // ตัวคูณสี BGR ที่ใช้กับแต่ละรูปให้สีเข้ากัน
};

// ฉายทุกรูปลงผิวแล้วเกลี่ยเป็นภาพเดียว ลดสีของไฟที่ส่องสองข้างไม่เท่ากัน
// ส่วนที่ไม่มีรูปไหนเห็น เช่น ท้ายทอย เป็นการประมาณจากสีและลายผมที่เห็นด้านข้าง
SkinTexture bake_skin(const Gpu& gpu, const GnmModel& model, const Eigen::VectorXf& identity,
                      const std::vector<PhotoView>& views, int size = 4096);

}  // namespace cloneface
