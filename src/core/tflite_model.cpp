#include "core/tflite_model.h"

#include <stdexcept>
#include <utility>

#include "absl/types/span.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "litert/cc/options/litert_cpu_options.h"

namespace cloneface {
namespace {

template <typename T>
T unwrap(litert::Expected<T> result, const char* action) {
  if (!result) {
    throw std::runtime_error(std::string("LiteRT: ") + action + ": " + std::string(result.Error().Message()));
  }
  return std::move(*result);
}

void check(const litert::Expected<void>& result, const char* action) {
  if (!result) {
    throw std::runtime_error(std::string("LiteRT: ") + action + ": " + std::string(result.Error().Message()));
  }
}

litert::CpuOptions& unwrap_reference(litert::Expected<litert::CpuOptions&> result) {
  if (!result) throw std::runtime_error("LiteRT: อ่านตัวเลือก CPU ไม่ได้");
  return *result;
}

template <typename Source>
litert::CompiledModel compile(const litert::Environment& environment, const Source& source, int threads) {
  litert::Options options = unwrap(litert::Options::Create(), "สร้าง options");
  check(options.SetHardwareAccelerators(litert::HwAccelerators::kCpu), "เลือก CPU");
  litert::CpuOptions& cpu = unwrap_reference(options.GetCpuOptions());
  check(cpu.SetNumThreads(threads), "ตั้งจำนวน thread");
  return unwrap(litert::CompiledModel::Create(environment, source, options), "โหลดโมเดล");
}

}  // namespace

struct TfliteModel::Runtime {
  Runtime(const std::string& path, int threads)
      : environment(unwrap(litert::Environment::Create({}), "สร้าง environment")),
        model(compile(environment, path, threads)) {
    create_buffers();
  }
  Runtime(std::vector<char> file, int threads)
      : bytes(std::move(file)),
        environment(unwrap(litert::Environment::Create({}), "สร้าง environment")),
        model(compile(environment,
                      litert::BufferRef<std::uint8_t>(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()),
                      threads)) {
    create_buffers();
  }

  void create_buffers() {
    names = unwrap(model.GetSignatureOutputNames(), "อ่านชื่อ output");
    inputs = unwrap(model.CreateInputBuffers(), "สร้างช่องรับข้อมูล");
    outputs = unwrap(model.CreateOutputBuffers(), "สร้าง output");
    if (inputs.size() != 1) throw std::runtime_error("LiteRT: โมเดลต้องมีช่องรับข้อมูลช่องเดียว");
  }

  std::vector<char> bytes;  // โมเดลอ่านจากที่นี่ตลอดอายุ จึงต้องอยู่ก่อน model
  litert::Environment environment;
  litert::CompiledModel model;
  std::vector<absl::string_view> names;
  std::vector<litert::TensorBuffer> inputs;
  std::vector<litert::TensorBuffer> outputs;
};

TfliteModel::TfliteModel(const std::string& path, int threads) : runtime_(std::make_unique<Runtime>(path, threads)) {}

TfliteModel::TfliteModel(std::vector<char> bytes, int threads)
    : runtime_(std::make_unique<Runtime>(std::move(bytes), threads)) {}

TfliteModel::~TfliteModel() = default;
TfliteModel::TfliteModel(TfliteModel&&) noexcept = default;
TfliteModel& TfliteModel::operator=(TfliteModel&&) noexcept = default;

void TfliteModel::set_input(const float* values, std::size_t count) {
  check(runtime_->inputs[0].Write<float>(absl::MakeConstSpan(values, count)), "ส่งข้อมูลเข้าโมเดล");
}

void TfliteModel::set_input(const std::uint8_t* values, std::size_t count) {
  check(runtime_->inputs[0].Write<std::uint8_t>(absl::MakeConstSpan(values, count)), "ส่งข้อมูลเข้าโมเดล");
}

void TfliteModel::run() { check(runtime_->model.Run(runtime_->inputs, runtime_->outputs), "รันโมเดล"); }

std::vector<float> TfliteModel::output(const std::string& name) const {
  for (std::size_t i = 0; i < runtime_->names.size(); ++i) {
    if (runtime_->names[i] != name) continue;
    litert::TensorBuffer& buffer = runtime_->outputs[i];
    std::vector<float> values(unwrap(buffer.PackedSize(), "อ่านขนาด output") / sizeof(float));
    check(buffer.Read<float>(absl::MakeSpan(values)), "อ่าน output");
    return values;
  }
  throw std::runtime_error("LiteRT: โมเดลไม่มี output ชื่อ " + name);
}

}  // namespace cloneface
