#include "capture/cameras.h"

#include <windows.h>

#include <mfapi.h>
#include <mfidl.h>
#include <wrl/client.h>

#include <algorithm>
#include <cwctype>
#include <stdexcept>

namespace cloneface {
namespace {

void check(HRESULT result) {
  if (FAILED(result)) throw std::runtime_error("ถามรายชื่อกล้องจาก Windows ไม่ได้");
}

std::wstring attribute(IMFActivate* device, const GUID& key) {
  wchar_t* text = nullptr;
  UINT32 length = 0;
  if (FAILED(device->GetAllocatedString(key, &text, &length))) return {};
  std::wstring result(text, length);
  CoTaskMemFree(text);
  return result;
}

std::string to_utf8(const std::wstring& text) {
  const int size = static_cast<int>(text.size());
  std::string result(static_cast<std::size_t>(WideCharToMultiByte(CP_UTF8, 0, text.data(), size, nullptr, 0, nullptr, nullptr)), '\0');
  WideCharToMultiByte(CP_UTF8, 0, text.data(), size, result.data(), static_cast<int>(result.size()), nullptr, nullptr);
  return result;
}

}  // namespace

std::vector<CameraDevice> list_cameras() {
  check(MFStartup(MF_VERSION, MFSTARTUP_LITE));
  Microsoft::WRL::ComPtr<IMFAttributes> wanted;
  check(MFCreateAttributes(&wanted, 1));
  check(wanted->SetGUID(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID));
  IMFActivate** devices = nullptr;
  UINT32 count = 0;
  check(MFEnumDeviceSources(wanted.Get(), &devices, &count));
  std::vector<CameraDevice> result;
  for (UINT32 i = 0; i < count; ++i) {
    std::wstring link = attribute(devices[i], MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK);
    std::transform(link.begin(), link.end(), link.begin(), [](wchar_t c) { return static_cast<wchar_t>(std::towlower(c)); });
    result.push_back({to_utf8(attribute(devices[i], MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME)),
                      link.find(L"usb#") != std::wstring::npos});
    devices[i]->Release();
  }
  CoTaskMemFree(devices);
  MFShutdown();
  return result;
}

}  // namespace cloneface
