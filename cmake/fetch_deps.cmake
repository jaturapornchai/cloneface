# ดาวน์โหลดโมเดลและ LiteRT แบบล็อกรุ่น พร้อมตรวจ checksum
# ใช้: cmake -P cmake/fetch_deps.cmake   (ไฟล์ที่ถูกต้องอยู่แล้วจะไม่โหลดซ้ำ)
cmake_minimum_required(VERSION 3.23)
get_filename_component(ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

function(fetch url dest hash)
  message(STATUS "${dest}")
  file(DOWNLOAD "${url}" "${ROOT}/${dest}" EXPECTED_HASH ${hash} TLS_VERIFY ON STATUS status)
  list(GET status 0 code)
  if(NOT code EQUAL 0)
    message(FATAL_ERROR "ดาวน์โหลดไม่สำเร็จ: ${url} (${status})")
  endif()
endfunction()

set(LITERT "https://storage.googleapis.com/litert/binaries/2.5.0")
fetch(${LITERT}/litert_cc_sdk.zip third_party/litert/litert_cc_sdk.zip
      MD5=a63f613ebc1d43f11e942db313e4bf34)
fetch(${LITERT}/windows_x86_64/libLiteRt.dll third_party/litert/windows_x86_64/libLiteRt.dll
      MD5=d0ee30914026f8007193d6c5daa2aa6a)

set(GNM "https://huggingface.co/google/gnm-v4/resolve/8d61589a34a9d2edbaf29a36bf280421f3aab632/v4_0")
fetch(${GNM}/gnm_head.npz models/gnm/gnm_head.npz
      SHA256=89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44)
fetch(${GNM}/gnm_openxr_head.npz models/gnm/gnm_openxr_head.npz
      SHA256=92b12b276fa9612c529ff58ff68847691ba31ec3551f498f8f7e32a5dc544229)

set(GLR "https://huggingface.co/google/glr-v4/resolve/e7139c988ea7c1c6f0fc481fc0a5d7198f0f217a/v4_0/tflite")
fetch(${GLR}/glr_head_small/model.tflite models/glr_head_small/model.tflite
      SHA256=3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174)
fetch(${GLR}/glr_head_large/model.tflite models/glr_head_large/model.tflite
      SHA256=78a9d416fa61f290d0c1a22be8a60626e0b6ce4befab048b8f8ba0e5039459cc)
# metadata บอกเลข vertex ของ 729 จุด (รุ่นเล็กและใหญ่ใช้ไฟล์เดียวกัน)
fetch(${GLR}/glr_head_large/metadata.json models/glr_metadata.json
      SHA256=6e3426d4e9d84eeef0fc6fd29b00ed01ce7ea57d7da85e729a00c16bf41102b2)

fetch(https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
      models/mediapipe/face_landmarker.task
      SHA256=64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff)
fetch(https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
      models/mediapipe/hand_landmarker.task
      SHA256=fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1)

# รูปทดสอบ: ใบหน้าสังเคราะห์ของ Google (ไม่ใช่คนจริง)
set(SAMPLES "https://raw.githubusercontent.com/google/GNM/69a73d4e70c0daacdb2af9e71cc8e52260868781/gnm/prediction/fitter/sample_data")
fetch(${SAMPLES}/same_person_images/set_01/image_01.jpg tests/data/face_01.jpg
      SHA256=8f0b20aa4375b3ebc80ac21c9cd50f116be9ea6af012cdb3159d2c9d11db8f95)
fetch(${SAMPLES}/same_person_images/set_01/image_02.jpg tests/data/face_02.jpg
      SHA256=774920a691beac7fbeb4ff953db34d774fa1d360e9e4c3f5aa48be963c4e3d77)
fetch(${SAMPLES}/single_image/image_03.jpg tests/data/face_03.jpg
      SHA256=2ff85db9db340f921715f89bc45e1e4daad1961940c901b437f9fb4bfc59504b)

file(ARCHIVE_EXTRACT INPUT "${ROOT}/third_party/litert/litert_cc_sdk.zip"
     DESTINATION "${ROOT}/third_party/litert")
file(COPY "${ROOT}/third_party/litert/windows_x86_64/libLiteRt.dll"
     DESTINATION "${ROOT}/third_party/litert/litert_cc_sdk")
