"""สร้าง tests/reference/mediapipe.json จาก MediaPipe ต้นฉบับ (ใช้ตอนพัฒนาเท่านั้น)

ใช้: python tests/make_mediapipe_reference.py   (ต้องมี pip install mediapipe)
"""

import json
import pathlib

import mediapipe as mp
from mediapipe.tasks import python as tasks
from mediapipe.tasks.python import vision

ROOT = pathlib.Path(__file__).resolve().parent.parent

options = vision.FaceLandmarkerOptions(
    base_options=tasks.BaseOptions(model_asset_path=str(ROOT / "models/mediapipe/face_landmarker.task")),
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True,
)
reference = {"mediapipe": mp.__version__, "images": {}}
with vision.FaceLandmarker.create_from_options(options) as landmarker:
    for path in sorted((ROOT / "tests/data").glob("face_*.jpg")):
        image = mp.Image.create_from_file(str(path))
        result = landmarker.detect(image)
        reference["images"][path.name] = {
            # จุดเป็นพิกเซล โดย z ใช้หน่วยเดียวกับ x
            "points": [
                [p.x * image.width, p.y * image.height, p.z * image.width] for p in result.face_landmarks[0]
            ],
            "blendshapes": {c.category_name: c.score for c in result.face_blendshapes[0]},
            "pose": result.facial_transformation_matrixes[0].tolist(),
        }
(ROOT / "tests/reference/mediapipe.json").write_text(json.dumps(reference), encoding="utf-8")
