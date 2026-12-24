"""สร้างค่าอ้างอิงของ mesh ด้วยโค้ด GNM ของ Google (ใช้ตอนพัฒนาเท่านั้น)

ใช้ (จากโฟลเดอร์โปรเจกต์ โดยวางโค้ด https://github.com/google/GNM
commit 69a73d4e70c0daacdb2af9e71cc8e52260868781 ไว้ที่ third_party/gnm_reference/GNM):
  third_party/gnm_reference/venv/Scripts/python tests/make_gnm_reference.py
"""

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'third_party/gnm_reference/GNM'))

from gnm.shape import gnm_numpy  # noqa: E402

CASES = ('neutral', 'identity', 'expression', 'rotation', 'translation', 'combined')


def make_parameters(case, model, rng):
  """สุ่มเฉพาะส่วนที่กรณีนั้นทดสอบ ส่วนอื่นเป็นศูนย์"""
  everything = case == 'combined'
  parameters = {
      'identity': np.zeros(model.identity_dim),
      'expression': np.zeros(model.expression_dim),
      'rotations': np.zeros((model.num_joints, 3)),
      'translation': np.zeros(3),
  }
  if everything or case == 'identity':
    parameters['identity'] = rng.normal(size=model.identity_dim)
  if everything or case == 'expression':
    parameters['expression'] = rng.uniform(0, 1, model.expression_dim)
  if everything or case == 'rotation':
    parameters['rotations'] = rng.uniform(-0.6, 0.6, (model.num_joints, 3))
  if everything or case == 'translation':
    parameters['translation'] = rng.uniform(-1, 1, 3)
  return {name: value.astype(np.float32) for name, value in parameters.items()}


def main():
  rng = np.random.default_rng(20261224)
  arrays = {}
  for variant in ('gnm_head', 'gnm_openxr_head'):
    model = gnm_numpy.GNM.from_custom_file(ROOT / f'models/gnm/{variant}.npz')
    for case in CASES:
      parameters = make_parameters(case, model, rng)
      vertices = model(**parameters)
      assert vertices.dtype == np.float32 and vertices.shape == (model.num_vertices, 3)
      for name, value in (parameters | {'vertices': vertices}).items():
        arrays[f'{variant}_{case}_{name}'] = value
      moved = np.linalg.norm(vertices - model.template_vertex_positions, axis=1).max()
      print(f'{variant:16} {case:12} ขยับจากหัวค่าเฉลี่ยมากสุด {moved * 1000:8.2f} มม.')
  output = ROOT / 'tests/reference/gnm_mesh.npz'
  np.savez_compressed(output, **arrays)
  print(output, output.stat().st_size, 'bytes')


if __name__ == '__main__':
  sys.stdout.reconfigure(encoding='utf-8')
  main()
