#include "live_face/scene_style.h"

namespace cloneface {
namespace {

constexpr char kShader[] = R"(
#define V vec3
#define S smoothstep
float entrance(vec3 ro, vec3 rd) { return 0.0; }
const V HALL = V(-6.0, F, -28.0), CHEDI = V(6.8, F, -24.0), SALA = V(-10.2, F, -8.0), BELLS = V(9.4, F, -4.8);
// ปาล์ม: x, z, ความสูง
const V PALM[6] = V[](V(-17.0,-35.0,7.0), V(-9.0,-46.0,8.5), V(13.0,-37.0,7.6), V(17.5,-24.0,6.0), V(-19.0,-13.0,5.2), V(19.0,-9.0,5.0));
mat2 rot(float a) { return mat2(cos(a), sin(a), -sin(a), cos(a)); }
float horn(V p, V a, V b, float r0, float r1) {
  V q = p - a, s = b - a;
  float h = clamp(dot(q, s) / dot(s, s), 0.0, 1.0);
  return length(q - s * h) - mix(r0, r1, h);
}
float seg(vec2 p, vec2 a, vec2 b) { vec2 q = p - a, s = b - a; return length(q - s * clamp(dot(q, s) / dot(s, s), 0.0, 1.0)); }
// หลังคาจั่วสามตับ: สัน H ชายคา E ครึ่งกว้าง W
vec2 roof(V q, float H, float E, float W, float z0, float z1) {
  float x = abs(q.x), D = H - E;
  vec2 u = vec2(x, q.y + 0.16 * sin(PI * clamp(x / W, 0.0, 1.0)));
  vec2 a = vec2(0.42 * W, H - 0.60 * D), b = vec2(0.72 * W, H - 0.84 * D), c = vec2(W, E);
  float s = min(seg(u, vec2(0, H), a), min(seg(u, vec2(0.36 * W, H - 0.67 * D), b), seg(u, vec2(0.66 * W, H - 0.91 * D), c)));
  bool border = min(abs(x - a.x + 0.13), min(abs(x - b.x + 0.13), abs(x - c.x + 0.16))) < 0.15 || q.z > z1 - 0.34;
  vec2 d = vec2(max(s - 0.07, max(z0 - q.z, q.z - z1)) * 0.8, border ? 8 : 3);
  // ป้านลม ใบระกา ช่อฟ้า หางหงส์
  float teeth = 0.032 * W * (1.0 - 2.0 * abs(fract(x * 5.5) - 0.5));
  float trim = max(s - 0.03 - 0.023 * W - teeth, abs(q.z - z1) - 0.05);
  V f = V(x, u.y, q.z - z1), k = V(q.x, q.y - H, q.z - z1);
  trim = min(trim, min(horn(k, V(0), V(0, 0.45, 0.22), 0.11, 0.065), horn(k, V(0, 0.45, 0.22), V(0, 1.05, 0.02), 0.065, 0.01)));
  trim = min(trim, horn(k, V(0, 0.44, 0.22), V(0, 0.40, 0.50), 0.05, 0.008));
  trim = min(trim, horn(f, V(a, 0), V(a + vec2(0.20, 0.34), 0), 0.08, 0.01));
  trim = min(trim, horn(f, V(b, 0), V(b + vec2(0.20, 0.34), 0), 0.08, 0.01));
  trim = min(trim, horn(f, V(c, 0), V(c + vec2(0.24, 0.36), 0), 0.08, 0.01));
  d = add(d, trim * 0.7, 4);
  // หน้าบัน
  vec2 nrm = normalize(vec2(0.60 * D, 0.42 * W));
  float gable = max(dot(vec2(x, u.y - H), nrm) + 0.08, H - 0.66 * D - u.y);
  d = add(d, max(gable, abs(q.z - z1 + 0.26) - 0.06) * 0.8, 5);
  return add(d, max(max(abs(u.y - H + 0.66 * D) - 0.09, x - a.x), abs(q.z - z1 + 0.2) - 0.09), 4);
}
float door(vec2 u, float w, float h) { return max(abs(u.x) - w, u.y - h - (w - abs(u.x)) * 1.2); }
vec2 hall(V q) {
  float x = abs(q.x);
  vec2 d = vec2(min(box(q - V(0, 0.16, 0.2), V(3.75, 0.16, 5.0)), box(q - V(0, 0.46, 0.1), V(3.45, 0.16, 4.7))), 7);
  d = add(d, box(q - V(0, 0.33, 0.1), V(3.55, 0.035, 4.8)), 4);
  d = add(d, box(q - V(0, 1.9, -0.6), V(2.25, 1.35, 3.6)), 2);
  // เสารายรอบ บัวหัวเสาทอง
  float cz = clamp(floor(q.z / 1.4 + 0.5), -3.0, 2.0) * 1.4;
  float r = min(length(vec2(x - 2.85, q.z - cz)), length(vec2(abs(x - 1.5) - 0.75, q.z - 4.05)));
  d = add(d, max(r - 0.16 + 0.012 * q.y, abs(q.y - 1.75) - 1.15), 2);
  d = add(d, max(r - 0.14 - 0.13 * S(2.45, 2.85, q.y), abs(q.y - 2.72) - 0.17) * 0.8, 4);
  d = add(d, max(r - 0.19, abs(q.y - 0.72) - 0.1), 4);
  // ประตูซุ้มยอดแหลม
  bool mid = x < 0.78;
  vec2 u = vec2(mid ? q.x : x - 1.45, q.y - 0.62);
  float w = mid ? 0.42 : 0.29, h = mid ? 1.40 : 1.15;
  float frame = max(door(u, w + 0.14, h + 0.10), abs(q.z - 3.02) - 0.06);
  frame = min(frame, horn(V(u, q.z - 3.05), V(0, h + w, 0), V(0, h + w + 0.80, 0), 0.11, 0.008));
  d = add(d, frame * 0.8, 4);
  d = add(d, max(door(u, w, h), abs(q.z - 3.05) - 0.06), 6);
  // หน้าต่างข้างเปิดไฟ
  u = vec2(q.z - clamp(floor(q.z / 1.4), -2.0, 1.0) * 1.4 - 0.7, q.y - 1.05);
  d = add(d, max(door(u, 0.34, 0.95), abs(x - 2.26) - 0.04), 4);
  d = add(d, max(door(u - vec2(0, 0.08), 0.23, 0.80), abs(x - 2.28) - 0.04), 15);
  if (q.y < 2.3) { d.x = min(d.x, 2.42 - q.y); return d; }
  for (int i = 0; i < 3; ++i) {
    float k = float(i), z1 = 2.1 + 1.17 * k;
    vec2 h2 = roof(q, 6.0 - 0.66 * k, 2.95 - 0.08 * k, 3.5 - 0.24 * k, i == 0 ? -4.6 : z1 - 1.3, z1);
    d = add(d, h2.x, h2.y);
  }
  return d;
}
// เจดีย์ทรงระฆัง
float chedi(V q) {
  float y = q.y, r = length(q.xz), R;
  float base = min(box(q - V(0, 0.20, 0), V(2.0, 0.20, 2.0)), min(box(q - V(0, 0.55, 0), V(1.72, 0.16, 1.72)), box(q - V(0, 0.95, 0), V(1.48, 0.26, 1.48))));
  if (y < 2.05) R = 1.45 - 0.36 * (y - 1.2) / 0.85 + 0.09 * abs(sin((y - 1.2) * 11.0));
  else if (y < 3.55) { float k = (y - 2.05) / 1.5; R = 0.80 + 0.32 * pow(1.0 - k, 4.0) - 0.14 * k - 0.30 * pow(k, 8.0) + 0.04 * S(0.04, 0.0, abs(k - 0.55)); }
  else if (y < 4.0) R = 0.22;
  else if (y < 5.35) R = 0.36 - 0.24 * (y - 4.0) / 1.35 + 0.045 * abs(sin(y * 22.0));
  else R = 0.11 * max(6.2 - y, 0.0) + 0.012;
  float body = max(r - R, max(1.2 - y, y - 6.2)) * 0.55;
  body = min(body, box(q - V(0, 3.70, 0), V(0.40, 0.15, 0.40)));
  body = min(body, length(q - V(0, 6.30, 0)) - 0.09);
  return min(base, body);
}
vec2 lamp(V q) {
  float a = max(abs(q.x), abs(q.z));
  float gold = max(length(q.xz) - 0.04, q.y - 1.05);
  gold = min(gold, box(q - V(0, 0.05, 0), V(0.17, 0.05, 0.17)));
  gold = min(gold, box(q - V(0, 0.14, 0), V(0.11, 0.05, 0.11)));
  gold = min(gold, box(q - V(0, 1.07, 0), V(0.14, 0.025, 0.14)));
  gold = min(gold, box(V(abs(q.x) - 0.105, q.y - 1.25, abs(q.z) - 0.105), V(0.014, 0.17, 0.014)));
  gold = min(gold, max(a - (1.66 - q.y) * 0.85, abs(q.y - 1.50) - 0.09) * 0.7);
  gold = min(gold, horn(q, V(0, 1.6, 0), V(0, 1.86, 0), 0.025, 0.004));
  float glass = box(q - V(0, 1.25, 0), V(0.095, 0.15, 0.095));
  return glass < gold ? vec2(glass, 15) : vec2(gold, 4);
}
vec2 plumeria(V q) {
  float trunk = horn(q, V(0), V(0.05, 0.85, 0), 0.17, 0.12);
  trunk = min(trunk, horn(q, V(0.05, 0.85, 0), V(-0.75, 1.65, 0.1), 0.11, 0.05));
  trunk = min(trunk, horn(q, V(0.05, 0.85, 0), V(0.70, 1.80, -0.1), 0.11, 0.05));
  trunk = min(trunk, horn(q, V(0.05, 0.85, 0), V(0.05, 2.05, 0.3), 0.09, 0.05));
  float leaf = min(length((q - V(-0.85, 1.85, 0.1)) * V(1, 1.4, 1)) - 0.55, length((q - V(0.82, 2.0, -0.1)) * V(1, 1.4, 1)) - 0.55);
  leaf = min(leaf, min(length((q - V(0.05, 2.4, 0.3)) * V(1, 1.3, 1)) - 0.58, length((q - V(-0.2, 2.15, -0.5)) * V(1, 1.4, 1)) - 0.5));
  if (leaf < 0.3) {
    leaf -= 0.42 * (noise(q * 6.0) - 0.5) + 0.22 * (noise(q * 15.0) - 0.5);
    leaf = max(leaf, (0.42 - noise(q * 8.0 + 7.0)) * 0.3);
  }
  return leaf * 0.5 < trunk * 0.85 ? vec2(leaf * 0.5, 11) : vec2(trunk * 0.85, 10);
}
vec2 palm(V q, float h) {
  float trunk = max(length(q.xz - vec2(0.06 * q.y * q.y / h, 0)) - 0.19 + 0.01 * q.y - 0.012 * abs(sin(q.y * 14.0)), q.y - h);
  V c = q - V(0.06 * h, h, 0);
  float ang = floor(atan(c.z, c.x) * 1.273 + 0.5) / 1.273;
  vec2 l = rot(-ang) * c.xz;
  float x = clamp(l.x, 0.0, 2.3);
  float wide = 0.40 * sin(PI * x / 2.4) * (0.35 + 1.3 * abs(fract(x * 6.0 - abs(l.y) * 3.0) - 0.5));
  float leaf = length(vec2(max(abs(l.y) - wide, 0.0), c.y - 0.85 * x + 0.46 * x * x + 0.45 * abs(l.y))) - 0.025;
  leaf = min(max(leaf, l.x - 2.3), length(c) - 0.22);
  return trunk < leaf * 0.45 ? vec2(trunk * 0.8, 13) : vec2(leaf * 0.45, 14);
}
vec2 bells(V q) {
  float wood = box(V(abs(q.x) - 1.55, q.y - 1.05, q.z), V(0.07, 1.05, 0.07));
  wood = min(wood, box(q - V(0, 1.95, 0), V(1.85, 0.07, 0.09)));
  float bx = q.x - clamp(floor(q.x / 0.6 + 0.5), -2.0, 2.0) * 0.6, y = q.y - 1.45, r = length(vec2(bx, q.z));
  float bell = max(r - 0.19 + 0.10 * S(-0.1, 0.24, y) - 0.04 * S(-0.14, -0.24, y), abs(y) - 0.23) * 0.8;
  bell = min(bell, max(r - 0.014, abs(q.y - 1.80) - 0.14));
  bell = min(bell, horn(V(bx, q.y, q.z), V(0, 2.02, 0), V(0, 2.25, 0), 0.07, 0.005));
  return wood < bell ? vec2(wood, 12) : vec2(bell, 4);
}
float post(V q) { return min(box(q - V(0, 0.27, 0), V(0.12, 0.27, 0.12)), length((q - V(0, 0.68, 0)) * V(1, 0.6, 1)) - 0.09); }
)"
R"(vec2 map(vec3 p) {
  vec2 d = vec2(p.y - F, 1);
  V q = p - HALL;
  q.xz = rot(-0.33) * q.xz;
  float bound = box(q - V(0, 3.6, 0), V(3.9, 3.7, 5.4));
  if (bound > 0.15) d.x = min(d.x, bound);
  else { vec2 h = hall(q); d = add(d, h.x, h.y); }
  bool far = p.z < -17.0;
  q = p - (far ? CHEDI : V(12.6, F, -9.6));
  float size = far ? 1.0 : 0.56;
  d.x = min(d.x, far ? -11.0 - p.z : p.z + 22.0);
  bound = box(q - V(0, 3.2, 0) * size, V(3.7, 3.3, 2.1) * size);
  if (bound > 0.15) d.x = min(d.x, bound);
  else {
    q.xz = rot(-0.3) * q.xz;
    d = add(d, chedi(q / size) * size, 9);
    q.x = abs(q.x) - 2.9 * size;
    d = add(d, chedi(q / (0.40 * size)) * 0.40 * size, 9);
  }
  // กำแพงแก้ว
  q = p - V(0, F, 0);
  float fx = abs(q.x);
  float wall = min(box(V(fx - 7.9, q.y - 0.21, q.z + 15.0), V(6.1, 0.21, 0.09)), box(V(fx - 14.0, q.y - 0.21, q.z + 5.5), V(0.09, 0.21, 9.5)));
  d = add(d, wall, 2);
  float px = q.x - clamp(floor(q.x * 0.5 + 0.5), -7.0, 7.0) * 2.0;
  if (fx > 1.0) d = add(d, post(V(px, q.y, q.z + 15.0)) * 0.8, q.y > 0.56 ? 4.0 : 2.0);
  d = add(d, post(V(fx - 14.0, q.y, q.z + 5.5 - clamp(floor((q.z + 5.5) * 0.5 + 0.5), -4.0, 4.0) * 2.0)) * 0.8, q.y > 0.56 ? 4.0 : 2.0);
  q = p - V(0, F, -6.0);
  q.x = abs(q.x) - 1.35;
  bound = box(q - V(0, 0.93, 0), V(0.2, 0.93, 0.2));
  if (bound > 0.08) d.x = min(d.x, bound);
  else { vec2 h = lamp(q); d = add(d, h.x, h.y); }
  q = p - (p.x < 0.2 ? V(-5.7, F, -9.5) : V(6.1, F, -8.6));
  bound = box(q - V(0, 1.5, 0), V(1.6, 1.55, 1.25));
  if (bound > 0.1) d.x = min(d.x, bound);
  else { vec2 h = plumeria(q); d = add(d, h.x, h.y); }
  // ปาล์มต้นที่ใกล้สุด
  V one = PALM[0];
  float near = 1e9;
  for (int i = 0; i < 6; ++i) { float b = length(p.xz - PALM[i].xy); if (b < near) { near = b; one = PALM[i]; } }
  bound = max(near - 2.9, p.y - F - one.z - 1.0);
  if (bound > 0.1) d.x = min(d.x, bound);
  else { vec2 h = palm(p - V(one.x, F, one.y), one.z); d = add(d, h.x, h.y); }
  // ศาลาและราวระฆัง
  q = p - SALA;
  q.xz = rot(0.955) * q.xz;
  bound = box(q - V(0, 2.3, 0), V(2.1, 2.4, 2.3));
  if (bound > 0.1) d.x = min(d.x, bound);
  else {
    d = add(d, box(q - V(0, 0.18, 0), V(1.65, 0.18, 1.85)), 7);
    d = add(d, box(V(abs(q.x) - 1.25, q.y - 1.35, abs(q.z) - 1.45), V(0.1, 1.0, 0.1)), 2);
    d = add(d, box(V(abs(q.x) - 1.25, q.y - 0.75, q.z), V(0.05, 0.05, 1.45)), 12);
    vec2 h = roof(q, 3.75, 2.25, 1.8, -1.75, 1.75);
    d = add(d, h.x, h.y);
  }
  q = p - BELLS;
  q.xz = rot(-1.1) * q.xz;
  bound = box(q - V(0, 1.15, 0), V(1.9, 1.2, 0.35));
  if (bound > 0.1) d.x = min(d.x, bound);
  else { vec2 h = bells(q); d = add(d, h.x, h.y); }
  return d;
}
V haze() { return mix(V(0.95, 0.52, 0.42), mix(V(0.34, 0.33, 0.38), V(0.66, 0.68, 0.76), snow), min(gloom * 1.25, 1.0)); }
V sky(vec3 rd) {
  float up = max(rd.y, 0.0);
  V color = mix(V(1.45, 0.68, 0.24), V(1.05, 0.40, 0.40), S(0.0, 0.10, up));
  color = mix(color, V(0.42, 0.22, 0.55), S(0.07, 0.24, up));
  color = mix(color, V(0.08, 0.11, 0.34), S(0.2, 0.8, up));
  float west = pow(max(dot(normalize(rd.xz + 1e-4), vec2(-0.30, -0.954)), 0.0), 8.0);
  color += V(0.85, 0.42, 0.08) * west * S(0.20, 0.0, up);
  color += sun_color * 0.5 * pow(max(dot(rd, sun), 0.0), 40.0);
  // เมฆริ้วรับแสงเย็น
  if (rd.y > 0.005) {
    V q = V(rd.xz / (rd.y + 0.10), 3.0) * V(0.55, 1.7, 1.0);
    float c = fbm(q + 0.9 * fbm(q * 2.2, 3), 5);
    V lit = mix(V(1.75, 0.80, 0.34), V(0.80, 0.30, 0.50), S(0.04, 0.22, up));
    lit = mix(lit, V(0.20, 0.13, 0.36), S(0.60, 0.80, c));
    color = mix(color, lit, S(0.46, 0.66, c) * S(0.005, 0.06, rd.y) * 0.9);
  }
  if (gloom > 0.0) {
    V q = V(rd.xz / (up + 0.16) * 0.8, 6.0);
    float thick = fbm(q + 0.8 * fbm(q * 1.7, 3), 5);
    V cloud = mix(haze() * 1.15, haze() * mix(1.35, 0.40, S(0.30, 0.68, thick)), S(0.0, 0.22, rd.y));
    color = mix(color, cloud, S(0.0, 0.7, gloom));
  }
  // แนวไม้และยอดปรางค์ไกลๆ
  float a = atan(rd.x, -rd.z), el = rd.y / max(length(rd.xz), 0.001);
  float spire = 0.0;
  for (int i = 0; i < 4; ++i) {
    float k = float(i), at = i == 0 ? 0.345 : i == 1 ? 0.043 : i == 2 ? -0.415 : 1.35, tall = i == 0 ? 0.135 : 0.085;
    float x = abs(a - at), y = el / tall;
    float wide = 0.022 * pow(max(1.0 - y, 0.0), 0.7) * (1.0 + 0.25 * abs(sin(y * 30.0))) + 0.0016 * step(y, 1.15);
    spire = max(spire, step(x, wide) * step(y, 1.15));
  }
  color = mix(color, mix(mix(V(0.34, 0.13, 0.20), haze(), 0.45), haze() * 0.7, gloom), spire);
  float cell = floor(a * 10.0), x = (fract(a * 10.0) - 0.5) / 10.0, pick = hash1(cell + 7.0);
  if (pick < 0.45 && el < 0.17) {
    float tall = 0.045 + 0.075 * hash1(cell + 3.0);
    vec2 c = vec2(x + (pick - 0.22) * 0.04 * (1.0 - el / tall), el - tall);
    float droop = c.y + 42.0 * c.x * c.x - 0.004;
    float leaf = length(vec2(c.x, droop * 0.8)) - 0.025 * (0.35 + 0.65 * pow(abs(cos(atan(droop, c.x) * 4.5 + cell)), 2.0));
    float mask = max(S(0.0012, -0.0004, leaf), S(0.0022, 0.0012, abs(c.x)) * step(c.y, 0.0));
    color = mix(color, mix(V(0.050, 0.035, 0.050), haze() * 0.8, 0.25 + 0.45 * gloom), mask);
  }
  for (int i = 0; i < 2; ++i) {
    float k = float(i);
    float h = fbm(V(sin(a) * (7.0 + 5.0 * k), cos(a) * (7.0 + 5.0 * k), 2.5 + 4.0 * k), 5) * (0.070 - 0.022 * k) - 0.012 - 0.004 * k;
    float g = a * (38.0 + 9.0 * k), crown = fract(g) * 2.0 - 1.0, g2 = a * 61.0 + 0.4, crown2 = fract(g2) * 2.0 - 1.0;
    h += max(0.013 * hash1(floor(g) + k) * sqrt(1.0 - crown * crown), 0.010 * hash1(floor(g2) - k) * sqrt(1.0 - crown2 * crown2));
    h += 0.004 * noise(V(a * 260.0, k, 0.5));
    if (el < h) {
      V tree = V(0.022, 0.065, 0.035) * (0.4 + 1.2 * noise(V(a * 160.0, el * 230.0, k + 0.5)));
      tree = mix(tree, V(0.8), snow * 0.35 * noise(V(a * 90.0, el * 150.0, k)));
      color = mix(haze() * 0.8, tree, 0.45 + 0.28 * k);
    }
  }
  return color;
}
V albedo(V p, V n, float m, float t) {
  float grain = noise(p * 40.0);
  if (m < 1.5) {
    float r = length(p.xz), near = S(30.0, 10.0, t);
    V base;
    if (abs(p.x) < 14.0 && p.z > -15.0 || abs(p.x) < 1.7 && p.z > -30.0) {
      // พื้นหินอ่อน
      vec2 g = p.xz / 0.9 + vec2(0.5, 0.2), id = floor(g), f = abs(fract(g) - 0.5);
      V w = V(p.xz * 1.3 + hash2(id) * 9.0, hash2(id + 3.0) * 7.0);
      float vein = S(0.045, 0.0, abs(fbm(w + 1.4 * fbm(w * 1.7, 3), 4) - 0.5));
      base = mix(V(0.60, 0.53, 0.45), V(0.72, 0.67, 0.60), fbm(p * 2.3, 3)) * (0.88 + 0.2 * hash2(id + 7.0));
      if (mod(id.x + id.y, 2.0) > 0.5) base *= V(0.86, 0.76, 0.72);
      base = mix(base, V(0.30, 0.26, 0.26), vein * 0.75 * near);
      base *= 1.0 - 0.45 * S(0.482, 0.496, max(f.x, f.y)) * near;
      if (abs(r - 1.88) < 0.11) base = V(0.30, 0.07, 0.045) * (0.8 + 0.5 * grain);
      if (abs(r - 1.88) < 0.14 && abs(r - 1.88) > 0.11) base = V(0.70, 0.46, 0.13);
      float petal = abs(fract(atan(p.z, p.x) * 5.093) - 0.5) * 2.0, edge = r - 2.08 - 0.40 * (1.0 - petal * petal);
      if (r > 2.08 && edge < 0.0) base = mix(base, V(0.45, 0.14, 0.09), 0.75);
      if (r > 2.08 && abs(edge) < 0.035) base = V(0.72, 0.47, 0.12);
      // สนามหญ้าสองข้าง
      vec2 bed = abs(vec2(abs(p.x) - 7.6, p.z + 10.0)) - vec2(3.6, 3.4);
      float inbed = max(bed.x, bed.y);
      if (inbed < 0.0) base = inbed > -0.22 ? V(0.42, 0.36, 0.30) * (0.8 + 0.4 * grain) : mix(V(0.040, 0.11, 0.015), V(0.16, 0.24, 0.04), fbm(p * 5.0, 4)) * (0.6 + 0.8 * grain);
      // กลีบลีลาวดีร่วง
      vec2 c = p.xz * 5.0, ci = floor(c), o = fract(c) - 0.3 - 0.4 * vec2(hash2(ci + 1.0), hash2(ci + 2.0));
      vec2 tree = p.x < 0.2 ? vec2(-5.7, -9.5) : vec2(6.1, -8.6);
      if (hash2(ci + 5.0) < 0.55 * S(4.5, 1.0, length(p.xz - tree))) base = mix(base, V(0.95, 0.90, 0.72), S(0.20, 0.14, length(o)));
    } else base = mix(V(0.050, 0.085, 0.020), V(0.23, 0.17, 0.09), S(0.4, 0.65, fbm(p * 0.6, 4))) * (0.7 + 0.6 * grain);
    return base;
  }
  if (m < 2.5) return V(0.82, 0.78, 0.71) * (0.90 + 0.14 * fbm(p * 3.0, 4)) * (0.78 + 0.22 * S(F, F + 0.7, p.y));
  if (m < 3.5 || m > 7.5 && m < 8.5) {
    // กระเบื้องเกล็ดเป็นแถว
    float row = p.y * 9.0, col = fract((p.x * 0.8 + p.z) * 6.0 + 0.5 * floor(row)) - 0.5;
    float tile = (0.55 + 0.6 * S(0.0, 0.55, fract(row) - col * col)) * (0.85 + 0.3 * hash3(floor(V(p.x * 6.0, row, p.z * 6.0))));
    return (m < 3.5 ? V(0.70, 0.19, 0.025) : V(0.025, 0.24, 0.085)) * mix(0.95, tile, S(48.0, 20.0, t));
  }
  if (m < 4.5) return V(0.92, 0.60, 0.15) * (0.75 + 0.35 * fbm(p * 9.0, 3));
  if (m < 5.5) {
    bool big = p.z < -15.0;
    V h = p - (big ? HALL : SALA);
    h.xz = rot(big ? -0.33 : 0.955) * h.xz;
    vec2 u = vec2(abs(h.x), h.y - (big ? 3.85 : 3.10));
    float r = length(u);
    u += 0.05 * sin(u.yx * 13.0);
    float curl = sin(u.x * 19.0 + 2.4 * sin(u.y * 9.0)) * sin(u.y * 19.0 + 2.4 * sin(u.x * 11.0));
    float gilt = max(S(0.10, 0.30, curl), S(0.035, 0.015, abs(r - 0.42)));
    gilt = max(gilt, S(0.30, 0.27, r) * (0.45 + 0.55 * S(-0.2, 0.2, sin(atan(u.y, u.x) * 14.0))));
    return mix(V(0.30, 0.025, 0.02), V(0.95, 0.64, 0.17) * (0.8 + 0.3 * grain), gilt);
  }
  if (m < 6.5) {
    // บานประตูลายรดน้ำทรงข้าวหลามตัด
    float x = dot(p.xz - HALL.xz, vec2(0.946, 0.324));
    vec2 v = vec2(x + (p.y - F) * 0.6, x - (p.y - F) * 0.6) * 4.2, f = abs(fract(v) - 0.5);
    float gilt = max(S(0.38, 0.43, max(f.x, f.y)), S(0.22, 0.16, length(f)));
    return mix(V(0.16, 0.012, 0.008), V(0.85, 0.55, 0.12), gilt) * (0.75 + 0.4 * grain);
  }
  if (m < 7.5) return V(0.52, 0.48, 0.43) * (0.8 + 0.35 * fbm(p * 6.0, 4));
  if (m < 9.5) return V(0.95, 0.63, 0.17) * (0.70 + 0.55 * fbm(p * 5.0, 3)) * (0.66 + 0.34 * S(0.0, 0.22, abs(fract(p.y * 3.4) - 0.5)));
  if (m < 10.5) return V(0.33, 0.28, 0.23) * (0.55 + 0.9 * fbm(p * V(14, 7, 14), 4));
  if (m < 11.5) {
    V base = mix(V(0.030, 0.10, 0.015), V(0.20, 0.33, 0.05), noise(p * 11.0)) * (0.7 + 0.6 * noise(p * 31.0));
    float bloom = noise(p * 12.0 + 2.0), flower = S(0.69, 0.75, bloom);
    return mix(base, mix(V(0.95, 0.92, 0.82), V(1.0, 0.66, 0.08), S(0.78, 0.83, bloom)), flower);
  }
  if (m > 11.5 && m < 12.5) return V(0.30, 0.030, 0.015) * (0.8 + 0.35 * fbm(p * V(14, 3, 14), 3));
  if (m < 13.5) return V(0.20, 0.14, 0.09) * (0.6 + 0.8 * S(0.0, 0.5, abs(fract(p.y * 4.5) - 0.5)));
  if (m < 14.5) return mix(V(0.035, 0.10, 0.012), V(0.14, 0.24, 0.035), noise(p * 7.0));
  return V(0.5);
}
V shade(vec3 p, vec3 n, vec3 rd, float m, float t) {
  V base = albedo(p, n, m, t);
  bool lit = m > 14.5, gold = m > 3.5 && m < 4.5 || m > 8.5 && m < 9.5;
  if (m < 1.5) n = normalize(mix(n, V(0, 1, 0), clamp(t * 0.04, 0.0, 1.0)));
  base *= mix(1.0, 0.68, rain);
  if (snow > 0.0 && !lit) {
    float patchy = fbm(V(p.xz * 2.4, 8.0), 4) + 0.3 * noise(V(p.xz * 23.0, 3.0)) - 0.10;
    float cover = m < 1.5 ? S(0.22, 0.52, patchy) : S(0.30, 0.80, n.y + 0.7 * (noise(p * 8.0) - 0.5));
    base = mix(base, V(0.78, 0.81, 0.90), snow * cover * 0.93);
    if (cover > 0.5) gold = false;
  }
  float ao = occlusion(p, n);
  float through = m > 10.5 && m < 11.5 || m > 13.5 && m < 14.5 ? 0.5 : 0.0;
  float facing = max((dot(n, sun) + through) / (1.0 + through), 0.0);
  V light = sun_color * facing * shadow(p + n * (0.02 + 0.001 * t), sun, 24.0);
  V amb = mix(V(0.80, 0.46, 0.26), mix(V(0.46, 0.42, 0.80), haze() * 1.1, gloom), n.y * 0.5 + 0.5);
  light += amb * (0.95 + through) * ao;
  V color = base * light;
  V r = reflect(rd, n);
  if (gold) {
    color = base * (light * 0.55 + sky(normalize(r + V(0, 0.25, 0))) * 0.65 * ao + sun_color * pow(max(dot(r, sun), 0.0), 14.0) * 0.5);
    color += base * V(0.20, 0.10, 0.03) * (1.0 - gloom * 0.6);
  }
  if (lit) color = V(2.7, 1.45, 0.45) * (0.75 + 0.35 * noise(p * 14.0));
  else {
    // โคมส่องพื้นรอบเสา
    V to = V(sign(p.x) * 1.35, F + 1.3, -6.0) - p;
    float d2 = dot(to, to);
    color += base * V(1.6, 0.85, 0.30) * max(dot(n, to) / sqrt(d2), 0.0) / (0.6 + d2 * 1.4) * (0.6 + gloom);
    if (p.z < -17.0 && m > 1.5 && m < 9.5) color += base * V(1.0, 0.55, 0.18) * (1.0 - 0.8 * S(0.3, 4.5, p.y - F)) * (0.45 + 0.3 * gloom) * ao;
  }
  // พื้นขัดมันและเปียกฝนสะท้อนเงา
  if (m < 1.5 && abs(p.x) < 14.0 && p.z > -15.0 && t < 24.0) {
    V nn = normalize(V(0.02 * (noise(p * 3.0) - 0.5 + 3.0 * rain * (noise(p * 11.0) - 0.5)), 1, 0.02 * (noise(p * 3.0 + 9.0) - 0.5)));
    V w = reflect(rd, nn);
    vec2 hit = march(p + V(0, 0.01, 0), w, 45.0);
    V q = p + w * hit.x;
    V seen = hit.x < 0.0 ? sky(w) : hit.y > 14.5 ? V(2.5, 1.35, 0.45) : albedo(q, V(0, 1, 0), hit.y, hit.x + t) * (sun_color * 0.22 + 0.35 + 0.4 * gloom);
    float fresnel = 0.05 + 0.95 * pow(1.0 - max(dot(-rd, nn), 0.0), 4.0);
    float wet = rain * S(0.30, 0.55, fbm(V(p.xz * 0.9, 1.0), 3));
    color = mix(color, seen, fresnel * (0.42 + 0.50 * wet) * (1.0 - 0.9 * snow));
  }
  float fog = 1.0 - exp(-(0.0045 + 0.018 * max(rain, snow)) * max(t - 10.0, 0.0));
  return mix(color, haze(), fog);
}
)";

}  // namespace

const SceneStyle& thai_scene() {
  static const SceneStyle style = {
      L"วัดไทย", kShader,
      {Eigen::Vector3f(0.55f, 0.42f, 0.72f).normalized(), {4.6f, 3.0f, 1.6f}, Eigen::Vector3f(-0.70f, 0.35f, -0.62f).normalized(), {1.0f, 0.50f, 1.20f}, 0.82f},
      {.wind = 1, .rain = 1, .snow = 1, .lightning = 1, .foliage = true}, 0.78f};
  return style;
}

}  // namespace cloneface
