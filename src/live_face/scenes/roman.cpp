#include "live_face/scene_style.h"

namespace cloneface {
namespace {

// ลานฟอรัม: วิหารคอรินเทียน (ซ้าย) ประตูชัยกับโคลอสเซียม (ขวา) ระเบียงเสาสองข้าง พื้นทราเวอร์ทีนลายหินอ่อน
constexpr char kShader[] = R"(
#define S smoothstep
float entrance(vec3 ro, vec3 rd) { return 0.0; }
const vec2 TEMPLE = vec2(-8.4, -28.2), ARCH = vec2(5.9, -37.5), COL = vec2(25.0, -86.0);
mat2 rot(float a) { return mat2(cos(a), -sin(a), sin(a), cos(a)); }
vec3 tat(vec3 p) { vec3 q = p - vec3(TEMPLE.x, F, TEMPLE.y); q.xz = rot(0.30) * q.xz; return q; }
vec3 aat(vec3 p) { vec3 q = p - vec3(ARCH.x, F, ARCH.y); q.xz = rot(-0.14) * q.xz; return q; }
float ell(vec3 p, vec3 r) { float a = length(p / r), b = length(p / (r * r)); return a * (a - 1.0) / max(b, 1e-4); }
float rod(vec3 p, vec3 a, vec3 b, float r) { vec3 pa = p - a, ba = b - a; return length(pa - ba * clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0)) - r; }

// เสาคอรินเทียน q วัดจากโคนเสา
float col5(vec3 q, float h, float R) {
  float r = length(q.xz), y = q.y;
  float away = max(r - R * 1.8, max(y - h, -y));
  if (away > 0.12) return away;
  float a = atan(q.z, q.x), neck = h - 2.3 * R, t = y / h;
  float d = max(r - R * (1.0 - 0.15 * t * t) + 0.10 * R * abs(sin(a * 10.0)), max(y - neck, R * 0.5 - y)) * 0.72;
  float ring = min(length(vec2(r - R * 1.10, y - R * 0.55)) - R * 0.17, length(vec2(r - R * 1.0, y - neck)) - R * 0.10);
  d = min(d, min(ring, box(q - vec3(0, R * 0.2, 0), vec3(R * 1.38, R * 0.2, R * 1.38))));
  float k = clamp((y - neck) / (2.0 * R), 0.0, 1.0);
  float leaf = R * 0.20 * fract(k * 2.0) * (0.35 + 0.65 * abs(cos(a * 6.0 + floor(k * 2.0) * 1.57)));
  d = min(d, max(r - R * (0.86 + 0.50 * k * k) - leaf, max(neck - y, y - h + 0.3 * R)) * 0.55);
  return min(d, box(q - vec3(0, h - 0.16 * R, 0), vec3(R * 1.48, R * 0.17, R * 1.48)) - 0.01);
}

vec3 cq;
vec2 ck;
vec2 temple(vec3 q) {
  // แท่นและบันได
  float base = box(q - vec3(0, 0.35, -2.7), vec3(3.55, 0.35, 3.1));
  for (int i = 0; i < 4; ++i) {
    float hi = 0.0875 * float(i + 1), zl = 0.16 * float(4 - i);
    base = min(base, box(q - vec3(0, hi, 0.4 + zl), vec3(3.05, hi, zl)));
  }
  vec2 d = vec2(base, 2);
  vec3 front = q - vec3((clamp(round(q.x / 1.18 + 2.5), 0.0, 5.0) - 2.5) * 1.18, 0.7, 0);
  vec3 flank = vec3(abs(q.x) - 2.95, q.y - 0.7, q.z + clamp(round(-q.z / 1.18), 1.0, 4.0) * 1.18);
  cq = length(front.xz) < length(flank.xz) ? front : flank;
  ck = vec2(4.1, 0.27);
  float cella = max(box(q - vec3(0, 2.75, -3.65), vec3(2.1, 2.05, 1.95)), -box(q - vec3(0, 2.1, -1.7), vec3(0.72, 1.45, 0.25)));
  d = add(d, cella, 4);
  float beam = box(q - vec3(0, 5.12, -2.35), vec3(3.32, 0.32, 2.68));
  beam = min(beam, box(q - vec3(0, 4.96, -2.35), vec3(3.36, 0.035, 2.72)));
  beam = min(beam, box(q - vec3(0, 5.49, -2.35), vec3(3.55, 0.08, 2.9)) - 0.015);
  d = add(d, beam, 12);
  // หน้าจั่วและหลังคากระเบื้อง
  vec3 g = q - vec3(0, 5.57, -2.35);
  vec2 slope = normalize(vec2(1.35, 3.55));
  float side = dot(vec2(abs(g.x) - 3.55, g.y), slope);
  float tri = max(max(side, -g.y), abs(g.z) - 2.82);
  float deep = max(max(dot(vec2(abs(g.x) - 3.05, g.y - 0.16), slope), 0.16 - g.y), abs(g.z - 2.82) - 0.16);
  d = add(d, max(tri, -deep), 2);
  float roof = max(max(abs(side - 0.09) - 0.075, abs(g.z) - 2.96), max(-g.y - 0.02, abs(g.x) - 3.72));
  d = add(d, roof, 3);
  float figures = ell(g - vec3(0, 0.60, 2.72), vec3(0.20, 0.45, 0.12));
  figures = min(figures, ell(vec3(abs(g.x) - 0.62, g.y - 0.48, g.z - 2.72), vec3(0.19, 0.33, 0.11)));
  figures = min(figures, ell(vec3(abs(g.x) - 1.35, g.y - 0.34, g.z - 2.72), vec3(0.36, 0.17, 0.11)));
  d = add(d, figures, 2);
  float gold = min(ell(g - vec3(0, 1.66, 2.82), vec3(0.17, 0.38, 0.12)), ell(vec3(abs(g.x) - 3.45, g.y - 0.32, g.z - 2.82), vec3(0.15, 0.30, 0.12)));
  return add(d, gold, 5);
}

vec2 arc(vec3 q) {
  float body = box(q - vec3(0, 2.9, 0), vec3(3.3, 2.9, 1.0));
  float hole = q.y < 3.1 ? abs(q.x) - 1.35 : length(vec2(q.x, q.y - 3.1)) - 1.35;
  body = max(body, -hole);
  body = min(body, max(abs(hole - 0.11) - 0.10, max(abs(q.z) - 1.08, 3.0 - q.y)));
  body = min(body, box(q - vec3(0, 5.0, 0), vec3(3.52, 0.12, 1.22)) - 0.02);
  body = min(body, box(q - vec3(0, 6.55, 0), vec3(3.15, 0.75, 0.88)));
  body = min(body, box(q - vec3(0, 7.36, 0), vec3(3.36, 0.09, 1.02)) - 0.02);
  float ax = abs(abs(q.x) - 2.32) - 0.63;
  body = min(body, box(vec3(ax, q.y - 0.4, q.z - 1.1), vec3(0.26, 0.4, 0.22)));
  cq = vec3(ax, q.y - 0.8, q.z - 1.1);
  ck = vec2(4.08, 0.19);
  vec2 d = vec2(body, 6);
  // รถม้าสำริดสี่ตัว
  vec3 h = q - vec3(0, 7.45, 0.1);
  float bd = box(h - vec3(0, 0.75, 0), vec3(1.6, 0.8, 0.8));
  if (bd > 0.2) return add(d, bd, 5);
  h.x -= 0.68 * clamp(floor(h.x / 0.68), -2.0, 1.0) + 0.34;
  float horse = ell(h - vec3(0, 0.66, -0.05), vec3(0.19, 0.24, 0.42));
  horse = min(horse, rod(h, vec3(0, 0.74, 0.22), vec3(0, 1.14, 0.42), 0.095));
  horse = min(horse, rod(h, vec3(0, 1.16, 0.42), vec3(0, 0.99, 0.66), 0.07));
  horse = min(horse, rod(vec3(abs(h.x) - 0.11, h.y, h.z), vec3(0, 0.55, 0.28), vec3(0, 0.05, 0.36), 0.04));
  horse = min(horse, rod(vec3(abs(h.x) - 0.11, h.y, h.z), vec3(0, 0.58, -0.34), vec3(0, 0.05, -0.30), 0.045));
  horse = min(horse, rod(h, vec3(0, 0.6, -0.55), vec3(0, 1.25, -0.55), 0.12));
  return add(d, horse, 5);
}

vec2 colo(vec3 p) {
  vec2 q = p.xz - COL;
  q.y *= 1.15;
  const float R = 20.0, BAY = 6.28318 / 44.0;
  float r = length(q), y = p.y - F;
  float bd = max(abs(r - R + 1.5) - 3.0, y - 15.5);
  if (bd > 0.3) return vec2(bd * 0.85, 6);
  float u = (fract(atan(q.x, q.y) / BAY) - 0.5) * BAY * R;
  float tier = clamp(floor(y / 3.5), 0.0, 2.0), v = y - tier * 3.5;
  float shell = max(abs(r - R + 0.55) - 0.55, y - 14.1);
  float hole = max(v < 2.15 ? abs(u) - 0.92 : length(vec2(u, v - 2.15)) - 0.92, 0.3 - v);
  hole = min(hole, max(abs(u) - 0.34, abs(y - 12.35) - 0.42));
  shell = max(shell, -hole);
  float pier = abs(u) - BAY * R * 0.5;
  shell = min(shell, max(length(vec2(pier, r - R)) - 0.21, y - 14.0));
  float level = abs(y - 3.5 * clamp(round(y / 3.5), 1.0, 4.0));
  shell = min(shell, max(abs(r - R - 0.02) - 0.42, level - 0.17));
  float inner = max(abs(r - R + 2.9) - 0.4, y - 11.4);
  vec2 d = vec2(shell, 6);
  d = add(d, inner, 11);
  return vec2(max(d.x, -y) * 0.85, d.y);
}

float cypress(vec3 q, float h, float r) {
  float t = clamp(q.y / h, 0.0, 1.0);
  float prof = r * pow(max(sin(3.14159 * (t * 0.88 + 0.07)), 0.0), 0.8) * (1.0 - 0.28 * t);
  float d = max(length(q.xz) - prof, max(q.y - h, 0.25 - q.y));
  if (d < 0.4) d += 0.30 * (noise(q * vec3(4.5, 2.0, 4.5)) - 0.5) + 0.12 * (noise(q * 15.0) - 0.5);
  return min(d * 0.55, max(length(q.xz) - 0.12, q.y - 0.8));
}
vec2 map(vec3 p) {
  float r = length(p.xz), y = p.y - F;
  vec2 d = vec2(r < 32.0 ? y : length(vec2(r - 32.0, y)), 1);
  ck = vec2(0);

  vec3 q = tat(p);
  float bd = length(q - vec3(0, 3.5, -2.3)) - 6.2;
  if (bd < 0.4) { vec2 h = temple(q); d = add(d, h.x, h.y); }
  else d = add(d, bd, 2);

  q = aat(p);
  bd = box(q - vec3(0, 4.6, 0), vec3(3.6, 4.6, 1.4));
  if (bd < 0.3) { vec2 h = arc(q); d = add(d, h.x, h.y); }
  else d = add(d, bd, 6);

  if (p.z < -52.0) { vec2 h = colo(p); d = add(d, h.x, h.y); }
  else d = add(d, p.z + 52.5, 6);

  // ระเบียงเสาสองข้าง
  float ax = abs(p.x);
  bd = box(vec3(ax - 11.7, y - 2.2, p.z + 5.0), vec3(1.6, 2.3, 11.2));
  if (bd < 0.3) {
    float zc = clamp(round(p.z / 2.1), -7.0, 2.0) * 2.1;
    cq = vec3(ax - 10.9, y - 0.3, p.z - zc);
    ck = vec2(3.2, 0.21);
    d = add(d, box(vec3(ax - 11.6, y - 0.15, p.z + 5.0), vec3(1.25, 0.15, 10.4)), 2);
    d = add(d, box(vec3(ax - 10.9, y - 3.72, p.z + 5.0), vec3(0.28, 0.22, 10.2)) - 0.01, 12);
    if (p.x < 0.0) d = add(d, box(vec3(ax - 12.6, y - 2.0, p.z + 5.0), vec3(0.16, 1.9, 10.2)), 8);
    vec3 t = vec3(ax - 11.75, y - 4.22, p.z + 5.0);
    t.xy = rot(0.22) * t.xy;
    d = add(d, box(t, vec3(1.3, 0.09, 10.4)), 3);
  } else d = add(d, bd, 2);

  // ต้นสน
  const vec4 TREES[9] = vec4[](vec4(-15.5, -33, 8.2, 0.9), vec4(-13.6, -35, 6.6, 0.8), vec4(-3.2, -44, 8.6, 0.9),
      vec4(13.4, -33, 7.2, 0.85), vec4(15.4, -35, 8.4, 0.95), vec4(-15.5, -12, 7.5, 0.85), vec4(15.2, -13, 7.0, 0.8),
      vec4(-17.5, -18, 8.5, 0.9), vec4(16.5, -20, 8.0, 0.9));
  if (r > 11.0) {
    float best = 1e9;
    vec4 tree;
    for (int i = 0; i < 9; ++i) {
      float k = length(p.xz - TREES[i].xy) - TREES[i].w;
      if (k < best) { best = k; tree = TREES[i]; }
    }
    d = add(d, best > 0.3 ? max(best - 0.2, y - 9.0) : cypress(p - vec3(tree.x, F, tree.y), tree.z, tree.w), 7);
  }

  // รูปหล่อสำริดบนแท่น
  vec3 s = p - vec3(-2.7, F, -15.0);
  bd = box(s - vec3(0.15, 1.6, 0), vec3(0.8, 1.7, 0.6));
  if (bd < 0.2) {
    float stand = box(s - vec3(0, 0.7, 0), vec3(0.36, 0.7, 0.36));
    stand = min(stand, box(vec3(s.x, abs(s.y - 0.73) - 0.67, s.z), vec3(0.46, 0.08, 0.46)) - 0.015);
    d = add(d, stand, 2);
    float body = rod(s, vec3(0, 1.62, 0), vec3(0.02, 2.45, 0), 0.20 - 0.04 * (s.y - 1.9)) + 0.018 * sin(atan(s.z, s.x) * 9.0);
    body = min(body, length(s - vec3(0.02, 2.80, 0.02)) - 0.13);
    body = min(body, rod(s, vec3(0.14, 2.42, 0), vec3(0.40, 2.45, 0.18), 0.065));
    body = min(body, rod(s, vec3(0.40, 2.45, 0.18), vec3(0.66, 2.82, 0.3), 0.05));
    body = min(body, rod(s, vec3(-0.18, 2.42, 0), vec3(-0.30, 1.86, 0.08), 0.06));
    d = add(d, body * 0.85, 5);
  } else d = add(d, bd, 2);

  // ม้านั่งหินอ่อน โถ และกระถางไม้พุ่ม
  vec3 b = p - vec3(-2.55, F, -3.3);
  b.xz = rot(0.45) * b.xz;
  float bench = box(b - vec3(0, 0.44, 0), vec3(0.78, 0.045, 0.24)) - 0.015;
  bench = min(bench, box(vec3(abs(b.x) - 0.56, b.y - 0.2, b.z), vec3(0.07, 0.2, 0.19)) - 0.02);
  d = add(d, bench, 2);
  vec3 j = p - vec3(2.6, F, -3.2);
  bd = length(j - vec3(0, 0.4, 0)) - 0.9;
  if (bd < 0.2) {
    vec3 b1 = vec3(0.46, -0.07, 0.14), b2 = vec3(0.2, -0.12, -0.42);
    float k0 = length(j.xz), k1 = length(j.xz - b1.xz), k2 = length(j.xz - b2.xz);
    vec3 o = j - (k0 < min(k1, k2) ? vec3(0) : k1 < k2 ? b1 : b2);
    float jar = ell(o - vec3(0, 0.38, 0), vec3(0.21, 0.33, 0.21));
    jar = min(jar, cylinder(o - vec3(0, 0.74, 0), 0.062 + 0.03 * S(0.78, 0.86, o.y), 0.11));
    jar = min(jar, length(vec2(length(vec2(abs(o.x) - 0.09, o.y - 0.69)) - 0.09, o.z)) - 0.018);
    d = add(d, jar, 9);
  } else d = add(d, bd, 9);
  vec3 w = vec3(ax - 3.7, y, p.z + 6.8);
  bd = box(w - vec3(0, 0.55, 0), vec3(0.55, 0.62, 0.55));
  if (bd < 0.2) {
    d = add(d, min(box(w - vec3(0, 0.22, 0), vec3(0.34, 0.22, 0.34)), box(w - vec3(0, 0.45, 0), vec3(0.40, 0.04, 0.40))) - 0.012, 2);
    float bush = length(w - vec3(0, 0.76, 0)) - 0.33;
    if (bush < 0.2) bush += 0.16 * (noise(p * 17.0) - 0.5);
    d = add(d, bush * 0.7, 7);
  } else d = add(d, bd, 2);
  if (ck.x > 0.0) d = add(d, col5(cq, ck.x, ck.y), 2);
  return d;
}

vec3 haze() { return mix(vec3(0.86, 0.72, 0.60), mix(vec3(0.44, 0.47, 0.52), vec3(0.80, 0.84, 0.90), snow) * mix(1.0, 0.75, rain), min(gloom * 1.2, 1.0)); }
vec3 amb(vec3 n) { return mix(vec3(0.46, 0.31, 0.19), mix(vec3(0.46, 0.60, 0.92), haze() * 1.05, gloom), n.y * 0.5 + 0.5); }
vec3 fog(vec3 color, float t) { return mix(haze() * 1.08, color, exp(-(0.0048 + 0.016 * max(rain, snow)) * t)); }

// พื้นทราเวอร์ทีนและลายหินอ่อนกลางลาน
vec3 paving(vec2 p) {
  float row = floor(p.y / 0.92), x = p.x + 0.71 * row + 0.3 * hash1(row);
  vec2 id = vec2(floor(x / 1.34), row), f = vec2(fract(x / 1.34) * 1.34, fract(p.y / 0.92) * 0.92);
  float far = S(14.0, 30.0, length(p));
  float tone = hash2(id + 3.0), grain = fbm(vec3(p * vec2(2.2, 7.0), tone * 9.0), 4);
  vec3 base = mix(vec3(0.46, 0.37, 0.25), vec3(0.66, 0.57, 0.43), 0.6 * tone + 0.8 * grain - 0.3);
  base *= 0.82 + 0.28 * noise(vec3(p * 38.0, 1.0));
  float joint = S(0.004, 0.016, min(min(f.x, 1.34 - f.x), min(f.y, 0.92 - f.y)));
  base *= mix(0.45 + 0.55 * joint, 0.97, far);
  base = mix(base, base * vec3(0.66, 0.60, 0.52), S(0.48, 0.75, fbm(vec3(p * 0.45, 4.0), 4)));
  float r = length(p);
  if (r < 2.15) {
    float a = atan(p.y, p.x) / 6.28318 + 0.5;
    float vein = fbm(vec3(p * 5.0, 2.0) + 2.0 * fbm(vec3(p * 2.0, 7.0), 3), 4);
    vec3 white = vec3(0.74, 0.69, 0.60), red = vec3(0.30, 0.06, 0.055), green = vec3(0.075, 0.17, 0.12), yellow = vec3(0.62, 0.40, 0.13);
    vec3 m = white;
    if (r < 0.52) m = red;
    else if (r < 0.62) m = white;
    else if (r < 1.20) {
      float w = abs(fract(a * 16.0) - 0.5) * 2.0, v = (r - 0.62) / 0.58;
      m = w < 1.0 - v ? yellow : mod(floor(a * 16.0), 2.0) < 0.5 ? white : vec3(0.55, 0.50, 0.44);
    } else if (r < 1.34) m = green;
    else if (r < 1.78) {
      vec2 g = vec2(fract(a * 36.0), (r - 1.34) / 0.44);
      float key = step(0.5, fract(max(abs(g.x - 0.5), abs(g.y - 0.5)) * 4.4 + 0.15 * step(0.5, g.x)));
      m = mix(white, vec3(0.13, 0.11, 0.10), key * step(abs(g.y - 0.5), 0.40));
    } else if (r < 1.96) m = red;
    m *= 0.78 + 0.5 * vein + 0.12 * (noise(vec3(p * 70.0, 3.0)) - 0.5);
    float line = min(min(abs(r - 0.52), abs(r - 0.62)), min(min(abs(r - 1.20), abs(r - 1.34)), min(abs(r - 1.78), abs(r - 1.96))));
    m *= 0.55 + 0.45 * S(0.002, 0.012, line);
    base = mix(m, base, S(2.06, 2.08, r));
  }
  if (snow > 0.0) base = mix(base, vec3(0.80, 0.84, 0.91), snow * 0.95 * S(0.20, 0.50, fbm(vec3(p * 1.3, 8.0), 4) + 0.3 * noise(vec3(p * 14.0, 2.0)) - 0.1 + 0.3 * S(1.3, 0.3, r)));
  return base;
}

)"
R"(vec3 sky(vec3 rd) {
  float up = max(rd.y, 0.0), s = max(dot(rd, sun), 0.0);
  vec3 color = mix(vec3(1.00, 0.82, 0.58), mix(vec3(0.52, 0.68, 0.95), vec3(0.16, 0.32, 0.70), S(0.12, 0.7, up)), S(0.0, 0.24, up)) * 1.25;
  color += vec3(1.0, 0.66, 0.32) * (0.25 * pow(s, 5.0) + 0.9 * pow(s, 80.0));
  if (rd.y > 0.01) {
    vec3 q = vec3(rd.xz / (rd.y + 0.11) * 0.9, 5.0);
    float thick = fbm(q * vec3(1.0, 1.7, 1.0) + 0.7 * fbm(q * 2.1, 4), 6);
    float cover = S(0.47, 0.72, thick);
    float lit = fbm(q * vec3(1.0, 1.7, 1.0) + vec3(sun.xz * 0.2, 0), 4);
    color = mix(color, mix(vec3(1.9, 1.55, 1.15), vec3(0.78, 0.70, 0.78), S(0.42, 0.72, lit)), cover * S(0.01, 0.10, rd.y) * 0.9);
    if (gloom > 0.0) {
      vec3 cloud = haze() * mix(1.35, 0.40, S(0.30, 0.68, thick));
      color = mix(color, mix(haze() * 1.1, cloud, S(0.0, 0.2, rd.y)), S(0.0, 0.7, gloom));
    }
  }
  if (rd.y < 0.0) {
    float t = (F - eye.y) / rd.y;
    vec3 base = paving((eye + rd * t).xz) * mix(1.0, 0.6, rain);
    vec3 light = sun_color * max(sun.y, 0.0) + amb(vec3(0, 1, 0)) * 0.95;
    return fog(base * light, t);
  }
  // เนินเมืองไกล
  float a = atan(rd.x, -rd.z), mist = 1.0 - 0.5 * max(rain, snow);
  float hill = 0.030 + 0.085 * (fbm(vec3(sin(a) * 2.6, cos(a) * 2.6, 2.0), 5) - 0.3);
  float cell = floor(a * 110.0), tall = hash1(cell + 7.0);
  float roof = hill + (tall > 0.45 ? 0.014 * tall : 0.0);
  if (rd.y < roof) {
    vec3 land = mix(vec3(0.17, 0.20, 0.10), vec3(0.40, 0.34, 0.20), fbm(vec3(a * 60.0, rd.y * 160.0, 1.0), 4)) * 1.6;
    float house = hash2(floor(vec2(a * 130.0, rd.y * 120.0)));
    if (house > 0.66) land = house > 0.86 ? vec3(0.80, 0.30, 0.16) : vec3(1.20, 0.94, 0.66);
    if (rd.y > hill) land = fract(a * 110.0) > 0.12 && rd.y < roof - 0.004 ? vec3(1.15, 0.90, 0.62) : vec3(0.72, 0.27, 0.15);
    land = mix(land, vec3(0.9, 0.94, 1.0), snow * 0.7);
    color = mix(haze() * 1.1, land * mix(1.0, 0.6, gloom), 0.48 * mist);
  }
  if (a > 0.62 && a < 1.9 && rd.y < 0.085) {
    float u = (fract(a * 26.0) - 0.5) / 26.0;
    if ((rd.y < 0.052 ? abs(u) - 0.014 : length(vec2(u, rd.y - 0.052)) - 0.014) > 0.0 || rd.y > 0.072)
      color = mix(haze() * 1.1, vec3(1.05, 0.76, 0.48) * (0.8 + 0.4 * noise(vec3(a * 300.0, rd.y * 400.0, 0))) * mix(1.0, 0.55, gloom), 0.6 * mist);
  }
  return color;
}

float letters(vec2 q, float w) {
  float cell = floor(q.x / w), h = hash1(cell * 3.7 + floor(q.y) * 11.0);
  vec2 f = vec2(fract(q.x / w), fract(q.y));
  if (h < 0.14 || f.x > 0.78 || f.y < 0.18 || f.y > 0.82) return 0.0;
  return max(step(f.x, 0.2) + step(0.58, f.x) * step(0.5, fract(h * 7.0)), step(abs(f.y - 0.72), 0.1) * step(0.4, fract(h * 13.0)) + step(abs(f.y - 0.4), 0.1) * step(0.5, fract(h * 23.0)));
}

vec3 plain(vec3 p, vec3 n, float m, float t) {
  vec3 base = vec3(0.7);
  float through = 0.0;
  float vein = 1.0 - S(0.0, 0.035, abs(fbm(p * 1.7 + 2.5 * fbm(p * 0.9, 3), 4) - 0.47));
  vec3 mb = mix(vec3(0.72, 0.66, 0.56), vec3(0.86, 0.82, 0.74), fbm(p * 3.0, 4));
  mb *= (1.0 - 0.20 * vein) * (0.90 + 0.20 * noise(p * 45.0));
  mb = mix(mb, mb * vec3(0.72, 0.62, 0.48), S(0.50, 0.80, fbm(p * vec3(2.4, 0.5, 2.4), 4)));
  if (m < 1.5) base = paving(p.xz);
  else if (m < 2.5) base = mb;
  else if (m < 3.5) {
    vec3 q = tat(p);
    float along = abs(p.x) > 9.5 ? p.z : q.z, down = abs(p.x) > 9.5 ? p.x : q.x;
    float ridge = abs(fract(along / 0.24) - 0.5) * 2.0;
    base = mix(vec3(0.38, 0.11, 0.045), vec3(0.66, 0.27, 0.11), hash2(floor(vec2(along / 0.24, down / 0.42))));
    base *= (0.55 + 0.75 * sqrt(ridge)) * (0.7 + 0.3 * S(0.0, 0.12, fract(down / 0.42)));
  } else if (m < 4.5) {
    vec3 q = tat(p);
    base = q.y > 3.9 ? mb * 0.95 : vec3(0.48, 0.10, 0.07) * (0.8 + 0.4 * fbm(p * 2.0, 4));
    if (q.y < 1.5) base = mb * 0.8;
    if (abs(q.x) < 0.74 && q.y < 3.55 && q.z < -1.72) {
      base = vec3(0.16, 0.09, 0.035) * (1.0 + 0.8 * step(0.06, abs(fract(q.y / 0.55) - 0.5)) * step(0.04, abs(q.x)));
    }
  } else if (m < 5.5) {
    vec3 r = reflect(normalize(p - eye), n);
    base = vec3(0.62, 0.40, 0.13) * (0.7 + 0.6 * fbm(p * 8.0, 3));
    float shine = pow(max(dot(r, sun), 0.0), 18.0);
    return base * (amb(r) * 1.1 + sun_color * (max(dot(n, sun), 0.0) * 0.45 + shine * 2.2)) + vec3(0.02);
  } else if (m < 6.5) {
    float bands = fbm(p * vec3(1.1, 6.0, 1.1), 4), pits = S(0.62, 0.75, noise(p * 17.0));
    vec3 q = aat(p);
    bool isa = p.z > -45.0;
    float along = isa ? q.x + q.z : atan(p.x - COL.x, p.z - COL.y) * 20.0;
    float course = floor((p.y - F) / 0.5);
    float u = fract(along / 1.1 + 0.5 * hash1(course));
    float joint = S(0.015, 0.05, min(fract((p.y - F) / 0.5) * 0.5, min(u, 1.0 - u) * 1.1));
    base = mix(vec3(0.50, 0.37, 0.22), vec3(0.76, 0.62, 0.42), bands + 0.3 * (hash2(vec2(course, floor(along / 1.1 + 0.5 * hash1(course)))) - 0.5));
    base *= (1.0 - 0.25 * pits) * mix(1.0, 0.72 + 0.28 * joint, n.y < 0.6 ? 1.0 : 0.0);
    if (isa) {
      base = mix(base, mb, 0.65);
      if (abs(q.x) < 2.75 && abs(q.y - 6.5) < 0.52 && q.z > 0.8) {
        base = mb * 0.9;
        base = mix(base, vec3(0.42, 0.24, 0.04), letters(vec2(q.x, (q.y - 5.98) / 0.34), 0.21));
      }
      if (q.z > 0.95 && q.y > 3.2 && q.y < 4.82 && abs(q.x) < 1.6) base *= 0.62 + 0.75 * fbm(q * 7.0, 3);
    }
  } else if (m < 7.5) {
    base = mix(vec3(0.016, 0.048, 0.018), vec3(0.085, 0.15, 0.040), noise(p * 7.0) * 0.7 + noise(p * 23.0) * 0.5 - 0.1);
    through = 0.3;
    n = normalize(n + 0.7 * (vec3(noise(p * 11.0), noise(p * 11.0 + 5.0), noise(p * 11.0 + 9.0)) - 0.5));
  } else if (m < 8.5) {
    base = vec3(0.46, 0.095, 0.055) * (0.75 + 0.45 * fbm(p * 1.4, 4));
    if (p.y - F < 1.15) base = vec3(0.16, 0.12, 0.09);
    vec2 w = vec2(abs(fract(p.z / 2.1) - 0.5) * 2.1, abs(p.y - F - 2.15));
    float frame = max(w.x - 0.62, w.y - 0.72);
    if (frame < 0.0) base = vec3(0.66, 0.40, 0.11);
    if (frame < -0.1) base = p.y - F - 1.95 > 0.7 * (fbm(vec3(p.z * 2.3, 1.0, 4.0), 4) - 0.45) ? mix(vec3(0.20, 0.34, 0.42), vec3(0.75, 0.60, 0.40), fbm(p * 3.0, 3)) : vec3(0.12, 0.19, 0.07) * (0.5 + 1.2 * fbm(p * 7.0, 3));
    if (abs(frame) < 0.035 || abs(p.y - F - 1.2) < 0.05 || abs(p.y - F - 3.1) < 0.04) base = vec3(0.72, 0.55, 0.24);
  } else if (m < 9.5) {
    base = vec3(0.56, 0.22, 0.09) * (0.75 + 0.5 * fbm(p * 14.0, 4));
    float y = p.y - F;
    base = mix(base, vec3(0.05, 0.03, 0.02), step(abs(y - 0.50), 0.018) + step(abs(y - 0.26), 0.012));
  } else if (m < 10.5) base = vec3(0.24, 0.13, 0.07) * (0.5 + fbm(p * vec3(9, 2, 9), 4));
  else if (m < 11.5) base = vec3(0.22, 0.13, 0.08) * (0.6 + 0.8 * fbm(p * 1.5, 3));
  else {
    base = mb;
    vec3 q = tat(p);
    bool front = abs(q.x) < 3.4 && q.z > 0.0 && q.z < 0.6;
    if (front) {
      if (abs(q.y - 5.19) < 0.14 && abs(q.x) < 2.9) base = mix(base * 0.9, vec3(0.40, 0.23, 0.04), letters(vec2(q.x, (q.y - 5.05) / 0.28), 0.22));
      if (abs(q.y - 5.40) < 0.04) base *= 0.45 + 0.55 * step(0.45, fract(q.x / 0.14));
    } else if (abs(p.y - F - 3.72) < 0.07) base = mix(base, vec3(0.48, 0.10, 0.07), 0.8);
  }
  base *= mix(1.0, 0.62, rain);
  if (snow > 0.0 && m > 1.5) {
    float cover = S(0.40, 0.80, n.y + 0.5 * (noise(p * 6.0) - 0.5));
    base = mix(base, vec3(0.82, 0.86, 0.93), snow * cover * 0.95);
  }
  float ao = clamp(0.2 + 3.0 * map(p + n * 0.1).x + 0.9 * map(p + n * 0.5).x, 0.0, 1.0);
  float wrap = max((dot(n, sun) + through) / (1.0 + through), 0.0);
  vec3 light = sun_color * wrap * shadow(p + n * (0.012 + 0.0008 * t), sun, 40.0);
  light += amb(n) * (0.25 + 0.75 * ao);
  return base * light;
}

vec3 shade(vec3 p, vec3 n, vec3 rd, float m, float t) {
  vec3 color = vec3(0);
  float gain = 0.0, far = t;
  int bounces = rain > 0.0 && m < 1.5 ? 2 : 1;
  for (int i = 0; i < bounces; ++i) {
    vec3 lit = plain(p, n, m, t);
    if (i > 0) { color += gain * fog(lit, t); break; }
    color = lit;
    if (bounces < 2) break;
    // พื้นขัดเงา เปียกแล้วสะท้อน
    float wet = rain * (0.35 + 0.65 * S(0.35, 0.6, fbm(vec3(p.xz * 0.8, 3.0), 4)));
    vec3 wobble = vec3(noise(p * 14.0) - 0.5, 0, noise(p * 14.0 + 7.0) - 0.5) * 0.05 + vec3(hash1(seed + 2.0) - 0.5, 0, hash1(seed + 3.0) - 0.5) * 0.05 * (1.1 - wet);
    vec3 r = reflect(rd, normalize(vec3(0, 1, 0) + wobble));
    r.y = abs(r.y) + 0.002;
    gain = wet * (0.12 + 0.95 * pow(1.0 - max(dot(-rd, n), 0.0), 5.0));
    vec2 hit = march(p + n * 0.01, r, 60.0);
    if (hit.x < 0.0) { color += gain * sky(r); break; }
    p += n * 0.01 + r * hit.x;
    n = normalize(vec3(-r.x, 0.25, -r.z));
    m = hit.y;
    t = hit.x;
  }
  return fog(color, far);
}
)";

}  // namespace

const SceneStyle& roman_scene() {
  static const SceneStyle style = {
      L"โรมัน", kShader,
      {Eigen::Vector3f(0.56f, 0.47f, 0.60f).normalized(), {4.6f, 3.55f, 2.35f}, Eigen::Vector3f(-0.75f, 0.40f, -0.60f).normalized(), {1.15f, 0.80f, 0.55f}, 0.70f},
      {.wind = 1, .rain = 1, .snow = 1, .lightning = 1, .foliage = true}, 0.88f};
  return style;
}

}  // namespace cloneface
