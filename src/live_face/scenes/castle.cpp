#include "live_face/scene_style.h"

namespace cloneface {
namespace {

constexpr char kShader[] = R"(
float entrance(vec3 ro, vec3 rd) { return 0.0; }
const float GX = -5.2;  // กึ่งกลางประตูป้อม
mat2 rot(float a) { return mat2(cos(a), -sin(a), sin(a), cos(a)); }
float ell(vec3 p, vec3 r) { float a = length(p / r), b = length(p / (r * r)); return a * (a - 1.0) / max(b, 1e-4); }
float rod(vec3 p, vec3 a, vec3 b, float r) { vec3 pa = p - a, ba = b - a; return length(pa - ba * clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0)) - r; }
float repeat(float x, float w) { return mod(x, w) - 0.5 * w; }

const vec3 FIRE[6] = vec3[](vec3(GX - 2.25, F + 2.25, -26.28), vec3(GX + 2.25, F + 2.25, -26.28), vec3(4.4, F + 2.5, -27.18),
    vec3(-14.18, F + 3.15, -9.0), vec3(14.18, F + 3.15, -9.0), vec3(3.7, F + 1.12, -7.6));

// กำแพงหลัง ป้อมประตูโค้ง ตะแกรงเหล็ก
vec2 curtain(vec3 p) {
  vec3 q = vec3(p.x, p.y - F, p.z + 28.0);
  float wall = box(q - vec3(0, 2.0, 0), vec3(16.0, 2.2, 0.6));
  wall = min(wall, max(box(vec3(repeat(q.x, 1.25), q.y - 4.5, q.z - 0.35), vec3(0.36, 0.32, 0.25)) - 0.02, abs(q.x) - 16.0));
  wall = min(wall, box(q - vec3(0, 3.95, 0.62), vec3(16.0, 0.10, 0.10)));
  vec3 g = q - vec3(GX, 0, 0.7);
  float house = box(g - vec3(0, 2.8, 0), vec3(3.1, 2.8, 0.8)) - 0.02;
  house = min(house, box(g - vec3(0, 5.5, 0.1), vec3(3.3, 0.18, 0.85)));
  house = min(house, max(box(vec3(repeat(g.x + 0.55, 1.1), g.y - 5.95, g.z - 0.65), vec3(0.32, 0.30, 0.22)) - 0.02, abs(g.x) - 3.3));
  float hole = min(max(abs(g.x) - 1.5, g.y - 2.4), length(g.xy - vec2(0, 2.4)) - 1.5);
  wall = max(min(wall, house), -max(hole, -0.45 - q.z));
  float bx = repeat(g.x, 0.42), bz = g.z - 0.40;
  float bars = min(length(vec2(bx, bz)) - 0.045, length(vec2(repeat(g.y - 1.0, 0.52), bz)) - 0.038);
  bars = max(bars, max(hole, 1.0 - g.y));
  bars = min(bars, max(length(vec2(bx, bz)) - 0.05 * clamp((g.y - 0.68) / 0.32, 0.0, 1.0), max(abs(g.y - 0.84) - 0.16, abs(g.x) - 1.45)));
  vec2 d = vec2(wall, 2);
  return add(d, bars * 0.9, 5);
}

// หอคอยกลม หลังคากรวย ธงปลายยอด
vec2 tower(vec3 q) {
  float r = length(q.xz);
  float body = max(r - 2.25 - 0.22 * max(1.0 - q.y, 0.0), q.y - 4.8) * 0.95;
  body = min(body, max(r - 2.55, abs(q.y - 4.65) - 0.22));
  float roof = max(dot(vec2(r - 2.75, q.y - 4.86), normalize(vec2(2.5, 2.75))), 4.86 - q.y);
  float pole = min(rod(q, vec3(0, 7.2, 0), vec3(0, 8.0, 0), 0.04), length(q - vec3(0, 7.3, 0)) - 0.13);
  float flag = max(abs(q.z - 0.09 * sin(q.x * 6.0)) - 0.02, max(abs(q.y - 7.75) - 0.24 * (1.0 - q.x / 1.4), max(-q.x, q.x - 1.3)));
  vec2 d = vec2(body, 2);
  d = add(d, roof, 6);
  d = add(d, pole, 5);
  return add(d, flag * 0.8, 7);
}

// กำแพงข้างสองฝั่ง มีค้ำยัน
float flank(vec3 p) {
  vec3 q = vec3(abs(p.x) - 15.0, p.y - F, p.z);
  float span = abs(q.z + 11.0) - 18.0;
  float wall = box(q - vec3(0, 2.0, -11.0), vec3(0.6, 2.1, 18.0));
  float cap = box(vec3(q.x + 0.35, q.y - 4.42, repeat(q.z, 1.25)), vec3(0.25, 0.32, 0.36)) - 0.02;
  float prop = box(vec3(q.x + 0.75, q.y - 1.3, repeat(q.z + 0.0, 6.0)), vec3(0.28 - 0.08 * clamp(q.y / 2.6, 0.0, 1.0), 1.35, 0.42)) - 0.02;
  return min(wall, max(min(cap, prop), span));
}

// แผงขายของมีผ้าใบลายทาง
vec2 stall(vec3 p) {
  vec3 q = vec3(abs(p.x) - 13.2, p.y - F, p.z + 9.0);
  float wood = box(vec3(q.x + 0.75, q.y - 1.1, abs(q.z) - 1.25), vec3(0.06, 1.1, 0.06));
  wood = min(wood, box(q - vec3(-0.3, 0.42, 0), vec3(0.42, 0.42, 1.2)) - 0.02);
  float cloth = max(abs(q.y - 2.3 - 0.3 * q.x) - 0.045, max(abs(q.x) - 0.95, abs(q.z) - 1.4));
  cloth = min(cloth, box(vec3(q.x + 0.95, q.y - 1.93, q.z), vec3(0.025, 0.10, 1.4)) - 0.01);
  float goods = max(length(vec3(q.x + 0.35, q.y - 0.95, repeat(q.z, 0.36))) - 0.14, abs(q.z) - 1.08);
  vec2 d = vec2(wood, 3);
  d = add(d, cloth * 0.85, 7);
  return add(d, goods, 4);
}

// หอใหญ่ด้านหลัง
vec2 keep(vec3 p) {
  vec3 q = p - vec3(9.0, F, -50.0);
  float body = box(q - vec3(0, 5.0, 0), vec3(3.6, 5.0, 3.0));
  body = min(body, max(box(vec3(repeat(q.x, 1.45), q.y - 10.3, q.z - 2.7), vec3(0.42, 0.40, 0.3)), abs(q.x) - 3.6));
  vec3 s = vec3(abs(q.x) - 3.7, q.y, q.z - 3.0);
  body = min(body, cylinder(s - vec3(0, 5.3, 0), 0.95, 5.3));
  float roof = max(dot(vec2(length(s.xz) - 1.2, s.y - 10.6), normalize(vec2(1.7, 1.2))), 10.6 - s.y);
  vec2 d = vec2(body, 2);
  return add(d, roof, 6);
}

float banner(vec3 q) {
  q.z -= 0.07 * sin(q.x * 4.0 + q.y * 3.0) * q.y * 0.5;
  float cloth = box(vec3(q.x, q.y + 1.05, q.z), vec3(0.52, 1.05, 0.015));
  return max(cloth, -1.68 - 0.8 * abs(q.x) - q.y) * 0.85;
}

vec2 props(vec3 p) {
  float y = p.y - F;
  // ถังไม้
  const vec4 CASK[3] = vec4[](vec4(-2.55, -3.1, 0.0, 1.0), vec4(-3.3, -2.45, 0.0, 0.85), vec4(-3.25, -3.85, 0.0, 1.1));
  float best = 1e9;
  vec4 c;
  for (int i = 0; i < 3; ++i) {
    float k = length(p.xz - CASK[i].xy);
    if (k < best) { best = k; c = CASK[i]; }
  }
  vec3 b = vec3(p.x - c.x, y, p.z - c.y) / c.w;
  float u = (b.y - 0.42) / 0.42;
  float cask = max(length(b.xz) - 0.25 - 0.07 * (1.0 - u * u), abs(b.y - 0.42) - 0.42);
  cask = max(cask, -cylinder(b - vec3(0, 0.88, 0), 0.22, 0.07)) * c.w * 0.9;
  vec2 d = vec2(cask, 3);
  // ลังไม้
  vec3 q = p - vec3(2.75, F + 0.36, -3.45);
  q.xz = rot(0.35) * q.xz;
  float crate = box(q, vec3(0.34)) - 0.015;
  q = p - vec3(3.55, F + 0.27, -3.0);
  q.xz = rot(-0.25) * q.xz;
  crate = min(crate, box(q, vec3(0.25)) - 0.015);
  q = p - vec3(2.85, F + 0.96, -3.5);
  q.xz = rot(-0.15) * q.xz;
  crate = min(crate, box(q, vec3(0.23)) - 0.015);
  d = add(d, crate, 9);
  vec3 k = p - vec3(2.15, F + 0.17, -2.95);
  float sack = ell(k, vec3(0.27, 0.22, 0.23)) + 0.018 * sin(k.x * 30.0) * sin(k.z * 27.0 + k.y * 9.0);
  float neck = max(length(k.xz - vec2(0.07, 0)) - 0.045 - 0.6 * abs(k.y - 0.25), abs(k.y - 0.25) - 0.08);
  return add(d, min(sack, neck) * 0.8, 4);
}

// บ่อน้ำมีหลังคา กองฟาง เกวียน
vec2 village(vec3 p) {
  vec3 q = p - vec3(6.4, F, -15.0);
  float ring = max(abs(length(q.xz) - 0.95) - 0.17, q.y - 0.85) - 0.02;
  vec3 s = vec3(abs(q.x) - 1.0, q.y, q.z);
  float wood = box(s - vec3(0, 1.2, 0), vec3(0.07, 1.2, 0.07));
  wood = min(wood, rod(q, vec3(-1.0, 1.75, 0), vec3(1.0, 1.75, 0), 0.07));
  float slope = dot(vec2(abs(q.z), q.y - 2.95), vec2(0.57, 0.82));
  float roof = max(max(slope, -slope - 0.09), max(abs(q.x) - 1.3, 2.2 - q.y));
  vec2 d = vec2(ring, 2);
  d = add(d, wood, 3);
  d = add(d, roof, 6);
  vec3 h = p - vec3(-7.6, F, -14.0);
  h.xz = rot(0.4) * h.xz;
  float hay = min(box(h - vec3(0, 0.36, 0), vec3(0.75, 0.33, 0.45)), box(h - vec3(1.0, 0.36, 0.45), vec3(0.33, 0.33, 0.6))) - 0.05;
  hay = min(hay, box(h - vec3(0.2, 1.05, 0), vec3(0.62, 0.30, 0.42)) - 0.05);
  d = add(d, hay, 4);
  vec3 w = p - vec3(-11.0, F, -19.0);
  w.xz = rot(-0.5) * w.xz;
  float cart = box(w - vec3(0, 0.85, 0), vec3(1.3, 0.08, 0.7));
  cart = min(cart, box(vec3(w.x, w.y - 1.15, abs(w.z) - 0.68), vec3(1.3, 0.22, 0.05)));
  vec3 wh = vec3(w.x, w.y - 0.55, abs(w.z) - 0.82);
  float rim = length(vec2(length(wh.xy) - 0.48, wh.z)) - 0.07;
  float a = repeat(atan(wh.y, wh.x), 0.7854);
  vec2 sp = length(wh.xy) * vec2(cos(a), sin(a));
  rim = min(rim, max(length(vec2(sp.y, wh.z)) - 0.035, length(wh.xy) - 0.48));
  cart = min(cart, min(rim, rod(vec3(w.x, w.y, abs(w.z) - 0.4), vec3(1.3, 0.85, 0), vec3(2.6, 0.25, 0), 0.05)));
  return add(d, cart, 3);
}

vec2 map(vec3 p) {
  float y = p.y - F;
  vec2 d = vec2(y, 1);
  if (p.z < -24.0) {
    vec2 h = curtain(p);
    d = add(d, h.x, h.y);
    h = tower(vec3(abs(p.x) - 11.0, y, p.z + 28.7));
    d = add(d, h.x, h.y);
    const vec3 HANG[4] = vec3[](vec3(GX - 2.25, 5.15, -26.4), vec3(GX + 2.25, 5.15, -26.4), vec3(2.5, 3.85, -27.2), vec3(6.4, 3.85, -27.2));
    vec3 at = HANG[p.x < GX ? 0 : p.x < GX * 0.3 ? 1 : p.x < 4.4 ? 2 : 3];
    vec3 q = vec3(p.x - at.x, y - at.y, p.z - at.z);
    d = add(d, banner(q), 7);
    d = add(d, rod(q, vec3(-0.65, 0.02, 0), vec3(0.65, 0.02, 0), 0.035), 5);
    if (p.z < -40.0) {
      h = keep(p);
      d = add(d, h.x, h.y);
    } else d = add(d, p.z + 45.5, 2);
  } else d = add(d, p.z + 25.6, 2);

  if (abs(p.x) > 11.6) {
    d = add(d, flank(p), 2);
    vec3 q = vec3(p.z - (p.z > -9.0 ? -3.0 : -15.0), y - 3.9, 14.3 - abs(p.x));
    d = add(d, banner(q), 7);
    vec2 h = stall(p);
    d = add(d, h.x, h.y);
  } else d = add(d, 12.0 - abs(p.x), 2);

  if (length(p.xz - vec2(0, -3.3)) < 5.0) {
    vec2 h = props(p);
    d = add(d, h.x, h.y);
  } else d = add(d, max(length(p.xz - vec2(0, -3.3)) - 4.5, y - 1.3), 3);
  if (p.z < -8.0 && p.z > -24.0) {
    vec2 h = village(p);
    d = add(d, h.x, h.y);
  } else d = add(d, max(max(p.z + 11.0, -23.0 - p.z), y - 3.2), 3);

  // คบไฟและกระถางไฟ
  float best = 1e9;
  int which = 0;
  for (int i = 0; i < 6; ++i) {
    float k = dot(p - FIRE[i], p - FIRE[i]);
    if (k < best) { best = k; which = i; }
  }
  vec3 f = p - FIRE[which];
  if (best > 2.6) d = add(d, sqrt(best) - 1.4, 5);
  else {
    float size = which == 5 ? 1.45 : 1.0;
    float tongue = length(f.xz * (1.0 + 2.2 * max(f.y - 0.16 * size, 0.0) / size) + 0.05 * vec2(sin(f.y * 17.0), cos(f.y * 13.0))) - 0.10 * size;
    float flame = max(tongue, abs(f.y - 0.21 * size) - 0.19 * size) + 0.07 * (noise(f * 17.0) - 0.5);
    d = add(d, flame * 0.55, 8);
    float iron = min(rod(f, vec3(0, -0.45, 0), vec3(0, 0, 0), 0.035), cylinder(f, 0.11 * size, 0.04));
    if (which == 5) {
      iron = max(length(f - vec3(0, 0.08, 0)) - 0.29, f.y - 0.01);
      vec3 l = vec3(abs(f.x), f.y, abs(f.z));
      iron = min(iron, rod(l, vec3(0.13, -0.12, 0.13), vec3(0.28, -1.12, 0.28), 0.028));
    }
    d = add(d, iron * 0.9, 5);
  }
  return d;
}

vec3 haze() { return mix(vec3(0.62, 0.66, 0.78), mix(vec3(0.40, 0.44, 0.52), vec3(0.78, 0.81, 0.88), snow) * mix(1.0, 0.72, rain), min(gloom * 1.2, 1.0)); }
vec3 ambient_of(vec3 n) { return mix(vec3(0.34, 0.27, 0.22), mix(vec3(0.42, 0.55, 0.92), haze() * 1.1, gloom), n.y * 0.5 + 0.5); }
vec3 fog(vec3 color, float t) { return mix(haze(), color, exp(-(0.0032 + 0.014 * max(rain, snow)) * t)); }

vec3 sky(vec3 rd) {
  float up = max(rd.y, 0.0), s = max(dot(rd, sun), 0.0);
  vec3 color = mix(vec3(1.02, 0.84, 0.70), mix(vec3(0.42, 0.62, 0.96), vec3(0.10, 0.25, 0.64), smoothstep(0.15, 0.65, up)), smoothstep(0.0, 0.20, up)) * 1.1;
  color += vec3(1.0, 0.65, 0.32) * (0.22 * pow(s, 4.0) + 0.9 * pow(s, 80.0));
  if (rd.y > 0.01) {
    vec3 q = vec3(rd.xz / (rd.y + 0.12) * vec2(0.9, 1.2), 5.0);
    float thick = fbm(q + 0.8 * fbm(q * 2.1, 4), 6);
    color = mix(color, mix(vec3(1.75, 1.45, 1.20), vec3(0.62, 0.58, 0.74), smoothstep(0.55, 0.80, thick)), smoothstep(0.49, 0.70, thick) * smoothstep(0.03, 0.14, rd.y));
    if (gloom > 0.0) {
      vec3 cloud = haze() * mix(1.45, 0.38, smoothstep(0.30, 0.68, thick));
      color = mix(color, mix(haze(), cloud, smoothstep(0.02, 0.22, rd.y)), smoothstep(0.0, 0.7, gloom));
    }
  }
  if (rd.y < 0.0) return fog(vec3(0.20, 0.16, 0.12), (F - eye.y) / rd.y);
  // ภูเขาสองชั้น ยอดมีหิมะ ตีนเขาเป็นป่า
  float a = atan(rd.x, -rd.z);
  for (int i = 0; i < 2; ++i) {
    float k = float(i);
    vec3 at = vec3(sin(a) * (3.0 + 2.5 * k), cos(a) * (3.0 + 2.5 * k), 2.0 + 11.0 * k);
    float ridge = fbm(at, 6);
    float h = (i == 0 ? 0.44 : 0.30) * ridge - (i == 0 ? 0.040 : 0.052);
    if (rd.y < h) {
      vec3 detail = vec3(a * 30.0, rd.y * 75.0, k);
      float crag = fbm(detail + 2.0 * fbm(detail * 0.5, 3), 4);
      vec3 land = mix(vec3(0.20, 0.23, 0.31), vec3(0.62, 0.50, 0.44), smoothstep(0.42, 0.62, crag + 0.5 * (noise(at * 6.0) - 0.5)));
      if (i == 0) land = mix(land, vec3(1.25, 1.15, 1.10) * (0.75 + 0.5 * crag), smoothstep(-0.01, 0.01, rd.y - h + 0.045 * crag + 0.012 * snow));
      else land = mix(vec3(0.07, 0.12, 0.08), vec3(0.17, 0.22, 0.11), crag) + 0.6 * snow * smoothstep(0.45, 0.65, crag);
      color = mix(haze(), land * mix(1.0, 0.6, gloom), (0.55 + 0.25 * k) * (1.0 - 0.55 * max(rain, snow)));
    }
  }
  return color;
}

// หินก้อนสี่เหลี่ยมเหลื่อมกัน คืน (ร่องปูน, สุ่มประจำก้อน)
vec2 masonry(vec2 uv) {
  float row = floor(uv.y / 0.34);
  float x = uv.x / (0.62 + 0.2 * hash1(row * 3.1)) + hash1(row) * 7.0;
  vec2 f = vec2(fract(x) * 0.68, fract(uv.y / 0.34) * 0.34);
  float edge = min(min(f.x, 0.68 - f.x), min(f.y, 0.34 - f.y));
  return vec2(edge, hash2(vec2(floor(x), row)));
}

)"
R"(vec3 shade(vec3 p, vec3 n, vec3 rd, float m, float t) {
  vec3 ro = p - rd * t, base, emit = vec3(0);
  float grain = fbm(p * 3.0, 4), pit = noise(p * 28.0), y = p.y - F;
  float crevice = 0.0;
  if (m < 1.5) {
    // หินกรวดปูพื้น
    vec2 c = p.xz * 4.2, id = floor(c), f = fract(c), best = vec2(8), to = vec2(0), pick = id;
    for (int j = -1; j <= 1; ++j)
      for (int i = -1; i <= 1; ++i) {
        vec2 o = vec2(i, j), r = o + 0.15 + 0.7 * vec2(hash2(id + o), hash2(id + o + 17.0)) - f;
        float k = dot(r, r);
        if (k < best.x) { best = vec2(k, best.x); to = r; pick = id + o; }
        else if (k < best.y) best.y = k;
      }
    float edge = sqrt(best.y) - sqrt(best.x);
    float stone = smoothstep(0.04, 0.20, edge);
    float tone = hash2(pick + 3.0);
    base = mix(vec3(0.20, 0.17, 0.145), vec3(0.42, 0.34, 0.26), tone) * (0.75 + 0.45 * grain + 0.2 * pit);
    if (tone > 0.82) base *= vec3(1.15, 0.90, 0.78);
    vec3 dirt = mix(vec3(0.11, 0.085, 0.06), vec3(0.10, 0.13, 0.04), smoothstep(0.45, 0.65, noise(vec3(p.xz * 0.9, 4.0))));
    base = mix(dirt, base, stone);
    crevice = 1.0 - stone;
    n = normalize(n + vec3(-to.x, 0, -to.y) * 0.9 * (1.0 - smoothstep(10.0, 30.0, t)) * smoothstep(0.0, 0.1, edge));
    base *= 0.82 + 0.36 * fbm(vec3(p.xz * 0.35, 1.0), 4);
  } else if (m < 2.5) {
    vec2 uv = abs(n.x) > abs(n.z) ? vec2(p.z, y) : vec2(p.x, y);
    float round_ = 0.0;
    vec2 post = vec2(abs(p.x) - 11.0, p.z + 28.7);
    if (dot(post, post) < 8.0 && p.z < -24.0) uv = vec2(atan(post.x, post.y) * 2.3, y);
    vec2 s = masonry(uv);
    base = mix(vec3(0.36, 0.30, 0.24), vec3(0.60, 0.50, 0.37), s.y) * (0.72 + 0.5 * grain + 0.14 * pit);
    base = mix(vec3(0.22, 0.18, 0.14), base, smoothstep(0.008, 0.035, s.x + 0.02 * (noise(p * 8.0) - 0.5)));
    n = normalize(n + (vec3(noise(p * 9.0), noise(p * 9.0 + 5.0), noise(p * 9.0 + 9.0)) - 0.5) * 0.35);
    base *= mix(0.60, 1.0, smoothstep(0.0, 1.4, y + 0.9 * noise(p * 1.7) - 0.45));
    base *= 1.0 - 0.30 * smoothstep(0.48, 0.76, fbm(vec3(uv.x * 1.6, uv.y * 0.22, 3.0), 4));
    // ซุ้มประตูและประตูไม้
    vec2 g = vec2(p.x - GX, y - 2.4);
    float arc = g.y > 0.0 ? length(g) : abs(g.x);
    if (p.z > -26.7 && p.z < -26.0 && arc > 1.5 && arc < 1.98) {
      float seg = g.y > 0.0 ? atan(g.y, g.x) * 5.0 : y * 2.8;
      base = vec3(0.66, 0.56, 0.42) * (0.7 + 0.5 * grain) * (0.45 + 0.55 * step(0.07, fract(seg)));
    }
    if (arc < 1.55 && p.z < -26.7 && p.z > -29.0) {
      base *= 0.10;
      emit = vec3(0.55, 0.22, 0.05) * smoothstep(1.8, 0.0, length(vec2(g.x + 0.4, y - 0.9))) * step(p.z, -28.3);
    }
    vec2 dr = vec2(p.z + 9.0, y - 1.7);
    dr.x = abs(dr.x) - 3.2;
    float door = dr.y > 0.0 ? length(dr) : abs(dr.x);
    if (abs(p.x) > 14.0 && abs(n.x) > 0.7 && door < 1.15) {
      if (door < 0.9) base = y > 0.6 && y < 2.3 && abs(fract(y * 1.3) - 0.5) < 0.07 ? vec3(0.05, 0.045, 0.04) : mix(vec3(0.14, 0.07, 0.03), vec3(0.30, 0.17, 0.08), noise(vec3(p.z * 14.0, p.y * 1.5, 0.0))) * (0.4 + 0.6 * step(0.08, fract(p.z * 4.0)));
      else base = vec3(0.62, 0.52, 0.40) * (0.7 + 0.5 * grain);
    }
    // ช่องยิงธนูและหน้าต่าง
    if (p.z < -24.0 && dot(post, post) < 8.0 && abs(fract(atan(post.x, post.y) * 1.6 + 0.3) - 0.5) < 0.04 && abs(y - 2.9) < 0.45) base *= 0.08;
    if (p.z < -45.0) {
      vec2 w = vec2(repeat(p.x - 9.0, 2.2), repeat(y - 1.2, 2.8));
      if (abs(p.x - 9.0) < 3.0 && y > 3.0 && y < 9.0 && abs(w.x) < 0.24 && (w.y > 0.0 ? length(w - vec2(0)) < 0.24 : w.y > -0.6)) base *= 0.12;
    }
    // เถาไอวี่
    float spread = fbm(vec3(p.x * 0.42, p.y * 0.30, p.z * 0.42) + 11.0, 5) + 0.16 * smoothstep(3.0, 0.0, y) - 0.66;
    float leaf = noise(p * 11.0), fine = noise(p * 23.0);
    float ivy = smoothstep(0.0, 0.03, spread + 0.22 * (leaf - 0.5) + 0.10 * (fine - 0.5));
    if (ivy > 0.0 && arc > 2.0) {
      base = mix(base, mix(vec3(0.025, 0.07, 0.012), vec3(0.17, 0.28, 0.045), smoothstep(0.3, 0.75, leaf * 0.6 + fine * 0.5)), ivy);
      n = normalize(n + (vec3(fine, leaf, noise(p * 17.0)) - 0.5) * 1.6 * ivy);
    }
  } else if (m < 3.5 || m > 8.5) {
    vec3 q = m > 8.5 ? p - vec3(2.75, F + 0.36, -3.45) : p;
    float streak = noise(vec3(q.x * 2.0, q.y * 24.0, q.z * 2.0));
    base = mix(vec3(0.16, 0.085, 0.032), vec3(0.42, 0.26, 0.12), grain * 0.6 + streak * 0.5);
    if (m > 8.5) {
      // โครงลังและแผ่นกระดาน
      vec3 c = q;
      float half_ = 0.34;
      if (p.y - F > 0.73) { c = p - vec3(2.85, F + 0.96, -3.5); c.xz = rot(-0.15) * c.xz; half_ = 0.23; }
      else if (p.x > 3.18) { c = p - vec3(3.55, F + 0.27, -3.0); c.xz = rot(-0.25) * c.xz; half_ = 0.25; }
      else c.xz = rot(0.35) * c.xz;
      vec3 e = step(vec3(half_ - 0.065), abs(c));
      if (e.x + e.y + e.z > 1.5) base *= 1.35;
      else base *= 0.45 + 0.55 * step(0.07, fract(c.y / half_ * 2.0));
      vec2 face = abs(n.y) > 0.7 ? c.xz : abs(n.x) > abs(n.z) ? c.zy : c.xy;
      if (e.x + e.y + e.z < 1.5 && abs(face.x - face.y) < 0.045) base *= 1.5;
    } else if (length(p.xz - vec2(-3.0, -3.1)) < 1.3) {
      vec2 mid = p.z > -2.8 ? vec2(-3.3, -2.45) : p.z < -3.5 && p.x < -2.9 ? vec2(-3.25, -3.85) : vec2(-2.55, -3.1);
      base *= 0.55 + 0.45 * step(0.07, fract(atan(p.x - mid.x, p.z - mid.y) * 2.6));
      if (abs(y - 0.16) < 0.035 || abs(y - 0.70) < 0.035) base = vec3(0.07, 0.065, 0.06) + 0.05 * pit;
    }
  } else if (m < 4.5) {
    base = mix(vec3(0.42, 0.27, 0.07), vec3(0.85, 0.63, 0.24), noise(vec3(p.x * 30.0, p.y * 90.0, p.z * 12.0)) * 0.6 + grain * 0.5);
    if (p.z > -5.0) base = vec3(0.40, 0.31, 0.19) * (0.65 + 0.4 * grain + 0.4 * pit);
    else if (abs(fract(p.x * 1.6) - 0.5) < 0.04) base *= 0.45;
  } else if (m < 5.5) {
    base = vec3(0.055, 0.05, 0.047) * (0.7 + 0.8 * pit);
  } else if (m < 6.5) {
    // กระเบื้องหลังคาเรียงเกล็ด
    float row = floor(p.y * 4.5);
    float a = atan(p.x - (p.x > 0.0 ? 11.0 : -11.0), p.z + 28.7) * 11.0 + 0.5 * mod(row, 2.0);
    if (p.z > -20.0) a = p.x * 5.0 + 0.5 * mod(row, 2.0);
    float tone = hash2(vec2(floor(a), row));
    base = mix(vec3(0.045, 0.085, 0.17), vec3(0.14, 0.22, 0.36), tone) * (0.75 + 0.5 * grain);
    base *= 0.55 + 0.45 * smoothstep(0.0, 0.3, fract(p.y * 4.5)) * step(0.06, fract(a));
  } else if (m < 7.5) {
    bool blue = fract(p.x * 0.13 + p.z * 0.05 + 0.2) > 0.5;
    base = (blue ? vec3(0.03, 0.09, 0.36) : vec3(0.46, 0.028, 0.022)) * (0.8 + 0.35 * noise(p * 40.0));
    vec2 e = abs(n.x) > 0.6 ? vec2(p.z - (p.z > -9.0 ? -3.0 : -15.0), y - 3.0) : vec2(p.x, y - 2.95);
    if (abs(n.x) <= 0.6) e = p.z > -26.9 ? vec2(p.x - GX - (p.x > GX ? 2.25 : -2.25), y - 4.25) : vec2(p.x - (p.x > 4.4 ? 6.4 : 2.5), y - 2.95);
    float diamond = abs(e.x) * 1.3 + abs(e.y);
    float cross_ = min(max(abs(e.x) - 0.07, abs(e.y) - 0.30), max(abs(e.x) - 0.23, abs(e.y - 0.07) - 0.07));
    if ((diamond < 0.56 && diamond > 0.48) || cross_ < 0.0 || (abs(e.x) > 0.43 && abs(e.x) < 0.50)) base = vec3(0.78, 0.52, 0.11);
    if (y > 6.0) base = vec3(0.55, 0.03, 0.02);
    if (abs(p.x) > 12.0 && y < 2.8 && abs(p.z + 9.0) < 1.45) base = fract(p.z * 1.9) > 0.5 ? vec3(0.42, 0.03, 0.02) : vec3(0.74, 0.64, 0.44);
  } else {
    float core = smoothstep(0.55, 1.0, abs(dot(n, rd)) + 0.6 * (noise(p * 23.0) - 0.5));
    vec3 flame = mix(vec3(3.2, 0.50, 0.03), vec3(8.0, 3.6, 0.6), core);
    return fog(flame * (1.0 - 0.4 * rain), t);
  }
  base *= mix(1.0, 0.58, rain);
  if (snow > 0.0) {
    float cover = smoothstep(0.35, 0.80, n.y + 0.45 * (noise(p * 6.0) - 0.5));
    if (m < 1.5) {
      cover = smoothstep(0.42, 0.68, fbm(vec3(p.xz * 1.3, 4.0), 5) + 0.22 * crevice + 0.12 * (noise(p * 13.0) - 0.5));
      n = normalize(mix(n, vec3(0, 1, 0), 0.7 * cover * snow));
    }
    base = mix(base, vec3(0.80, 0.85, 0.94), snow * cover * 0.93);
  }
  float ao = clamp(0.2 + 3.0 * map(p + n * 0.1).x + 0.9 * map(p + n * 0.5).x, 0.0, 1.0);
  vec3 light = sun_color * max(dot(n, sun), 0.0) * shadow(p + n * (0.015 + 0.001 * t), sun, 40.0);
  light += ambient_of(n) * (0.25 + 0.75 * ao);
  // แสงคบไฟ และแสงเรืองรอบเปลว
  vec3 glow = vec3(0);
  for (int i = 0; i < 6; ++i) {
    vec3 c = FIRE[i] + vec3(0, 0.22, 0), l = c - p;
    float d2 = dot(l, l);
    light += vec3(3.4, 1.35, 0.35) * max(dot(n, l) / sqrt(d2), 0.0) / (1.0 + 2.2 * d2);
    vec3 near = ro + rd * clamp(dot(c - ro, rd), 0.0, t) - c;
    glow += vec3(0.75, 0.28, 0.05) * exp(-dot(near, near) * 9.0);
  }
  vec3 color = base * light + emit;
  if (rain > 0.0 && m < 1.5) {
    float wet = rain * smoothstep(0.30, 0.65, fbm(vec3(p.xz * 0.8, 3.0), 4) + 0.2 * crevice);
    vec3 r = reflect(rd, normalize(vec3(0, 1, 0) + 0.06 * vec3(noise(p * 8.0) - 0.5, 0, noise(p * 8.0 + 7.0) - 0.5) + n * 0.03));
    r.y = abs(r.y) + 0.002;
    vec2 hit = march(p + vec3(0, 0.02, 0), r, 50.0);
    vec3 seen = sky(r);
    if (hit.x > 0.0) {
      seen = fog(vec3(0.34, 0.28, 0.21) * (ambient_of(vec3(0, 1, 0)) + 0.4 * sun_color * max(sun.y, 0.0)), hit.x);
      if (hit.y > 7.5 && hit.y < 8.5) seen = vec3(8.0, 3.0, 0.4);
    }
    color = mix(color, color * 0.55 + seen * (0.17 + 0.95 * pow(1.0 - max(-rd.y, 0.0), 5.0)), wet);
  }
  return fog(color, t) + glow * (1.0 - 0.3 * rain);
}
)";

}  // namespace

const SceneStyle& castle_scene() {
  static const SceneStyle style = {
      L"ปราสาทยุคกลาง", kShader,
      {Eigen::Vector3f(0.60f, 0.46f, 0.62f).normalized(), {4.4f, 3.25f, 2.15f}, Eigen::Vector3f(-0.75f, 0.40f, -0.60f).normalized(), {0.75f, 0.85f, 1.2f}, 0.74f},
      {.wind = 1, .rain = 1, .snow = 1, .lightning = 1, .foliage = true}, 0.84f};
  return style;
}

}  // namespace cloneface
