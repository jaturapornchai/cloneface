#include "live_face/scene_style.h"

namespace cloneface {
namespace {

constexpr char kShader[] = R"(
float entrance(vec3 ro, vec3 rd) { return 0.0; }
const vec3 SPHINX = vec3(-6.4, F - 0.06, -18.2);
const vec2 FWD = vec2(0.80, 0.60), POOL = vec2(9.5, -7.5);
mat2 rot(float a) { return mat2(cos(a), -sin(a), sin(a), cos(a)); }
float ell(vec3 p, vec3 r) { float a = length(p / r), b = length(p / (r * r)); return a * (a - 1.0) / max(b, 1e-4); }
float rod(vec3 p, vec3 a, vec3 b, float r) { vec3 pa = p - a, ba = b - a; return length(pa - ba * clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0)) - r; }
float smin(float a, float b, float k) { float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0); return mix(b, a, h) - k * h * (1.0 - h); }

// ลานหินทรายใต้เท้า ขอบแหว่ง
float court(vec2 p) {
  vec2 q = abs(p - vec2(0, -0.9)) - vec2(3.0, 3.9);
  vec2 cell = floor(p / 0.95);
  return max(q.x, q.y) + 0.55 * step(0.55, hash2(cell)) * step(-0.8, max(q.x, q.y));
}

float ground(vec2 p) {
  float r = length(p);
  float a = smoothstep(9.0, 26.0, r) * smoothstep(78.0, 55.0, r) * (0.30 + 0.70 * smoothstep(9.0, 24.0, abs(p.x))) * smoothstep(4.5, 9.0, length(p - SPHINX.xz));
  vec2 q = p * 0.085 + 1.7 * vec2(noise(vec3(p * 0.045, 1.0)), noise(vec3(p * 0.045, 7.0)));
  float ridge = 1.0 - abs(noise(vec3(q, 3.0)) * 2.0 - 1.0);
  return F - 0.035 + a * (2.7 * ridge * ridge - 0.55) + 0.03 * smoothstep(3.0, 6.0, r) * noise(vec3(p * 0.8, 2.0)) - 0.32 * smoothstep(3.1, 2.1, length(p - POOL));
}

// พีระมิดชั้นหิน ยอดยังหุ้มหินปูนขาว
vec2 pyramid(vec3 p, vec2 at, float b, float h, float turn) {
  vec3 q = p - vec3(at.x, F - 1.0, at.y);
  q.xz = rot(turn) * q.xz;
  float w = max(abs(q.x), abs(q.z));
  float face = dot(vec2(w - b, q.y), normalize(vec2(h, b)));
  bool cap = q.y > h * (0.80 + 0.025 * sin(q.x * 2.3 + q.z * 3.1) + 0.012 * sin(q.x * 9.0 - q.z * 7.0));
  float s = fract(q.y / 0.62);
  float steps = cap ? -0.04 : 0.30 * (min(s / 0.84, (1.0 - s) / 0.16) - 0.5);
  return vec2(max(face - steps, -q.y) * 0.45, cap ? 4.0 : 3.0);
}

vec3 sphinx_at(vec3 p) {
  vec3 q = p - SPHINX;
  return vec3(dot(q.xz, FWD), q.y, dot(q.xz, vec2(-FWD.y, FWD.x))) / 1.12;
}
const vec3 HEAD = vec3(1.12, 3.22, 0.0);
vec2 sphinx(vec3 q) {
  vec3 s = vec3(q.x, q.y, abs(q.z)), h = q - HEAD;
  float plinth = box(q - vec3(0.15, 0.2, 0), vec3(4.0, 0.2, 1.45)) - 0.03;
  // ลำตัวสิงโตหมอบ
  float body = rod(q, vec3(-2.3, 1.05, 0), vec3(0.1, 1.2, 0), 0.68);
  body = smin(body, ell(q - vec3(-2.3, 1.12, 0), vec3(1.15, 0.92, 0.95)), 0.3);
  body = smin(body, ell(q - vec3(0.45, 1.50, 0), vec3(0.82, 1.15, 0.80)), 0.35);
  body = smin(body, ell(s - vec3(-2.15, 0.92, 0.76), vec3(0.86, 0.68, 0.34)), 0.1);
  body = min(body, rod(s, vec3(-2.3, 0.58, 1.0), vec3(-0.85, 0.55, 1.04), 0.18));
  body = smin(body, rod(s, vec3(0.5, 0.70, 0.60), vec3(3.3, 0.64, 0.60), 0.24), 0.14);
  body = min(body, rod(vec3(s.x, s.y, abs(s.z - 0.60) - 0.09), vec3(3.2, 0.58, 0), vec3(3.55, 0.54, 0), 0.11));
  body = min(body, rod(q, vec3(-3.3, 0.9, 0.3), vec3(-2.4, 0.55, 1.2), 0.08));
  body = smin(body, rod(q, vec3(0.6, 2.0, 0), vec3(0.98, 2.8, 0), 0.34), 0.2);
  // หน้าคน
  float face = ell(h, vec3(0.50, 0.62, 0.45));
  face = smin(face, rod(h, vec3(0.47, 0.10, 0), vec3(0.57, -0.13, 0), 0.055), 0.05);
  face = smin(face, ell(h - vec3(0.45, -0.28, 0), vec3(0.08, 0.055, 0.15)), 0.04);
  face = smin(face, rod(vec3(h.x, h.y, abs(h.z)), vec3(0.46, 0.17, 0.04), vec3(0.40, 0.19, 0.30), 0.045), 0.04);
  face = min(face, ell(vec3(h.x - 0.05, h.y + 0.02, abs(h.z) - 0.47), vec3(0.09, 0.19, 0.07)));
  face = min(face, rod(h, vec3(0.34, -0.55, 0), vec3(0.47, -1.02, 0), 0.095));
  // ผ้าเนเมส
  float wide = mix(0.98, 0.60, smoothstep(-0.75, 0.30, h.y));
  float nemes = max(ell(h - vec3(-0.14, -0.08, 0), vec3(0.62, 0.84, 1.10)), max(abs(h.z) - wide, -h.y - 0.80));
  nemes = max(nemes, -box(h - vec3(0.56, -0.40, 0), vec3(0.42, 0.74, 0.44)));
  nemes = min(nemes, box(vec3(q.x - 1.34 + 0.16 * (q.y - 2.3), q.y - 2.28, s.z - 0.47), vec3(0.06, 0.46, 0.15)) - 0.025);
  nemes = min(nemes, rod(q, vec3(0.2, 2.1, 0), vec3(0.6, 2.9, 0), 0.17));
  nemes = min(nemes, rod(h, vec3(0.40, 0.42, 0), vec3(0.54, 0.66, 0), 0.06));
  vec2 d = vec2(min(plinth, body), 5);
  d = add(d, face, 5);
  return add(d, nemes, 6);
}

float obelisk(vec3 q) {
  float base = min(box(q - vec3(0, 0.25, 0), vec3(0.72, 0.25, 0.72)), box(q - vec3(0, 0.62, 0), vec3(0.54, 0.13, 0.54))) - 0.02;
  float y = q.y - 0.74, w = max(abs(q.x), abs(q.z));
  float shaft = max(w - (0.40 - 0.030 * y), max(-y, y - 3.55));
  float tip = max(dot(vec2(w - 0.293, y - 3.55), normalize(vec2(0.46, 0.293))), 3.55 - y);
  return min(base, min(shaft, tip));
}
vec3 obelisk_at(vec3 p) {
  vec3 q = p - (p.x > -1.5 ? vec3(6.0, F - 0.06, -14.6) : vec3(-10.5, F - 0.1, -4.5));
  q.xz = rot(0.42) * q.xz;
  return q;
}

// ต้นปาล์ม: ลำต้นโค้งเป็นข้อ ใบสองชั้น
vec2 palm(vec3 q, float h, float bend) {
  float t = clamp(q.y / h, 0.0, 1.0);
  float trunk = max(length(q.xz - vec2(bend * t * t, 0)) - (0.19 - 0.08 * t + 0.035 * fract(q.y * 4.5)), max(q.y - h, -q.y)) * 0.7;
  vec3 c = q - vec3(bend, h, 0);
  float leaves = length(c) - 2.5, dry = 1e9, dates = 1e9;
  if (leaves < 0.2) {
    leaves = length(c - vec3(0, -0.12, 0)) - 0.24;
    dates = (length((c - vec3(0.02, -0.38, 0.20)) * vec3(1.3, 0.8, 1.3)) - 0.19 + 0.05 * noise(c * 16.0)) * 0.6;
    float a = atan(c.z, c.x), r = length(c.xz);
    const float SECTOR = 6.28318 / 7.0;
    for (int k = 0; k < 3; ++k) {
      float turn = mod(a - 0.37 * float(k) * SECTOR + h, SECTOR) - 0.5 * SECTOR;
      float u = r * cos(turn), v = r * sin(turn);
      vec3 form = k == 0 ? vec3(1.05, 0.42, 2.25) : k == 1 ? vec3(0.34, 0.38, 2.35) : vec3(-0.45, 0.30, 1.55);
      float spine = form.x * u - form.y * u * u;
      float fringe = 0.40 + 0.60 * abs(fract((u - abs(v)) * 8.0) * 2.0 - 1.0);
      float width = 0.36 * sqrt(max(sin(3.14159 * clamp(u / form.z, 0.0, 1.0)), 0.0)) * fringe;
      float leaf = max(abs(c.y - spine + 0.55 * abs(v)) - 0.018, max(abs(v) - width, max(u - form.z, -u))) * 0.40;
      if (k < 2) leaves = min(leaves, leaf);
      else dry = leaf;
    }
  }
  vec2 d = vec2(trunk, 7);
  d = add(d, leaves, 8);
  d = add(d, dry, 13);
  return add(d, dates, 11);
}

// ประตูวิหารทรงสอบ
float pylon(vec3 q) {
  float lean = 0.085 * q.y, tower = abs(q.z) - 3.4;
  float body = max(max(abs(q.x) - 1.1 + lean, abs(tower) - 2.1 + lean), max(q.y - 5.4, -q.y));
  body = min(body, box(vec3(q.x, q.y - 5.6, tower), vec3(0.85, 0.2, 1.85)) - 0.03);
  body = min(body, max(max(abs(q.x) - 0.6, abs(q.z) - 1.5), abs(q.y - 3.9) - 0.45));
  body = min(body, box(vec3(q.x, q.y - 4.45, q.z), vec3(0.75, 0.10, 1.5)) - 0.04);
  float gate = box(q - vec3(0, 1.4, 0), vec3(2.0, 1.7, 0.85));
  return max(body, -gate);
}

vec2 map(vec3 p) {
  float r = length(p.xz), y = p.y - F;
  float high = y - 3.2;
  vec2 d = vec2(high > 0.3 ? high : (p.y - ground(p.xz)) * 0.62, 1);
  if (r < 7.0) d = add(d, max(court(p.xz), max(y, -y - 0.2)), 2);
  if (length(p.xz - POOL) < 3.4) d = add(d, max(y + 0.075, length(p.xz - POOL) - 3.3), 9);

  if (p.z < -40.0) {
    vec2 h = pyramid(p, vec2(12.0, -76.0), 12.0, 15.8, 0.62);
    d = add(d, h.x, h.y);
    h = pyramid(p, vec2(-8.5, -72.0), 11.0, 14.8, 0.55);
    d = add(d, h.x, h.y);
    h = pyramid(p, vec2(13.8, -55.0), 5.4, 7.4, 0.70);
    d = add(d, h.x, h.y);
  } else d = add(d, p.z + 40.5, 3);

  vec3 q = sphinx_at(p);
  float bound = box(q - vec3(0.1, 2.0, 0), vec3(4.3, 2.2, 1.6));
  if (bound < 0.3) { vec2 h = sphinx(q); d = add(d, h.x * 1.12, h.y); }
  else d = add(d, bound * 1.12, 5);

  d = add(d, obelisk(obelisk_at(p)), 10);
  d = add(d, pylon(p - vec3(-19.0, F - 0.3, -7.0)), 12);

  const vec4 PALMS[8] = vec4[](vec4(10.2, -19.0, 4.0, 0.7), vec4(13.5, -14.0, 3.1, -0.5), vec4(-12.8, -25.0, 4.8, 0.9), vec4(11.5, -3.5, 3.6, -0.8),
      vec4(14.0, -9.5, 4.6, 0.6), vec4(-12.0, 3.0, 4.2, 0.9), vec4(-14.5, -17.0, 5.0, -0.6), vec4(9.0, -27.0, 4.8, 0.5));
  if (r > 8.0) {
    float best = 1e9;
    vec4 tree;
    for (int i = 0; i < 8; ++i) {
      float k = length(p.xz - PALMS[i].xy);
      if (k < best) { best = k; tree = PALMS[i]; }
    }
    if (best > 3.6) d = add(d, max(best - 3.3, y - 8.0), 7);
    else { vec2 h = palm(p - vec3(tree.x, F - 0.2, tree.y), tree.z, tree.w); d = add(d, h.x, h.y); }
  }

  // แท่งหินสลักหล่น โอ่งดิน และก้อนกรวด
  vec3 b = p - vec3(-2.65, F + 0.17, -3.5);
  b.xz = rot(0.5) * b.xz;
  d = add(d, box(b, vec3(0.62, 0.21, 0.27)) - 0.025, 10);
  b = p - vec3(-3.45, F + 0.1, -2.6);
  b.xz = rot(-0.35) * b.xz;
  b.xy = rot(0.22) * b.xy;
  d = add(d, box(b, vec3(0.30, 0.17, 0.22)) - 0.025, 3);
  vec3 j = p - vec3(2.75, F, -3.3);
  bound = length(j - vec3(0.2, 0.35, 0)) - 0.85;
  if (bound < 0.2) {
    vec3 o = j.x < 0.28 ? j : (j - vec3(0.52, -0.06, 0.18)) * 1.15;
    float jar = smin(ell(o - vec3(0, 0.30, 0), vec3(0.24, 0.30, 0.24)), cylinder(o - vec3(0, 0.62, 0), 0.085 + 0.05 * smoothstep(0.64, 0.74, o.y), 0.09), 0.07);
    d = add(d, max(jar, -cylinder(o - vec3(0, 0.72, 0), 0.085, 0.1)) * 0.85, 11);
  } else d = add(d, bound, 11);
  if (y < 0.35 && r > 3.2) {
    vec2 id = floor(p.xz / 1.15);
    if (hash2(id + 4.0) > 0.45) {
      vec2 at = (id + 0.3 + 0.4 * vec2(hash2(id + 1.0), hash2(id + 2.0))) * 1.15;
      float size = 0.035 + 0.11 * pow(hash2(id + 5.0), 3.0);
      float rock = length((p - vec3(at.x, F - 0.04, at.y)) * vec3(1, 1.5, 1.2)) - size;
      d = add(d, min(rock * 0.6, 0.35), 3);
    }
  }
  return d;
}

vec3 haze() { return mix(vec3(0.93, 0.66, 0.47), mix(vec3(0.46, 0.45, 0.48), vec3(0.80, 0.83, 0.90), snow) * mix(1.0, 0.75, rain), min(gloom * 1.2, 1.0)); }
vec3 ambient_of(vec3 n) { return mix(vec3(0.55, 0.32, 0.17), mix(vec3(0.42, 0.52, 0.88), haze() * 1.05, gloom), n.y * 0.5 + 0.5); }
vec3 fog(vec3 color, float t) { return mix(haze() * 1.05, color, exp(-(0.0042 + 0.016 * max(rain, snow)) * t)); }

vec3 sand(vec2 p) {
  vec3 base = mix(vec3(0.60, 0.36, 0.17), vec3(0.79, 0.54, 0.28), fbm(vec3(p * 0.35, 1.0), 5));
  base *= 0.90 + 0.20 * noise(vec3(p * 55.0, 2.0));
  return mix(base, vec3(0.80, 0.84, 0.91), snow * 0.95 * smoothstep(0.44, 0.64, fbm(vec3(p * 0.9, 8.0), 4) + 0.2 * noise(vec3(p * 11.0, 2.0))));
}

vec3 sky(vec3 rd) {
  float up = max(rd.y, 0.0), s = max(dot(rd, sun), 0.0);
  vec3 color = mix(vec3(1.22, 0.72, 0.38), mix(vec3(0.58, 0.64, 0.82), vec3(0.14, 0.30, 0.68), smoothstep(0.12, 0.60, up)), smoothstep(0.0, 0.17, up)) * 1.18;
  color += vec3(1.0, 0.55, 0.22) * (0.30 * pow(s, 4.0) + 1.1 * pow(s, 70.0));
  if (rd.y > 0.01) {
    vec3 q = vec3(rd.xz / (rd.y + 0.10) * vec2(0.55, 1.5), 2.0);
    float thick = fbm(q + 0.9 * fbm(q * 1.9, 4), 6);
    float cover = smoothstep(0.45, 0.72, thick);
    color = mix(color, mix(vec3(1.85, 1.20, 0.75), vec3(0.72, 0.40, 0.55), smoothstep(0.52, 0.76, thick)), cover * smoothstep(0.015, 0.12, rd.y) * 0.9);
    if (gloom > 0.0) {
      vec3 cloud = haze() * mix(1.4, 0.40, smoothstep(0.30, 0.68, thick));
      color = mix(color, mix(haze() * 1.1, cloud, smoothstep(0.0, 0.2, rd.y)), smoothstep(0.0, 0.7, gloom));
    }
  }
  if (rd.y < 0.0) {
    float t = (F - eye.y) / rd.y;
    return fog(sand((eye + rd * t).xz) * mix(1.0, 0.6, rain) * (sun_color * max(sun.y, 0.0) + ambient_of(vec3(0, 1, 0))), t);
  }
  // เนินทรายและภูผาไกล
  float a = atan(rd.x, -rd.z);
  for (int i = 0; i < 2; ++i) {
    float k = float(i);
    float h = (i == 0 ? 0.085 : 0.034) * fbm(vec3(sin(a) * (2.5 + 2.0 * k), cos(a) * (2.5 + 2.0 * k), 4.0 + 9.0 * k), 5) - (i == 0 ? 0.012 : 0.006);
    if (rd.y < h) {
      float shade = fbm(vec3(a * 18.0, rd.y * 90.0, k), 4);
      vec3 land = mix(vec3(0.75, 0.38, 0.25), vec3(1.15, 0.72, 0.36), k) * (0.65 + 0.7 * shade);
      land = mix(land, vec3(0.9, 0.93, 1.0), snow * 0.7);
      color = mix(haze() * 1.08, land * mix(1.0, 0.6, gloom), (0.35 + 0.22 * k) * (1.0 - 0.5 * max(rain, snow)));
    }
  }
  return color;
}

// อักษรภาพสลัก: q.y คือแถว q.x อยู่ในช่วง 0-1 ของคอลัมน์ คืนค่า 1 เมื่อเป็นร่อง
float glyph(vec2 q, float column) {
  float row = floor(q.y), kind = hash1(row * 7.3 + column * 31.0);
  vec2 f = vec2(q.x, fract(q.y)) - 0.5;
  float d;
  if (kind < 0.18) d = abs(length(f * vec2(1, 1.3)) - 0.28) - 0.06;
  else if (kind < 0.34) d = abs(abs(f.y) - 0.18) - 0.06 + max(abs(f.x) - 0.36, 0.0);
  else if (kind < 0.50) d = abs(f.y - 0.14 * abs(fract(f.x * 3.0) * 2.0 - 1.0) + 0.07) - 0.06 + max(abs(f.x) - 0.38, 0.0);
  else if (kind < 0.66) d = min(min(length(f * vec2(1.0, 1.9) - vec2(-0.02, 0.05)) - 0.25, length(f - vec2(0.2, 0.22)) - 0.11), box(vec3(f.x + 0.02, f.y + 0.24, 0), vec3(0.04, 0.16, 1.0)));
  else if (kind < 0.82) d = min(abs(length(f * vec2(1, 2.1)) - 0.34) - 0.05, length(f) - 0.09);
  else d = box(vec3(abs(f.x) - 0.18, f.y, 0), vec3(0.06, 0.34, 1.0));
  return smoothstep(0.035, -0.01, d) * step(abs(f.x), 0.42) * step(abs(f.y), 0.42);
}

)"
R"(vec3 plain(vec3 p, vec3 n, float m, float t) {
  vec3 base;
  float through = 0.0;
  float grain = fbm(p * 2.2, 5), pit = noise(p * 26.0);
  float near = 1.0 - smoothstep(14.0, 34.0, t);
  if (m < 1.5) {
    // ริ้วลมบนทราย
    base = sand(p.xz);
    vec2 wind = normalize(vec2(0.75, 0.66));
    float at = dot(p.xz, wind) * 5.4 + 5.0 * fbm(vec3(p.xz * 0.45, 3.0), 3) + 0.5 * noise(vec3(p.xz * 2.6, 1.0));
    float f = fract(at), slope = (f < 0.68 ? 0.24 : -0.50) * smoothstep(0.0, 0.14, f) * smoothstep(1.0, 0.86, f);
    float amount = near * (1.0 - 0.5 * snow) * smoothstep(0.30, 0.70, noise(vec3(p.xz * 0.30, 5.0)) + 0.12);
    n = normalize(n - vec3(wind.x, 0, wind.y) * slope * amount);
    base *= 1.0 - 0.07 * amount * smoothstep(0.62, 0.75, f);
  } else if (m < 2.5) {
    float row = floor(p.z / 0.82), x = p.x + 0.47 * row + 0.2 * hash1(row);
    vec2 f = vec2(fract(x / 1.18) * 1.18, fract(p.z / 0.82) * 0.82);
    float tone = hash2(vec2(floor(x / 1.18), row));
    base = mix(vec3(0.55, 0.36, 0.20), vec3(0.74, 0.54, 0.32), 0.5 * tone + grain - 0.22) * (0.80 + 0.35 * pit);
    float joint = smoothstep(0.006, 0.030, min(min(f.x, 1.18 - f.x), min(f.y, 0.82 - f.y)) + 0.018 * (noise(p * 9.0) - 0.5));
    if (tone > 0.7) base *= vec3(1.04, 0.86, 0.76);
    base *= 1.0 - 0.35 * smoothstep(0.016, 0.004, abs(fbm(vec3(p.xz * 2.3, 9.0), 4) - 0.5)) * step(0.62, noise(vec3(p.xz * 1.3, 2.0)));
    base = mix(vec3(0.42, 0.27, 0.13), base, joint);
    base = mix(base, sand(p.xz), smoothstep(0.50, 0.68, fbm(vec3(p.xz * 1.1, 6.0), 4) + 0.10 * smoothstep(1.5, 3.5, length(p.xz))));
  } else if (m < 4.5) {
    base = mix(vec3(0.52, 0.34, 0.18), vec3(0.76, 0.55, 0.31), grain) * (0.85 + 0.3 * pit);
    if (p.z < -40.0) {
      float course = floor((p.y - F + 1.0) / 0.62);
      float block = hash2(vec2(course, floor((p.x - p.z * 0.6) / 1.3 + 0.5 * hash1(course))));
      base *= 0.72 + 0.55 * block;
      if (m > 3.5) base = vec3(0.90, 0.84, 0.72) * (0.82 + 0.30 * grain) * (0.93 + 0.14 * hash1(course));
    } else base *= 0.82 + 0.18 * step(0.07, fract((p.y - F) / 0.42 + 0.3 * step(3.0, mod(p.x + p.z, 6.0))));
  } else if (m < 6.5) {
    float layer = fbm(vec3(p.x * 0.5, p.y * 5.0, p.z * 0.5), 4);
    base = mix(vec3(0.54, 0.33, 0.17), vec3(0.80, 0.57, 0.32), layer + 0.5 * grain - 0.25) * (0.85 + 0.3 * pit);
    vec3 q = sphinx_at(p), h = q - HEAD;
    if (m > 5.5) {
      float stripe = smoothstep(-0.25, 0.25, sin((q.y + 0.55 * abs(q.z) * step(q.y, HEAD.y)) * 34.0));
      base = mix(base * vec3(0.40, 0.50, 0.66), base * vec3(1.18, 0.98, 0.58), stripe);
      if (abs(h.y - 0.33) < 0.05 && h.x > 0.0) base = vec3(0.85, 0.55, 0.12);
    } else {
      vec2 e = vec2(abs(h.z) - 0.18, h.y - 0.08);
      if (h.x > 0.25) {
        float eye_ = length(e * vec2(1.0, 2.1));
        base = mix(base, vec3(0.80, 0.70, 0.52), smoothstep(0.090, 0.075, eye_));
        base = mix(base, vec3(0.12, 0.07, 0.045), max(smoothstep(0.042, 0.032, length(e)), 0.85 * smoothstep(0.018, 0.008, abs(eye_ - 0.092))));
        base = mix(base, vec3(0.10, 0.06, 0.035), smoothstep(0.028, 0.016, abs(h.y - 0.19 + 0.5 * e.x * e.x)) * step(abs(e.x), 0.15));
        if (abs(h.z) < 0.13) base = mix(base, vec3(0.50, 0.16, 0.09), smoothstep(0.055, 0.035, abs(h.y + 0.28)));
      }
      if (q.y < 0.42) base *= 0.75 + 0.25 * step(0.05, fract(q.x / 0.9));
      else if (h.y < -0.95) base *= 0.88 + 0.12 * step(0.08, fract(q.y / 0.34));
    }
  } else if (m < 7.5) {
    base = mix(vec3(0.20, 0.12, 0.06), vec3(0.45, 0.30, 0.15), noise(p * vec3(9, 3, 9))) * (0.55 + 0.45 * fract(p.y * 4.5));
  } else if (m < 8.5) {
    base = mix(vec3(0.045, 0.11, 0.018), vec3(0.17, 0.27, 0.045), noise(p * 4.0));
    through = 0.6;
    if (n.y < 0.0) n = -n;
  } else if (m < 9.5) base = vec3(0.02, 0.07, 0.07);
  else if (m > 12.5) {
    base = mix(vec3(0.20, 0.11, 0.03), vec3(0.50, 0.33, 0.10), noise(p * 5.0));
    through = 0.5;
    if (n.y < 0.0) n = -n;
  } else if (m > 11.5) {
    base = mix(vec3(0.56, 0.38, 0.21), vec3(0.80, 0.60, 0.36), grain) * (0.85 + 0.3 * pit);
    vec3 q = p - vec3(-19.0, F - 0.3, -7.0);
    float tower = abs(q.z) - 3.4;
    base *= 0.82 + 0.18 * step(0.05, fract(q.y / 0.45));
    if (abs(n.x) > 0.6 && q.y > 1.0 && q.y < 4.6 && abs(tower) < 1.4) base *= 1.0 - 0.45 * glyph(vec2(fract(tower / 0.56), q.y / 0.56), floor(tower / 0.56));
    if (abs(q.y - 5.05) < 0.11 || abs(q.y - 0.75) < 0.09) base = mix(base, vec3(0.45, 0.15, 0.07), 0.65);
    if (abs(q.y - 4.80) < 0.09) base = mix(base, vec3(0.07, 0.19, 0.34), 0.65);
    float disc = length(vec2(q.z, q.y - 3.9));
    if (disc < 0.30 || (abs(q.y - 3.9) < 0.09 - 0.05 * abs(q.z) && abs(q.z) < 1.3)) base = vec3(0.80, 0.46, 0.09);
  }
  else if (m < 10.5) {
    bool stele = p.z > -4.4 && p.x > -5.0;
    vec3 q = obelisk_at(p);
    base = stele ? vec3(0.70, 0.50, 0.29) : vec3(0.60, 0.33, 0.21);
    base *= (0.75 + 0.5 * grain) * (0.82 + 0.36 * noise(p * 60.0));
    float carve = 0.0;
    if (stele) {
      vec3 b = p - vec3(-2.65, F + 0.17, -3.5);
      b.xz = rot(0.5) * b.xz;
      if (abs(b.y) < 0.16 && abs(b.x) < 0.52) carve = glyph(vec2(fract(b.x / 0.17), b.y / 0.16 + 1.0), floor(b.x / 0.17));
    } else {
      float u = abs(n.x * 0.91 + n.z * 0.41) > 0.7 ? q.z : q.x, w = 0.40 - 0.030 * (q.y - 0.74);
      if (q.y > 0.9 && q.y < 4.15 && abs(u) < w - 0.05) carve = glyph(vec2(clamp(u / (2.0 * w - 0.12) + 0.5, 0.0, 1.0), q.y / 0.27), 1.0);
      carve = max(carve, step(abs(abs(u) - w + 0.05), 0.012) * step(0.9, q.y) * step(q.y, 4.2));
      if (q.y > 4.29) {
        vec3 r = reflect(normalize(p - eye), n);
        return vec3(0.75, 0.48, 0.14) * (ambient_of(r) + sun_color * (0.4 * max(dot(n, sun), 0.0) + 1.6 * pow(max(dot(r, sun), 0.0), 12.0)));
      }
    }
    base *= 1.0 - 0.62 * carve;
  } else base = vec3(0.55, 0.23, 0.09) * (0.7 + 0.6 * grain) * (1.0 - 0.5 * step(abs(p.y - F - 0.36), 0.025));
  base *= mix(1.0, 0.60, rain);
  if (snow > 0.0 && m > 1.5) {
    float cover = smoothstep(0.35, 0.80, n.y + 0.5 * (noise(p * 5.0) - 0.5));
    if (m > 2.5 && m < 4.5 && p.z < -40.0) cover = smoothstep(0.55, 0.85, fract((p.y - F + 1.0) / 0.62)) + 0.4 * noise(p * 0.8);
    if (m < 2.5) cover *= 0.15 + 0.85 * smoothstep(0.38, 0.62, fbm(vec3(p.xz * 1.4, 4.0), 4));
    base = mix(base, vec3(0.82, 0.86, 0.93), snow * min(cover, 1.0) * 0.92);
  }
  float ao = clamp(0.2 + 3.0 * map(p + n * 0.1).x + 0.9 * map(p + n * 0.5).x, 0.0, 1.0);
  float wrap = max((dot(n, sun) + through) / (1.0 + through), 0.0);
  vec3 light = sun_color * wrap * shadow(p + n * (0.015 + 0.001 * t), sun, 40.0);
  light += ambient_of(n) * (0.25 + 0.75 * ao);
  return base * light;
}

vec3 shade(vec3 p, vec3 n, vec3 rd, float m, float t) {
  vec3 color = plain(p, n, m, t);
  bool water = m > 8.5 && m < 9.5;
  float wet = water ? 1.0 : m < 2.5 ? rain * smoothstep(0.38, 0.62, fbm(vec3(p.xz * 0.9, 3.0), 4) + (m > 1.5 ? 0.12 : -0.08)) : 0.0;
  if (wet > 0.0) {
    vec3 wobble = vec3(noise(p * 7.0) - 0.5, 0, noise(p * 7.0 + 7.0) - 0.5) * (water ? 0.06 + 0.1 * rain : 0.04);
    vec3 r = reflect(rd, normalize(vec3(0, 1, 0) + wobble));
    r.y = abs(r.y) + 0.002;
    float fresnel = 0.05 + 0.95 * pow(1.0 - max(-rd.y, 0.0), 5.0);
    vec2 hit = march(p + vec3(0, 0.02, 0), r, 50.0);
    vec3 seen = sky(r);
    if (hit.x > 0.0) {
      vec3 q = p + r * hit.x;
      seen = fog(vec3(0.62, 0.40, 0.22) * (ambient_of(vec3(0, 1, 0)) + 0.5 * sun_color * max(sun.y, 0.0)), hit.x);
      if (hit.y > 6.5 && hit.y < 8.5) seen *= vec3(0.25, 0.35, 0.15);
    }
    color = mix(color, color * 0.6 + seen * (fresnel + 0.12), wet);
  }
  return fog(color, t);
}
)";

}  // namespace

const SceneStyle& egypt_scene() {
  static const SceneStyle style = {
      L"อียิปต์", kShader,
      {Eigen::Vector3f(0.78f, 0.40f, 0.48f).normalized(), {4.9f, 3.35f, 1.95f}, Eigen::Vector3f(-0.75f, 0.35f, -0.60f).normalized(), {1.1f, 0.65f, 0.75f}, 0.68f},
      {.wind = 1, .rain = 1, .snow = 1, .lightning = 1, .foliage = true}, 0.86f};
  return style;
}

}  // namespace cloneface
