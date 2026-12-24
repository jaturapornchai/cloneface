#include "live_face/scene.h"

#include <Eigen/Geometry>
#include <Eigen/LU>
#include <algorithm>

#include "live_face/scene_style.h"
#include "live_face/weather.h"

namespace cloneface {
namespace {

constexpr int kMaxSamples = 40;  // จำนวนภาพที่เฉลี่ยก่อนหยุดคำนวณฉาก
// วาดทีละแถบต่อเฟรม ฉากหนักจึงไม่ทำให้ตัวละครกระตุก ระหว่างกล้องขยับใช้ภาพย่อแทน
constexpr int kPreviewScale = 3;
constexpr double kFrameBudget = 3.5;  // มิลลิวินาทีของการ์ดจอต่อเฟรม
const cv::Size kEnvironmentSize(512, 256);

constexpr char kVertex[] = R"(#version 450
out vec2 ndc;
void main() {
  ndc = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2.0 - 1.0;
  gl_Position = vec4(ndc, 0, 1);
})";

// ของที่ทุกฉากใช้ร่วมกัน แต่ละฉากเขียน map(), sky(), shade()
constexpr char kCommon[] = R"(#version 450
in vec2 ndc;
out vec4 result;
uniform mat4 unproject;
uniform vec3 eye, sun, sun_color;
uniform vec2 pixel;
uniform int sample_index;
uniform bool panorama;
uniform float gloom, rain, snow;  // อากาศนอกอาคาร
const float F = -1.232;
const float PI = 3.14159265;
float seed;

float hash1(float n) { return fract(sin(n) * 43758.5453); }
float hash2(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float hash3(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float noise(vec3 x) {
  vec3 i = floor(x), f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash3(i), hash3(i + vec3(1,0,0)), f.x), mix(hash3(i + vec3(0,1,0)), hash3(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(hash3(i + vec3(0,0,1)), hash3(i + vec3(1,0,1)), f.x), mix(hash3(i + vec3(0,1,1)), hash3(i + vec3(1,1,1)), f.x), f.y), f.z);
}
float fbm(vec3 p, int octaves) {
  float sum = 0.0, scale = 0.5;
  for (int i = 0; i < octaves; ++i) { sum += scale * noise(p); p = p * 2.03 + 11.7; scale *= 0.5; }
  return sum;
}
float box(vec3 p, vec3 b) { vec3 q = abs(p) - b; return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0); }
float cylinder(vec3 p, float r, float h) { vec2 d = vec2(length(p.xz) - r, abs(p.y) - h); return min(max(d.x, d.y), 0.0) + length(max(d, 0.0)); }
vec2 add(vec2 a, float d, float m) { return d < a.x ? vec2(d, m) : a; }

vec2 map(vec3 p);
vec3 sky(vec3 rd);
float entrance(vec3 ro, vec3 rd);  // ระยะที่แสงเริ่มเดิน ใช้มองทะลุผนังเมื่อกล้องอยู่นอกห้อง
vec3 shade(vec3 p, vec3 n, vec3 rd, float m, float t);

vec3 normal_at(vec3 p, float e) {
  vec2 k = vec2(1, -1);
  return normalize(k.xyy * map(p + k.xyy * e).x + k.yyx * map(p + k.yyx * e).x + k.yxy * map(p + k.yxy * e).x + k.xxx * map(p + k.xxx * e).x);
}
float shadow(vec3 p, vec3 l, float far) {
  // กระจายทิศเล็กน้อยทุกเฟรม เฉลี่ยแล้วได้ขอบเงานุ่ม
  vec3 u = normalize(cross(l, vec3(0.3, 1, 0.2))), v = cross(l, u);
  float a = 2.0 * PI * hash1(seed + 1.7), r = 0.022 * sqrt(hash1(seed + 5.1));
  l = normalize(l + r * (cos(a) * u + sin(a) * v));
  float t = 0.02;
  for (int i = 0; i < 60 && t < far; ++i) {
    float d = map(p + l * t).x;
    if (d < 0.0008) return 0.0;
    t += clamp(d, 0.012, 1.5);
  }
  return 1.0;
}
float occlusion(vec3 p, vec3 n) {
  float sum = 0.0, scale = 1.0;
  for (int i = 1; i <= 5; ++i) { float h = 0.045 * float(i * i) * 0.6; sum += (h - map(p + n * h).x) * scale; scale *= 0.62; }
  return clamp(1.0 - 1.5 * sum, 0.0, 1.0);
}
vec2 march(vec3 ro, vec3 rd, float far) {
  float t = 0.02;
  vec2 hit = vec2(0);
  for (int i = 0; i < 170; ++i) {
    hit = map(ro + rd * t);
    if (hit.x < 0.0005 * t + 0.0002) return vec2(t, hit.y);
    t += hit.x * 0.92;
    if (t > far) break;
  }
  return vec2(-1);
}
vec3 trace(vec3 ro, vec3 rd, float far) {
  vec2 hit = march(ro, rd, far);
  if (hit.x < 0.0) return sky(rd);
  vec3 p = ro + rd * hit.x;
  return shade(p, normal_at(p, 0.0006 + 0.0006 * hit.x), rd, hit.y, hit.x);
}
void main() {
  seed = hash2(gl_FragCoord.xy + 0.5) * 61.0 + float(sample_index) * 3.71;
  vec2 jitter = (vec2(hash1(seed), hash1(seed + 9.3)) - 0.5) * pixel * 2.0;
  vec3 ro = eye, rd;
  if (panorama) {
    vec2 a = (ndc + jitter) * vec2(PI, 0.5 * PI);
    rd = vec3(sin(a.x) * cos(a.y), sin(a.y), cos(a.x) * cos(a.y));
  } else {
    vec4 far = unproject * vec4(ndc + jitter, 1, 1);
    rd = normalize(far.xyz / far.w - eye);
  }
  vec3 color = trace(ro + rd * entrance(ro, rd), rd, 90.0);
  result = vec4(min(color, vec3(24)), 1.0 / float(sample_index + 1));
}
)";

constexpr char kRoom[] = R"(
const vec3 WINDOW = vec3(2.68, 0.42, 0.75);
float entrance(vec3 ro, vec3 rd) {
  vec3 low = vec3(-2.78, F, -2.68), high = vec3(2.36, 1.53, 5.98), a = (low - ro) / rd, b = (high - ro) / rd;
  vec3 near = min(a, b);
  return max(max(near.x, max(near.y, near.z)), 0.0);
}
float book_height(float cell) { return 0.115 + 0.055 * hash1(cell * 7.7); }
vec2 map(vec3 p) {
  vec2 d = vec2(p.y - F + 0.012, 1);
  d = add(d, 1.55 - p.y, 2);
  d = add(d, min(p.x + 2.8, min(p.z + 2.7, 6.0 - p.z)), 3);
  float hole = box(p - WINDOW, vec3(0.5, 1.0, 1.55));
  d = add(d, max(box(p - vec3(2.68, 0.2, 1.6), vec3(0.08, 1.6, 4.6)), -hole), 3);
  // วงกบและซี่หน้าต่าง
  vec3 w = p - WINDOW;
  float frame = max(box(w, vec3(0.05, 1.03, 1.58)), -box(w, vec3(0.3, 0.96, 1.51)));
  frame = min(frame, box(vec3(w.x, w.y - 0.25, w.z), vec3(0.025, 0.018, 1.55)));
  frame = min(frame, box(vec3(w.x, w.y, abs(w.z) - 0.52), vec3(0.025, 1.0, 0.018)));
  frame = min(frame, box(w - vec3(-0.12, -1.04, 0), vec3(0.14, 0.02, 1.66)));
  d = add(d, frame, 4);
  // ผ้าม่าน
  vec3 c = vec3(p.x - 2.50 - 0.028 * sin(p.z * 52.0), p.y - 0.12, abs(p.z - 0.75) - 1.72);
  d = add(d, box(c, vec3(0.010, 1.33, 0.27)) * 0.55, 5);
  d = add(d, box(p - vec3(0, F + 1.18 * 0.0 - 0.006, -0.1), vec3(1.55, 0.006, 1.25)) - 0.0, 6);
  // โซฟา
  vec3 s = p - vec3(-0.95, F, -2.12);
  if (box(s - vec3(0, 0.4, 0), vec3(1.2, 0.55, 0.6)) < 0.25) {
    float cushion = 0.012 * smoothstep(0.0, 0.3, abs(s.x));
    float sofa = box(s - vec3(0, 0.22, 0), vec3(1.08, 0.13, 0.42)) - 0.03;
    sofa = min(sofa, box(vec3(abs(s.x) - 0.44, s.y - 0.44, s.z - 0.06), vec3(0.385, 0.055, 0.34)) - 0.045);
    sofa = min(sofa, box(vec3(abs(s.x) - 0.44, s.y - 0.70, s.z + 0.33 + 0.18 * (s.y - 0.7)), vec3(0.385, 0.19, 0.06)) - 0.05);
    sofa = min(sofa, box(vec3(abs(s.x) - 1.03, s.y - 0.36, s.z), vec3(0.075, 0.24, 0.42)) - 0.045);
    d = add(d, sofa + cushion * 0.0, 7);
    vec3 q = s - vec3(0.62, 0.66, 0.02);
    q.yz = mat2(0.94, 0.34, -0.34, 0.94) * q.yz;
    d = add(d, box(q, vec3(0.17, 0.17, 0.015 + 0.03 * cos(q.x * 7.0) * cos(q.y * 7.0))) - 0.02, 8);
  } else d = add(d, box(s - vec3(0, 0.4, 0), vec3(1.2, 0.55, 0.6)), 7);
  // ชั้นหนังสือ
  vec3 b = p - vec3(1.35, -0.12, -2.50);
  float shell = box(b, vec3(0.66, 1.10, 0.18));
  if (shell < 0.2) {
    float level = clamp(round(b.y / 0.36), -2.0, 2.0);
    vec3 q = b - vec3(0, level * 0.36, 0.03);
    float shelf = max(shell, -box(q, vec3(0.63, 0.165, 0.18)));
    d = add(d, shelf, 9);
    float cell = floor(q.x / 0.047);
    if (abs(cell + 0.5) < 13.0 && hash1(cell + level * 31.0) > 0.13) {
      float h = book_height(cell + level * 17.0);
      d = add(d, box(q - vec3((cell + 0.5) * 0.047, -0.165 + h, -0.03), vec3(0.021, h, 0.10)) * 0.8, 10);
    } else d = add(d, max(0.02, abs(q.x - (cell + 0.5) * 0.047) * 0.0 + 0.02), 9);
  } else d = add(d, shell, 9);
  // กรอบรูปสองบาน
  vec3 f = p - vec3(-0.95 + 0.42 * sign(p.x + 0.95), 0.52, -2.69);
  d = add(d, box(f, vec3(0.31, 0.40, 0.022)), 11);
  // โคมไฟตั้งพื้น
  vec3 l = p - vec3(-2.35, F, -2.2);
  d = add(d, min(cylinder(l - vec3(0, 0.80, 0), 0.012, 0.80), cylinder(l - vec3(0, 0.015, 0), 0.15, 0.015)), 12);
  float cone = 0.19 - 0.16 * (l.y - 1.52);
  d = add(d, max(abs(length(l.xz) - cone) - 0.004, abs(l.y - 1.62) - 0.15) * 0.8, 13);
  // ต้นไม้ในกระถาง
  vec3 g = p - vec3(0.42, F, -2.28);
  d = add(d, cylinder(g - vec3(0, 0.17, 0), 0.13 + 0.12 * (g.y - 0.17), 0.17) * 0.9, 14);
  float leafy = length((g - vec3(0, 0.85, 0)) / vec3(0.42, 0.62, 0.36)) - 1.0;
  if (leafy < 0.5) {
    float leaves = 1e9;
    for (int i = 0; i < 13; ++i) {
      float a = float(i) * 2.4, r = 0.17 + 0.17 * hash1(float(i)), y = 0.55 + 0.055 * float(i);
      vec3 q = g - vec3(cos(a) * r, y, sin(a) * r);
      q.xz = mat2(cos(a), sin(a), -sin(a), cos(a)) * q.xz;
      q.y += 1.6 * q.x * q.x + 0.35 * q.x - 0.6 * abs(q.z);
      leaves = min(leaves, (length(q / vec3(0.17, 0.012, 0.075)) - 1.0) * 0.011);
      vec3 stem = g - vec3(cos(a) * r * 0.45 * g.y / y, 0, sin(a) * r * 0.45 * g.y / y);
      leaves = min(leaves, max(length(stem.xz) - 0.006, abs(g.y - y * 0.5) - y * 0.5));
    }
    d = add(d, leaves, 15);
  } else d = add(d, leafy * 0.3, 15);
  return d;
}
vec3 sky(vec3 rd) {
  vec3 far = mix(vec3(0.55, 0.72, 0.42), vec3(0.75, 0.9, 1.15), smoothstep(-0.05, 0.12, rd.y + 0.05 * fbm(rd * 14.0, 3)));
  far = mix(far, mix(vec3(0.42, 0.47, 0.50), vec3(0.80, 0.86, 0.92), snow), gloom * 0.85);
  return far * mix(5.0, 2.2, gloom);
}
vec3 shade(vec3 p, vec3 n, vec3 rd, float m, float t) {
  vec3 base = vec3(0.7);
  float gloss = 0.0;
  if (m < 1.5) {
    float plank = floor(p.x / 0.14), offset = hash1(plank) * 1.4;
    vec2 at = vec2(fract(p.x / 0.14), fract((p.z + offset) / 1.4));
    float tone = hash2(vec2(plank, floor((p.z + offset) / 1.4)));
    float grain = fbm(vec3(p.x * 90.0, tone * 20.0, p.z * 5.0), 4);
    base = mix(vec3(0.30, 0.155, 0.072), vec3(0.46, 0.27, 0.135), 0.55 * tone + 0.5 * grain);
    base *= smoothstep(0.0, 0.018, min(at.x, 1.0 - at.x)) * smoothstep(0.0, 0.0022, min(at.y, 1.0 - at.y)) * 0.6 + 0.4;
    gloss = 0.22;
  } else if (m < 2.5) base = vec3(0.86, 0.84, 0.80);
  else if (m < 3.5) {
    base = p.z < -2.6 ? vec3(0.36, 0.47, 0.46) : vec3(0.80, 0.76, 0.69);
    if (p.y < F + 0.11) base = vec3(0.85);
    base *= 0.96 + 0.08 * fbm(p * 30.0, 3);
  } else if (m < 4.5) base = vec3(0.86);
  else if (m < 5.5) base = vec3(0.80, 0.74, 0.62);
  else if (m < 6.5) {
    vec2 q = p.xz - vec2(0, -0.1);
    float edge = max(abs(q.x) / 1.55, abs(q.y) / 1.25);
    vec2 diamond = abs(fract(q * vec2(3.2, 3.2)) - 0.5);
    base = mix(vec3(0.74, 0.68, 0.58), vec3(0.16, 0.25, 0.33), step(0.36, diamond.x + diamond.y) * step(diamond.x + diamond.y, 0.52));
    if (edge > 0.90) base = vec3(0.16, 0.25, 0.33);
    base *= 0.78 + 0.45 * noise(p * 420.0);
  } else if (m < 7.5) base = vec3(0.50, 0.40, 0.29) * (0.88 + 0.25 * noise(p * 300.0));
  else if (m < 8.5) base = vec3(0.72, 0.30, 0.12) * (0.88 + 0.25 * noise(p * 300.0));
  else if (m < 9.5) { base = vec3(0.34, 0.19, 0.09) * (0.7 + 0.6 * fbm(p * vec3(60, 6, 60), 3)); gloss = 0.05; }
  else if (m < 10.5) {
    vec3 b = p - vec3(1.35, -0.12, -2.50);
    float level = clamp(round(b.y / 0.36), -2.0, 2.0), id = hash1(floor(b.x / 0.047) + level * 17.0 + 3.3);
    base = 0.5 + 0.5 * cos(6.283 * (id + vec3(0.0, 0.18, 0.36)));
    base = mix(base * 0.5, vec3(0.7, 0.62, 0.5), 0.35);
    float y = b.y - level * 0.36 + 0.165;
    base = mix(base, vec3(0.8, 0.66, 0.35), step(abs(y - 0.05), 0.005) + step(abs(y - 0.16), 0.004));
  } else if (m < 11.5) {
    vec2 q = p.xy - vec2(-0.95 + 0.42 * sign(p.x + 0.95), 0.52);
    if (max(abs(q.x) - 0.29, abs(q.y) - 0.38) > 0.0) base = vec3(0.10, 0.08, 0.06);
    else if (max(abs(q.x) - 0.22, abs(q.y) - 0.30) > 0.0) base = vec3(0.9, 0.88, 0.84);
    else {
      float side = sign(p.x + 0.95), hill = 0.10 * sin(q.x * 9.0 + side * 2.0) - 0.05;
      base = mix(vec3(0.95, 0.62, 0.35), vec3(0.30, 0.45, 0.62), smoothstep(-0.2, 0.3, q.y * side + 0.05));
      if (length(q - vec2(0.07 * side, 0.12)) < 0.055) base = vec3(1.0, 0.88, 0.6);
      if (q.y < hill) base = vec3(0.13, 0.27, 0.27);
      if (q.y < hill * 0.6 - 0.11) base = vec3(0.07, 0.15, 0.17);
    }
  } else if (m < 12.5) { base = vec3(0.12); gloss = 0.2; }
  else if (m < 13.5) return vec3(2.6, 1.65, 0.85) * (0.75 + 0.5 * smoothstep(1.77, 1.5, p.y - F));
  else if (m < 14.5) base = vec3(0.78, 0.75, 0.70);
  else base = vec3(0.10, 0.27, 0.08) * (0.7 + 0.6 * noise(p * 40.0));
  float ao = occlusion(p, n);
  vec3 light = sun_color * max(dot(n, sun), 0.0) * shadow(p + n * 0.003, sun, 8.0);
  // แสงฟ้าจากหน้าต่างและแสงสะท้อนในห้อง
  vec3 to = WINDOW + vec3(-0.1, 0, 0) - p;
  float r2 = dot(to, to);
  to /= sqrt(r2);
  light += vec3(0.80, 0.95, 1.15) * mix(3.6, 1.7, gloom) * max(dot(n, to) * 0.7 + 0.3, 0.0) * max(to.x, 0.0) / (1.0 + r2) * ao;
  vec3 lamp = vec3(-2.35, F + 1.60, -2.2) - p;
  float l2 = dot(lamp, lamp);
  light += vec3(1.0, 0.56, 0.24) * 1.1 * max(dot(n, lamp / sqrt(l2)) * 0.6 + 0.4, 0.0) / (0.15 + l2) * ao;
  light += mix(vec3(0.36, 0.27, 0.20), vec3(0.34, 0.34, 0.34), n.y * 0.5 + 0.5) * ao;
  if (m > 4.5 && m < 5.5) light += sun_color * 0.10 + vec3(0.25);
  vec3 color = base * light;
  if (gloss > 0.0) {
    vec3 r = reflect(rd, n);
    float fresnel = 0.04 + 0.96 * pow(1.0 - max(dot(-rd, n), 0.0), 5.0);
    float window = smoothstep(1.35, 0.9, length((p + r * (2.6 - p.x) / max(r.x, 0.01) - WINDOW).yz / vec2(1.0, 1.5))) * step(0.01, r.x);
    color += fresnel * gloss * 4.0 * window * vec3(2.4, 2.8, 3.2) * mix(1.0, 0.4, gloom);
  }
  return color;
}
)";

constexpr char kOutdoor[] = R"(
float entrance(vec3 ro, vec3 rd) { return 0.0; }
float ground(vec2 p) {
  float r = length(p);
  return F - 0.05 * smoothstep(1.68, 1.60, r) + smoothstep(3.0, 26.0, r) * (3.2 * noise(vec3(p * 0.085, 1.0)) - 0.7) + smoothstep(1.7, 3.0, r) * 0.10 * noise(vec3(p * 0.9, 4.0));
}
vec2 map(vec3 p) {
  float h = p.y - ground(p.xz);
  float r = length(p.xz);
  float grass = 0.0;
  if (h < 0.35 && r > 1.5) {
    float fade = exp(-0.10 * length(p.xz - eye.xz));
    grass = (0.10 * noise(vec3(p.xz * 26.0, 2.0)) + 0.05 * noise(vec3(p.xz * 70.0, 5.0))) * smoothstep(1.5, 1.75, r) * (0.35 + 0.65 * fade);
  }
  vec2 d = vec2((h - grass) * 0.55, 1);
  // ลานหินที่ตัวละครยืน
  if (r < 2.2) {
    float a = atan(p.z, p.x), ring = r < 0.55 ? 0.0 : r < 1.1 ? 1.0 : 2.0;
    float count = ring < 0.5 ? 1.0 : ring < 1.5 ? 9.0 : 15.0;
    float along = (fract(a / 6.28318 * count + ring * 0.37) - 0.5) / count * 6.28318 * r;
    float half_w = count < 2.0 ? 9.0 : 3.14159 / count * r - 0.013;
    float inner = ring < 0.5 ? -9.0 : ring < 1.5 ? 0.565 : 1.115, outer = ring < 0.5 ? 0.535 : ring < 1.5 ? 1.085 : 1.62;
    float gap = max(max(abs(along) - half_w, inner - r), r - outer);
    d = add(d, max(gap, p.y - F - 0.0) * 0.8, 2);
    d.x = min(d.x, 0.4);
  }
  // ต้นไม้
  if (r > 5.0) {
    vec2 cell = floor(p.xz / 6.5);
    for (int i = 0; i < 4; ++i) {
      vec2 id = cell + vec2(i & 1, i >> 1) - step(fract(p.xz / 6.5), vec2(0.5));
      vec2 at = (id + 0.3 + 0.4 * vec2(hash2(id), hash2(id + 7.3))) * 6.5;
      if (length(at) < 8.0 || hash2(id + 3.1) < 0.35 || (at.y > 0.0 && length(at) < 14.0)) continue;
      float size = 0.8 + 0.7 * hash2(id + 1.9), base = ground(at);
      vec3 q = p - vec3(at.x, base, at.y);
      d = add(d, (length(q.xz + 0.12 * sin(q.y * 1.3 + size * 9.0)) - 0.13 * size + 0.02 * q.y) * 0.8 + max(q.y - 2.6 * size, 0.0), 3);
      float crown = length((q - vec3(0, 3.1 * size, 0)) / vec3(1.55, 1.45, 1.55) / size) - 1.0;
      crown *= 1.4 * size;
      if (crown < 0.7) {
        crown = min(crown, length(q - vec3(0.9, 2.5, 0.4) * size) - 0.85 * size);
        crown = min(crown, length(q - vec3(-0.8, 2.6, -0.5) * size) - 0.8 * size);
        crown -= 0.62 * fbm(q * 2.6 + size * 5.0, 3) - 0.31 + 0.12 * noise(q * 17.0);
      }
      d = add(d, crown * 0.5, 4);
    }
  }
  return d;
}
vec3 haze() { return mix(vec3(0.60, 0.77, 0.97), mix(vec3(0.42, 0.47, 0.52), vec3(0.78, 0.83, 0.90), snow) * mix(1.0, 0.72, rain), min(gloom * 1.2, 1.0)); }
vec3 sky(vec3 rd) {
  float up = max(rd.y, 0.0);
  vec3 color = mix(vec3(0.62, 0.80, 1.0), vec3(0.13, 0.31, 0.72), pow(up, 0.55)) * 1.35;
  float s = max(dot(rd, sun), 0.0);
  color += vec3(1.0, 0.75, 0.45) * (0.30 * pow(s, 6.0) + 0.9 * pow(s, 90.0));
  if (rd.y > 0.015) {
    vec3 q = vec3(rd.xz / (rd.y + 0.10) * 1.1, 3.0);
    float cover = smoothstep(0.46, 0.74, fbm(q, 6)), lit = fbm(q + vec3(sun.xz * 0.16, 0), 5);
    color = mix(color, mix(vec3(1.9, 1.85, 1.8), vec3(0.85, 0.93, 1.08), smoothstep(0.35, 0.75, lit)), cover * smoothstep(0.015, 0.16, rd.y) * 0.92);
  }
  if (gloom > 0.0) {
    vec3 q = vec3(rd.xz / (up + 0.16) * 0.8, 6.0);
    float thick = fbm(q + 0.8 * fbm(q * 1.7, 4), 6);
    vec3 cloud = mix(haze() * 1.15, haze() * mix(1.3, 0.35, smoothstep(0.30, 0.68, thick)), smoothstep(0.0, 0.22, rd.y));
    color = mix(color, cloud, smoothstep(0.0, 0.7, gloom));
  }
  // ทิวเขาไกล
  float a = atan(rd.x, rd.z);
  for (int i = 0; i < 3; ++i) {
    float k = float(i), h = (0.19 - 0.045 * k) * fbm(vec3(sin(a) * (2.2 + k), cos(a) * (2.2 + k), 9.0 * k + 1.0), 6) * 1.75 - 0.03;
    if (rd.y < h) {
      vec3 rock = mix(vec3(0.24, 0.35, 0.42), vec3(0.17, 0.32, 0.18), k * 0.45);
      float ridge = fbm(vec3(a * 26.0, rd.y * 60.0, k), 4);
      if (i == 0) rock = mix(rock, vec3(1.1) * mix(1.0, 0.6, gloom), smoothstep(0.090, 0.13, rd.y + 0.05 * (ridge - 0.5)));
      rock = mix(rock, vec3(0.85), snow * smoothstep(0.35, 0.6, ridge + 0.1));
      color = mix(haze() * 1.15, rock * (0.7 + 0.9 * ridge) * mix(1.0, 0.65, gloom), (0.42 + 0.18 * k) * (1.0 - 0.55 * max(rain, snow)));
    }
  }
  return color;
}
float patch_of(vec3 p) { return fbm(vec3(p.xz * 2.6, 8.0), 4) + 0.35 * noise(vec3(p.xz * 23.0, 3.0)) - 0.12; }
vec3 shade(vec3 p, vec3 n, vec3 rd, float m, float t) {
  vec3 base;
  float through = 0.0;
  if (m < 1.5) {
    float patchy = fbm(vec3(p.xz * 0.55, 3.0), 4), blade = noise(vec3(p.xz * 70.0, 5.0));
    base = mix(vec3(0.075, 0.17, 0.028), vec3(0.24, 0.34, 0.07), patchy) * (0.45 + 0.95 * blade);
    vec2 id = floor(p.xz * 7.0);
    vec2 q = fract(p.xz * 7.0) - 0.3 - 0.4 * vec2(hash2(id), hash2(id + 4.0));
    if (hash2(id + 9.0) > 0.80 && length(q) < 0.15 && p.y - ground(p.xz) > 0.015 && t < 26.0)
      base = hash2(id + 2.0) > 0.5 ? vec3(0.95, 0.80, 0.12) : hash2(id + 5.0) > 0.5 ? vec3(0.92) : vec3(0.75, 0.22, 0.45);
    n = normalize(mix(n, vec3(0, 1, 0), clamp(0.45 + t * 0.03, 0.0, 1.0)));
    through = 0.35;
  } else if (m < 2.5) base = mix(vec3(0.38, 0.35, 0.31), vec3(0.56, 0.53, 0.47), fbm(p * 9.0, 5)) * (0.75 + 0.4 * noise(p * 160.0));
  else if (m < 3.5) base = vec3(0.17, 0.11, 0.07) * (0.5 + fbm(p * vec3(18, 3, 18), 4));
  else { base = mix(vec3(0.05, 0.14, 0.025), vec3(0.19, 0.31, 0.05), noise(p * 5.0)); through = 0.5; }
  base *= mix(1.0, m < 2.5 ? 0.62 : 0.8, rain);
  if (snow > 0.0) {
    float cover = m < 1.5 ? smoothstep(0.15, 0.45, patch_of(p)) : m < 2.5 ? smoothstep(0.40, 0.62, patch_of(p)) : smoothstep(0.15, 0.65, n.y + 0.5 * (noise(p * 9.0) - 0.5));
    base = mix(base, vec3(0.80, 0.84, 0.90), snow * cover * 0.95);
    through *= 1.0 - 0.6 * cover;
  }
  float ao = occlusion(p, n);
  float wrap = max((dot(n, sun) + through) / (1.0 + through), 0.0);
  vec3 light = sun_color * wrap * shadow(p + n * 0.02, sun, 30.0);
  light += (mix(vec3(0.20, 0.24, 0.12), mix(vec3(0.42, 0.62, 0.95), haze() * 1.05, gloom), n.y * 0.5 + 0.5) * 0.95) * ao;
  vec3 color = base * light;
  if (m > 1.5 && m < 2.5 && rain > 0.0) {  // ลานหินเปียก
    vec3 r = reflect(rd, normalize(n + 0.05 * (vec3(noise(p * 30.0), 0.5, noise(p * 30.0 + 7.0)) - 0.5)));
    color += rain * (0.06 + 0.94 * pow(1.0 - max(dot(-rd, n), 0.0), 5.0)) * sky(normalize(vec3(r.x, abs(r.y) + 0.02, r.z))) * smoothstep(0.35, 0.6, noise(p * 3.0) + 0.3) * ao;
  }
  return mix(haze() * 1.1, color, exp(-(0.013 + 0.022 * max(rain, snow)) * t));
}
)";

constexpr char kSpace[] = R"(
float entrance(vec3 ro, vec3 rd) { return 0.0; }
const vec3 PLANET = vec3(-34.0, 13.0, -62.0);
const float PLANET_R = 19.0;
float craters(vec2 p, float scale) {
  vec2 id = floor(p * scale), f = fract(p * scale);
  float h = 0.0;
  for (int i = 0; i < 9; ++i) {
    vec2 o = vec2(i % 3, i / 3) - 1.0, c = id + o;
    float r = 0.16 + 0.26 * hash2(c + 3.0);
    float d = length(o + 0.25 + 0.5 * vec2(hash2(c), hash2(c + 8.0)) - f) / r;
    h += d < 1.0 ? (d * d * 1.25 - 1.0) * r * 0.32 : 0.25 * r * 0.32 * exp(-5.0 * (d - 1.0));
  }
  return h / scale;
}
float ground(vec2 p) {
  float r = length(p), far = smoothstep(2.0, 5.0, r);
  float h = far * (craters(p, 0.16) + craters(p + 3.0, 0.55) * 0.8 + 0.10 * fbm(vec3(p * 0.9, 1.0), 4));
  return F - 0.10 + h + smoothstep(12.0, 40.0, r) * 5.5 * fbm(vec3(p * 0.06, 7.0), 4) - smoothstep(12.0, 40.0, r) * 1.6;
}
vec2 map(vec3 p) {
  float r = length(p.xz);
  // เหนือยอดสูงสุดของพื้นไม่ต้องคำนวณหลุมทุกหลุม
  float above = p.y - F - 1.3 - 5.0 * smoothstep(12.0, 40.0, r);
  if (above > 0.25) return vec2(above * 0.9, 1);
  vec2 d = vec2((p.y - ground(p.xz)) * 0.6, 1);
  // ก้อนหิน
  vec2 id = floor(p.xz / 2.3);
  if (length((id + 0.5) * 2.3) > 3.6 && hash2(id) > 0.45) {
    vec2 at = (id + 0.35 + 0.3 * vec2(hash2(id + 1.0), hash2(id + 2.0))) * 2.3;
    float size = 0.10 + 0.32 * pow(hash2(id + 5.0), 3.0);
    float rock = length(p.xz - at) - size;
    if (rock < size) {
      vec3 q = p - vec3(at.x, ground(at) + size * 0.25, at.y);
      rock = length(q * vec3(1, 1.4, 1)) - size;
      if (rock < size) rock += size * 0.8 * (fbm(q * 2.6 / size, 3) - 0.5);
    }
    d = add(d, min(rock * 0.5, 0.6), 2);
  }
  // แท่นจอด
  if (r > 2.6) return d;
  float a = atan(p.z, p.x);
  float side = r * cos(mod(a + 0.3927, 0.7854) - 0.3927);
  float pad = max(side - 1.75, abs(p.y - F + 0.06) - 0.06);
  pad = max(pad, -max(abs(side - 1.45) - 0.03, F - 0.012 - p.y));
  pad = max(pad, -max(abs(mod(a, 0.7854) - 0.3927) * r - 0.006, max(F - 0.006 - p.y, 0.5 - r)));
  d = add(d, pad * 0.8, 3);
  d = add(d, max(abs(side - 1.45) - 0.028, abs(p.y - F + 0.016) - 0.006), 4);
  return d;
}
vec3 stars(vec3 rd) {
  vec3 sum = vec3(0);
  for (int i = 0; i < 3; ++i) {
    float scale = 60.0 + 70.0 * float(i);
    vec3 q = rd * scale, id = floor(q), f = fract(q) - 0.5;
    float pick = hash3(id + 13.0 * float(i));
    if (pick > 0.965) {
      float glow = exp(-dot(f, f) * 90.0) * pow((pick - 0.965) / 0.035, 5.0) * 14.0;
      sum += glow * mix(vec3(1.0, 0.72, 0.5), vec3(0.62, 0.78, 1.0), hash3(id + 5.0));
    }
  }
  return sum;
}
vec3 sky(vec3 rd) {
  float band = exp(-7.0 * pow(dot(rd, normalize(vec3(0.35, 0.75, -0.42))) , 2.0));
  float cloud = fbm(rd * 3.2 + 4.0, 6), wisp = fbm(rd * 8.0 + 2.0 * cloud, 5);
  vec3 color = vec3(0.006, 0.008, 0.018) + band * pow(cloud, 2.2) * mix(vec3(0.34, 0.10, 0.52), vec3(0.08, 0.36, 0.62), wisp) * 1.7;
  color += band * pow(wisp, 5.0) * vec3(1.6, 0.75, 0.95);
  color += stars(rd) * (0.6 + band);
  float s = dot(rd, sun);
  color += vec3(1.0, 0.95, 0.86) * (step(0.9994, s) * 24.0 + 0.9 * pow(max(s, 0.0), 700.0));
  // ดาวเคราะห์มีวงแหวน
  float b = dot(-PLANET, rd), c = dot(PLANET, PLANET) - PLANET_R * PLANET_R, q = b * b - c;
  float near = q > 0.0 ? -b - sqrt(q) : 1e9;
  if (q > 0.0) {
    vec3 n = (rd * near - PLANET) / PLANET_R;
    float land = fbm(n * 2.4 + 3.0, 7), cloudy = smoothstep(0.50, 0.70, fbm(n * vec3(3.0, 6.5, 3.0) + 1.7 * land, 6));
    vec3 base = mix(vec3(0.016, 0.075, 0.23), mix(vec3(0.10, 0.20, 0.07), vec3(0.42, 0.31, 0.17), smoothstep(0.52, 0.68, land)), smoothstep(0.495, 0.515, land));
    base = mix(base, vec3(0.82), cloudy);
    float day = dot(n, sun), edge = pow(1.0 - max(dot(n, -rd), 0.0), 2.6);
    color = base * smoothstep(-0.10, 0.35, day) * 2.6 + vec3(0.18, 0.46, 1.1) * edge * smoothstep(-0.25, 0.45, day) * 2.4;
  } else {
    float miss = sqrt(dot(PLANET, PLANET) - b * b) - PLANET_R;
    if (b < 0.0) color += vec3(0.12, 0.34, 0.95) * exp(-miss * 1.5) * smoothstep(-0.4, 0.6, dot(normalize(rd * -b - PLANET), sun)) * 1.6;
  }
  vec3 axis = normalize(vec3(0.30, 0.90, 0.36));
  float at = dot(PLANET, axis) / dot(rd, axis);
  if (at > 0.0 && at < near) {
    vec3 on = rd * at - PLANET;
    float r = length(on) / PLANET_R;
    if (r > 1.35 && r < 2.25) {
      float dust = 0.25 + 0.75 * fbm(vec3(r * 38.0, 0, 0), 4), lit = 1.0;
      float along = dot(on, sun);
      if (along < 0.0 && length(on - along * sun) < PLANET_R) lit = 0.06;
      float alpha = dust * smoothstep(1.35, 1.42, r) * smoothstep(2.25, 2.1, r) * (abs(r - 1.86) < 0.035 ? 0.1 : 0.85);
      color = mix(color, vec3(0.86, 0.72, 0.56) * lit * 1.3, alpha);
    }
  }
  return color;
}
vec3 shade(vec3 p, vec3 n, vec3 rd, float m, float t) {
  if (m > 3.5) return vec3(0.25, 1.5, 2.4) * 1.6;
  vec3 base = vec3(0.30, 0.285, 0.27) * (0.72 + 0.5 * fbm(p * 7.0, 5));
  float gloss = 0.0;
  if (m < 1.5) {
    vec3 q = p * 34.0;
    n = normalize(n + 0.30 * exp(-0.12 * t) * (vec3(noise(q), noise(q + 9.0), noise(q + 17.0)) - 0.5));
  } else if (m > 2.5) {
    float r = length(p.xz);
    base = vec3(0.24, 0.26, 0.29) * (0.8 + 0.35 * fbm(vec3(p.xz * 5.0, 1.0), 4));
    if (abs(r - 1.0) < 0.022 && p.y > F - 0.004) base = vec3(0.85, 0.52, 0.08);
    gloss = 0.5;
  }
  float ao = occlusion(p, n);
  vec3 light = sun_color * max(dot(n, sun), 0.0) * shadow(p + n * 0.01, sun, 20.0);
  light += (vec3(0.07, 0.12, 0.24) * max(dot(n, normalize(PLANET)) * 0.5 + 0.5, 0.0) * 1.6 + vec3(0.035)) * ao;
  float r = length(p.xz) - 1.45;
  light += vec3(0.10, 0.62, 1.0) * 0.022 / (0.02 + r * r) * exp(-3.0 * max(p.y - F, 0.0)) * smoothstep(1.4, 0.0, abs(r)) * (0.4 + 0.6 * ao);
  vec3 color = base * light;
  if (gloss > 0.0) color += gloss * (0.05 + 0.95 * pow(1.0 - max(dot(-rd, n), 0.0), 5.0)) * sky(reflect(rd, n)) * ao;
  return color;
}
)";

constexpr char kCity[] = R"(
float entrance(vec3 ro, vec3 rd) { return 0.0; }
const float BLOCK = 5.2;
vec3 neon(float id) {
  id = fract(id * 7.31);
  return id < 0.25 ? vec3(1.0, 0.07, 0.42) : id < 0.5 ? vec3(0.04, 0.75, 1.0) : id < 0.7 ? vec3(0.55, 0.12, 1.0) : id < 0.87 ? vec3(1.0, 0.42, 0.05) : vec3(0.10, 1.0, 0.45);
}
vec2 map(vec3 p) {
  float side = p.x > 0.0 ? 1.0 : -1.0, x = abs(p.x);
  vec2 d = vec2(p.y - F, 1);
  d = add(d, box(vec3(x - 5.0, p.y - F, 0.0), vec3(1.85, 0.13, 1e3)) - 0.01, 2);
  float cell = floor(p.z / BLOCK), z = p.z - (cell + 0.5) * BLOCK, id = hash1(cell * 3.1 + side * 7.7);
  float height = 9.0 + 13.0 * id, front = 4.7 + 0.5 * hash1(cell + side * 3.0);
  float wall = box(vec3(x - front - 5.0, p.y - F - height * 0.5, z), vec3(5.0, height * 0.5, BLOCK * 0.5 - 0.03));
  if (wall < 0.6) {
    // ช่องหน้าต่างบุ๋มเข้าไป
    vec2 q = vec2(mod(z + 0.65, 1.3) - 0.65, mod(p.y - F - 0.55, 1.75) - 0.875);
    float hole = max(max(abs(q.x) - 0.43, abs(q.y) - 0.56), front - x - 0.25);
    if (p.y > F + 3.3 && p.y < F + height - 0.6) wall = max(wall, -max(hole, x - front - 0.11));
    float shop = max(max(abs(z) - 2.1, abs(p.y - F - 1.35) - 1.18), x - front - 0.30);
    wall = max(wall, -shop);
    wall = min(wall, box(vec3(x - front + 0.28, p.y - F - 2.85, z), vec3(0.42, 0.045, 2.25)));
  }
  d = add(d, wall * 0.85, 3);
  // ป้ายไฟตั้ง
  float up = 4.6 + 2.6 * hash1(cell * 5.0 + side), along = (hash1(cell * 9.0 + side * 2.0) - 0.5) * 2.4;
  vec3 s = vec3(x - front + 0.55, p.y - F - up, z - along);
  float plate = box(s, vec3(0.36, 1.15, 0.05)) - 0.02;
  d = add(d, plate, 4);
  float tube = max(abs(max(abs(s.x) - 0.31, abs(s.y) - 1.10)) - 0.014, abs(s.z) - 0.085);
  d = add(d, tube * 0.8, 5);
  vec2 glyph = vec2(s.x, mod(s.y + 0.30, 0.60) - 0.30);
  float g = hash1(floor((s.y + 0.30) / 0.60) + cell * 4.0 + side);
  float mark = g < 0.35 ? abs(length(glyph) - 0.13) : g < 0.7 ? min(abs(glyph.x + 0.02), abs(glyph.y - 0.04)) + max(max(abs(glyph.x), abs(glyph.y)) - 0.15, 0.0) : abs(abs(glyph.x) + abs(glyph.y) - 0.15);
  d = add(d, max(max(mark - 0.018, abs(s.z) - 0.085), abs(s.y) - 0.95) * 0.7, 6);
  // เสาไฟถนน
  float lz = mod(p.z + 3.0, 9.0) - 4.5;
  float pole = max(length(vec2(x - 3.35, lz)) - 0.045, p.y - F - 4.1);
  pole = min(pole, box(vec3(x - 2.85, p.y - F - 4.1, lz), vec3(0.55, 0.03, 0.03)));
  d = add(d, pole, 7);
  d = add(d, box(vec3(x - 2.45, p.y - F - 4.05, lz), vec3(0.20, 0.025, 0.07)), 8);
  // สายไฟข้ามถนน
  float wz = mod(p.z + 1.0, 7.0) - 3.5;
  d = add(d, length(vec2(p.y - F - 5.2 - 0.03 * p.x * p.x, wz)) - 0.010, 7);
  return d;
}
vec3 sky(vec3 rd) {
  vec3 color = mix(vec3(0.34, 0.085, 0.30), vec3(0.012, 0.014, 0.055), smoothstep(-0.02, 0.55, rd.y));
  color = mix(color, vec3(0.20, 0.12, 0.22), 0.6 * gloom);
  color += vec3(0.25, 0.10, 0.32) * pow(fbm(vec3(rd.xz / (abs(rd.y) + 0.25) * 1.6, 1.0), 5), 2.0) * smoothstep(0.0, 0.25, rd.y);
  return color;
}
vec3 emission(vec3 p, float m, vec3 n) {
  float side = p.x > 0.0 ? 1.0 : -1.0, cell = floor(p.z / BLOCK);
  if (m > 7.5) return vec3(1.0, 0.72, 0.42) * 9.0;
  if (m > 5.5 && m < 6.5) return neon(hash1(cell + side * 5.0) + 0.41) * 6.0;
  if (m > 4.5 && m < 5.5) return neon(hash1(cell + side * 5.0)) * 6.0;
  if (m > 2.5 && m < 3.5) {
    float z = p.z - (cell + 0.5) * BLOCK, y = p.y - F, front = 4.7 + 0.5 * hash1(cell + side * 3.0), x = abs(p.x);
    if (y > 3.3 && x > front + 0.09) {
      vec2 id = vec2(floor((z + 0.65) / 1.3) + cell * 11.0, floor((y - 0.55) / 1.75));
      float on = hash2(id + side * 17.0);
      vec2 q = vec2(mod(z + 0.65, 1.3) - 0.65, mod(y - 0.55, 1.75) - 0.875);
      float bar = smoothstep(0.012, 0.022, min(abs(q.x), abs(q.y - 0.12)));
      vec3 warm = mix(vec3(1.0, 0.60, 0.26), vec3(0.45, 0.75, 1.0), step(0.78, hash2(id + 4.0)));
      return on > 0.42 ? warm * (0.7 + 1.5 * hash2(id + 9.0)) * bar * (0.6 + 0.6 * smoothstep(0.5, -0.4, q.y)) : vec3(0.012, 0.018, 0.035);
    }
    if (y < 2.55 && x > front + 0.27) {
      vec3 tone = mix(vec3(1.0, 0.66, 0.36), neon(hash1(cell * 2.0 + side)), 0.45);
      float shelf = step(0.06, mod(y, 0.42)) * (0.35 + 0.65 * hash2(floor(vec2(z * 7.0, y / 0.42)) + cell));
      return tone * (0.7 + 1.5 * shelf) * smoothstep(0.02, 0.05, abs(mod(z, 1.4) - 0.7));
    }
    if (abs(y - 2.85) < 0.035 && x < front - 0.68) return neon(hash1(cell * 6.0 + side * 2.0)) * 5.0;
  }
  return vec3(0);
}
vec3 local_light(vec3 p, vec3 n) {
  // แสงจากป้ายและหน้าร้านของตึกใกล้ๆ
  vec3 sum = vec3(0);
  float cell = floor(p.z / BLOCK);
  for (int i = -1; i <= 1; ++i) for (int k = 0; k < 2; ++k) {
    float c = cell + float(i), side = k == 0 ? 1.0 : -1.0, front = 4.7 + 0.5 * hash1(c + side * 3.0);
    vec3 at = vec3(side * (front - 0.8), F + 4.6 + 2.6 * hash1(c * 5.0 + side), (c + 0.5) * BLOCK + (hash1(c * 9.0 + side * 2.0) - 0.5) * 2.4) - p;
    float r = dot(at, at);
    sum += neon(hash1(c + side * 5.0)) * 3.2 * max(dot(n, at / sqrt(r)) * 0.7 + 0.3, 0.0) / (0.8 + r);
    at = vec3(side * (front - 0.1), F + 1.4, (c + 0.5) * BLOCK) - p;
    r = dot(at, at);
    sum += mix(vec3(1.0, 0.66, 0.36), neon(hash1(c * 2.0 + side)), 0.45) * 2.2 * max(dot(n, at / sqrt(r)) * 0.7 + 0.3, 0.0) / (0.8 + r);
  }
  for (int k = 0; k < 4; ++k) {
    vec3 at = vec3(k < 2 ? 2.45 : -2.45, F + 4.0, (floor((p.z + 3.0) / 9.0) + float(k & 1) - 0.0) * 9.0 - 3.0 + 4.5 - 9.0 * float(k & 1)) - p;
    float r = dot(at, at);
    sum += vec3(1.0, 0.70, 0.40) * 3.0 * max(dot(n, at / sqrt(r)), 0.0) / (1.0 + r);
  }
  return sum;
}
vec3 plain(vec3 p, vec3 n, float m) {
  vec3 base = vec3(0.10);
  if (m < 2.5) base = vec3(0.15, 0.15, 0.16) * (0.7 + 0.5 * noise(p * 60.0)) * (m > 1.5 ? 1.5 * (0.6 + 0.4 * step(0.02, min(mod(p.x, 0.5), mod(p.z, 0.5)))) : 1.0);
  else if (m < 3.5) {
    float cell = floor(p.z / BLOCK);
    base = mix(vec3(0.20, 0.13, 0.12), vec3(0.16, 0.18, 0.22), hash1(cell * 1.7 + sign(p.x)));
    vec2 q = vec2(p.z + 0.11 * mod(floor(p.y / 0.075), 2.0), p.y) / vec2(0.22, 0.075);
    vec2 f = abs(fract(q) - 0.5);
    base *= 0.6 + 0.4 * smoothstep(0.5, 0.45, f.x) * smoothstep(0.5, 0.42, f.y) + 0.3 * (hash2(floor(q)) - 0.5);
  }
  if (snow > 0.0 && n.y > 0.4 && m < 7.5)
    base = mix(base, vec3(0.72, 0.75, 0.82), snow * (m < 1.5 ? smoothstep(0.30, 0.55, fbm(vec3(p.xz * 1.7, 4.0), 4) + 0.10 * abs(p.x)) : 0.95));
  return base * (local_light(p, n) + vec3(0.075, 0.05, 0.13)) * occlusion(p, n) + emission(p, m, n);
}
vec3 fog(vec3 color, float t, float y) { return mix(mix(vec3(0.20, 0.06, 0.21), vec3(0.21, 0.13, 0.22), gloom), color, exp(-(0.019 + 0.018 * max(rain, snow)) * t)); }
vec3 shade(vec3 p, vec3 n, vec3 rd, float m, float t) {
  vec3 color = plain(p, n, m);
  if (m < 2.5) {
    // พื้นเปียกสะท้อนแสงป้าย
    float wet = m < 1.5 ? smoothstep(0.30, 0.58, fbm(vec3(p.xz * 0.75, 2.0), 4) + 0.35 * rain) : 0.35 + 0.4 * rain;
    wet *= 1.0 - 0.75 * snow;
    float rough = mix(0.11, 0.008, wet);
    vec3 offset = vec3(hash1(seed + 2.0) - 0.5, 0, hash1(seed + 3.0) - 0.5) * 2.0 * rough + vec3(noise(p * 25.0) - 0.5, 0, noise(p * 25.0 + 7.0) - 0.5) * 0.03;
    vec3 r = reflect(rd, normalize(n + offset));
    r.y = abs(r.y);
    vec2 hit = march(p + n * 0.01, r, 60.0);
    vec3 q = p + r * hit.x;
    vec3 seen = hit.x < 0.0 ? sky(r) : fog(plain(q, normal_at(q, 0.003), hit.y), hit.x, q.y);
    float fresnel = 0.04 + 0.96 * pow(1.0 - max(dot(-rd, n), 0.0), 5.0);
    color = color * mix(1.0, 0.55, wet) + seen * mix(0.25, 1.0, wet) * (fresnel + 0.10);
  }
  return fog(color, t, p.y);
}
)";

const std::vector<SceneStyle>& styles() {
  static const std::vector<SceneStyle> all = {
      {L"ในห้อง", kRoom,
       {Eigen::Vector3f(0.80f, 0.31f, 0.52f).normalized(), {3.9f, 3.35f, 2.65f}, Eigen::Vector3f(-0.75f, 0.45f, -0.75f).normalized(), {1.5f, 0.85f, 0.42f}, 0.92f},
       {.wind = 0.40f, .lightning = 0.35f, .window = true}, 0.80f},
      {L"กลางแจ้ง", kOutdoor,
       {Eigen::Vector3f(-0.55f, 0.62f, 0.56f).normalized(), {4.3f, 3.75f, 2.95f}, Eigen::Vector3f(0.70f, 0.50f, -0.70f).normalized(), {0.55f, 0.75f, 1.05f}, 0.72f},
       {.wind = 1, .rain = 1, .snow = 1, .lightning = 1, .foliage = true}, 0.90f},
      {L"อวกาศ", kSpace,
       {Eigen::Vector3f(0.66f, 0.42f, 0.62f).normalized(), {4.4f, 4.2f, 3.9f}, Eigen::Vector3f(-0.70f, 0.35f, -0.62f).normalized(), {0.50f, 1.15f, 2.4f}, 0.95f},
       {.weightless = true}, 0},
      {L"เมืองกลางคืน", kCity,
       {Eigen::Vector3f(-0.62f, 0.45f, 0.64f).normalized(), {2.1f, 1.45f, 1.35f}, Eigen::Vector3f(0.80f, 0.25f, -0.55f).normalized(), {0.30f, 1.7f, 2.6f}, 1.15f},
       {.wind = 0.9f, .rain = 1, .snow = 1, .lightning = 1}, 0.15f},
      future_scene(), dinosaur_scene(), roman_scene(), egypt_scene(), underwater_scene(),
      castle_scene(), japan_scene(), crystal_scene(), volcano_scene(), thai_scene(),
  };
  return all;
}

void set(const GpuProgram& program, const char* name, const Eigen::Vector3f& value) {
  glUniform3fv(program.at(name), 1, value.data());
}

}  // namespace

SceneView::SceneView(cv::Size size)
    : image_(GL_RGBA16F, size, 7),
      preview_(GL_RGBA16F, cv::Size((size.width + kPreviewScale - 1) / kPreviewScale, (size.height + kPreviewScale - 1) / kPreviewScale), 1),
      target_({&image_}),
      preview_target_({&preview_}),
      rows_(std::max(1, size.height / 20)) {
  glCreateQueries(GL_TIME_ELAPSED, 1, &timer_);
  glTextureParameteri(image_.id(), GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
}

SceneRenderer::SceneRenderer() : programs_(styles().size()) {
  glCreateVertexArrays(1, &empty_array_);
}

SceneRenderer::~SceneRenderer() { glDeleteVertexArrays(1, &empty_array_); }

std::size_t SceneRenderer::count() { return styles().size(); }

std::wstring SceneRenderer::name(std::size_t index) { return styles().at(index).name; }

bool SceneRenderer::has_weather(std::size_t index) { return styles().at(index).air.wind > 0; }

SceneLight SceneRenderer::light() const {
  const SceneStyle& style = styles()[scene_];
  const float lost = style.daylight * std::min(1.0f, 1.25f * weather(weather_).gloom);
  SceneLight light = style.light;
  light.key_color = (light.key_color * (1 - lost) + Eigen::Vector3f(0.75f, 0.85f, 1.0f) * 0.9f * lost).eval();
  light.rim_color *= 1 - 0.5f * lost;
  light.exposure *= 1 + 0.35f * lost;
  return light;
}

Air SceneRenderer::air() const {
  Air air = styles()[scene_].air;
  const Weather& now = weather(weather_);
  air.wind *= now.wind;
  air.rain *= now.rain;
  air.snow *= now.snow;
  if (!now.lightning) air.lightning = 0;
  if (air.window) air.outside = {now.rain, now.snow};
  return air;
}

std::shared_ptr<const GpuProgram> SceneRenderer::compile(std::size_t index) {
  return std::make_shared<const GpuProgram>(kVertex, (std::string(kCommon) + styles().at(index).shader).c_str());
}

void SceneRenderer::select(std::size_t scene, std::size_t weather) {
  scene_ = scene;
  weather_ = weather;
  if (!ready(scene)) add(scene, compile(scene));
  if (!environments_.contains({scene, weather})) render_environment();
}

void SceneRenderer::use(const GpuProgram& program, const Eigen::Vector3f& eye) const {
  const SceneLight now = light();
  program.use();
  set(program, "eye", eye);
  set(program, "sun", now.key_direction);
  set(program, "sun_color", now.key_color);
  const Weather& outside = weather(weather_);
  glUniform1f(program.at("gloom"), outside.gloom);
  glUniform1f(program.at("rain"), outside.rain);
  glUniform1f(program.at("snow"), outside.snow);
}

void SceneRenderer::render_environment() {
  constexpr int kPasses = 6;
  const GpuProgram& program = *programs_[scene_];
  std::unique_ptr<GpuTexture>& kept = environments_[{scene_, weather_}];
  kept = std::make_unique<GpuTexture>(GL_RGBA16F, kEnvironmentSize, 9);
  const GpuTexture& environment = *kept;
  glTextureParameteri(environment.id(), GL_TEXTURE_WRAP_S, GL_REPEAT);
  glTextureParameteri(environment.id(), GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
  const GpuTarget target({&environment});
  use(program, {0, 0.25f, 0});
  glUniform2f(program.at("pixel"), 1.0f / kEnvironmentSize.width, 1.0f / kEnvironmentSize.height);
  glUniform1i(program.at("panorama"), 1);
  target.bind();
  glBindVertexArray(empty_array_);
  glDisable(GL_DEPTH_TEST);
  glEnable(GL_BLEND);
  glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
  for (int i = 0; i < kPasses; ++i) {
    glUniform1i(program.at("sample_index"), i);
    glDrawArrays(GL_TRIANGLES, 0, 3);
  }
  glDisable(GL_BLEND);
  glGenerateTextureMipmap(environment.id());
}

void SceneRenderer::render_preview(const GpuProgram& program, SceneView& view) {
  const cv::Size small = view.preview_.size(), size = view.image_.size();
  glUniform2f(program.at("pixel"), 1.0f / static_cast<float>(small.width), 1.0f / static_cast<float>(small.height));
  glUniform1i(program.at("sample_index"), 0);
  view.preview_target_.bind();
  glDrawArrays(GL_TRIANGLES, 0, 3);
  glBlitNamedFramebuffer(view.preview_target_.id(), view.target_.id(), 0, 0, small.width, small.height, 0, 0, size.width, size.height,
                         GL_COLOR_BUFFER_BIT, GL_LINEAR);
}

// ขยายหรือย่อแถบให้ใช้เวลาใกล้ kFrameBudget โดยไม่รอผลจับเวลาที่ยังไม่มา
void SceneRenderer::pace(SceneView& view) {
  if (!view.timing_) return;
  GLint ready = GL_FALSE;
  glGetQueryObjectiv(view.timer_, GL_QUERY_RESULT_AVAILABLE, &ready);
  if (!ready) return;
  GLuint64 nanoseconds = 0;
  glGetQueryObjectui64v(view.timer_, GL_QUERY_RESULT, &nanoseconds);
  view.timing_ = false;
  const double change = std::clamp(kFrameBudget * 1e6 / static_cast<double>(std::max<GLuint64>(nanoseconds, 1)), 0.25, 1.4);
  const int height = view.image_.size().height;
  view.rows_ = std::clamp(cvRound(change * view.rows_), std::max(1, height / 100), std::max(1, height / 4));
}

void SceneRenderer::render(SceneView& view, const Eigen::Matrix4f& clip, const Eigen::Vector3f& eye) {
  if (view.scene_ != scene_ || view.weather_ != weather_ || !clip.isApprox(view.clip_, 1e-6f)) {
    view.samples_ = -1;
    view.row_ = 0;
  }
  view.scene_ = scene_;
  view.weather_ = weather_;
  view.clip_ = clip;
  if (view.samples_ >= kMaxSamples) return;

  const cv::Size size = view.image_.size();
  const GpuProgram& program = *programs_.at(scene_);
  const Eigen::Matrix4f unproject = clip.inverse();
  use(program, eye);
  glUniformMatrix4fv(program.at("unproject"), 1, GL_FALSE, unproject.data());
  glUniform1i(program.at("panorama"), 0);
  glBindVertexArray(empty_array_);
  glDisable(GL_DEPTH_TEST);
  if (view.samples_ < 0) {
    render_preview(program, view);
    view.samples_ = 0;
  } else {
    pace(view);
    glUniform2f(program.at("pixel"), 1.0f / static_cast<float>(size.width), 1.0f / static_cast<float>(size.height));
    glUniform1i(program.at("sample_index"), view.samples_);
    view.target_.bind();
    const int rows = std::min(view.rows_, size.height - view.row_);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, view.row_, size.width, rows);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    const bool time = !view.timing_ && rows == view.rows_;
    if (time) glBeginQuery(GL_TIME_ELAPSED, view.timer_);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    if (time) glEndQuery(GL_TIME_ELAPSED);
    view.timing_ |= time;
    glDisable(GL_BLEND);
    glDisable(GL_SCISSOR_TEST);
    view.row_ += rows;
    if (view.row_ == size.height) {
      view.row_ = 0;
      ++view.samples_;
    }
  }
  glGenerateTextureMipmap(view.image_.id());
}

}  // namespace cloneface
