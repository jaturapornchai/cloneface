#include "live_face/scene_style.h"

namespace cloneface {
namespace {

constexpr char kShader[] = R"(
float entrance(vec3 ro, vec3 rd) { return 0.0; }
const int N = 12;
// กลุ่มผลึก: ตำแหน่งโคนกับขนาด, แกนหลักกับเลขสี
const vec4 K[N] = vec4[](vec4(-4.3, F, -7.6, 1.25), vec4(4.5, F, -9.6, 1.55), vec4(2.3, F, -3.1, 0.44), vec4(-2.35, F, -3.5, 0.40),
  vec4(-3.6, F, -17.0, 2.1), vec4(6.0, F, -18.5, 2.0), vec4(-8.6, F, -3.0, 1.3), vec4(8.6, F, -2.6, 1.3),
  vec4(-10.2, 1.3, -12.0, 1.2), vec4(10.2, 1.7, -11.5, 1.1), vec4(0.8, F, -22.0, 2.3), vec4(-9.6, F, -8.5, 1.4));
const vec4 D[N] = vec4[](vec4(0.25, 1, 0.1, 0), vec4(-0.2, 1, 0.05, 1), vec4(0.3, 1, 0.1, 2), vec4(-0.3, 1, 0.15, 1),
  vec4(-0.1, 1, 0.2, 2), vec4(0.1, 1, 0.2, 0), vec4(0.3, 1, 0.1, 1), vec4(-0.3, 1, 0.1, 2),
  vec4(1.0, 0.45, 0.3, 1), vec4(-1.0, 0.1, 0.3, 0), vec4(0.0, 1, 0.3, 1), vec4(0.5, 1, 0.0, 0));
const vec3 HOLE[3] = vec3[](vec3(-4.6, 4.2, -12.0), vec3(5.4, 4.0, -14.5), vec3(0.6, 3.5, -20.0));
const vec3 FALL[3] = vec3[](vec3(0.20, -1.0, 0.10), vec3(-0.24, -1.0, 0.08), vec3(0.05, -1.0, 0.16));
vec3 tint(int i) { int c = int(D[i].w); return c == 0 ? vec3(0.46, 0.10, 1.0) : c == 1 ? vec3(0.03, 0.42, 1.0) : vec3(1.0, 0.10, 0.52); }
float pool(vec2 p) { return length((p - vec2(0.3, -8.6)) / vec2(5.6, 5.2)) - 1.0 + 0.45 * (noise(vec3(p * 0.7, 3.0)) - 0.5); }
float ceiling_y(vec2 p) {
  vec2 q = (p - vec2(0, -7)) / vec2(12.0, 19.0);
  return 4.4 * sqrt(max(1.0 - dot(q, q), 0.02));
}
float cluster(vec3 p, int i) {
  vec3 c = K[i].xyz;
  float s = K[i].w, bound = length(p - c) - s * 2.35;
  if (bound > 0.25) return bound;
  vec3 axis = normalize(D[i].xyz);
  float d = 1e9;
  for (int j = 0; j < 7; ++j) {
    float k = float(i * 7 + j);
    vec3 dir = normalize(axis + (j == 0 ? 0.15 : 1.7) * (vec3(hash1(k * 1.7), hash1(k * 2.9), hash1(k * 4.1)) - 0.5));
    float len = s * (j == 0 ? 1.95 : 0.55 + 1.0 * hash1(k * 5.3));
    float r = len * (0.095 + 0.05 * hash1(k * 6.7));
    vec3 q = p - c - (vec3(hash1(k * 8.1), 0.5, hash1(k * 9.3)) - 0.5) * s * (j == 0 ? 0.1 : 0.85);
    float y = dot(q, dir);
    vec3 u = normalize(cross(dir, vec3(0.36, 0.48, 0.8))), v = cross(dir, u);
    vec2 h = abs(vec2(dot(q, u), dot(q, v)));
    float hex = max(h.x * 0.866 + h.y * 0.5, h.y);
    float sd = max(hex - r, dot(vec2(hex, y - len), vec2(0.86, 0.51)));
    d = min(d, max(sd, -y - 0.25));
  }
  return d;
}
// หินย้อย (hang = 1) และหินงอก (hang = 0)
float drips(vec3 p, float hang) {
  float cell = hang > 0.5 ? 1.9 : 2.3;
  vec2 id = floor(p.xz / cell), local = p.xz - (id + 0.5) * cell;
  float h = hash2(id + hang * 31.0);
  float limit = cell * 0.5 - max(abs(local.x), abs(local.y)) + 0.12;
  local += (vec2(hash2(id + 5.3), hash2(id + 8.9)) - 0.5) * cell * 0.45;
  vec2 mid = p.xz - local;
  float len = (0.35 + 2.1 * h * h) * step(0.35, fract(h * 7.3));
  if (hang < 0.5) len *= 0.7 * smoothstep(5.0, 7.0, length(mid)) * step(0.3, pool(mid));
  if (len < 0.05) return limit;
  float base = hang > 0.5 ? ceiling_y(mid) - 0.25 : F;
  float y = hang > 0.5 ? base - p.y : p.y - base;
  float w = (0.10 + 0.15 * len) * clamp(1.0 - y / len, 0.0, 1.6) * (1.0 + 0.22 * sin(y * 11.0 + h * 40.0));
  return min(max(length(local) - w, y - len) * 0.75, limit);
}
float spike(vec3 p, vec2 at, float tip, float w) {
  float side = length(p.xz - at) - w * 1.8;
  if (side > 0.2) return side * 0.7;
  float len = ceiling_y(at) - tip, y = ceiling_y(at) - p.y;
  float r = w * clamp(1.0 - y / len, 0.0, 1.5) * (1.0 + 0.16 * sin(y * 9.0 + at.x * 7.0));
  return max(length(p.xz - at) - r, y - len) * 0.7;
}
// เกล็ดผลึกเล็กบนพื้น
float bits(vec3 p) {
  vec2 id = floor(p.xz / 1.5), local = p.xz - (id + 0.5) * 1.5;
  float h = hash2(id + 77.0), limit = 0.75 - max(abs(local.x), abs(local.y)) + 0.1;
  vec2 mid = p.xz - local;
  if (h < 0.55 || length(mid) < 3.4 || pool(mid) < 0.1) return limit;
  local += (vec2(hash2(id + 1.3), hash2(id + 2.9)) - 0.5) * 0.6;
  vec3 q = vec3(local.x, p.y - F, local.y);
  float d = 1e9;
  for (int j = 0; j < 3; ++j) {
    float k = h * 91.0 + float(j) * 7.0;
    vec3 dir = normalize(vec3(hash1(k) - 0.5, 0.7, hash1(k + 2.0) - 0.5));
    float y = dot(q, dir), len = 0.12 + 0.34 * hash1(k + 4.0) * h;
    float side = length(q - dir * y);
    d = min(d, max(max(side - len * 0.17, dot(vec2(side, y - len), vec2(0.86, 0.51))), -y));
  }
  return min(d, limit);
}
vec2 map(vec3 p) {
  float wall = (1.0 - length((p - vec3(0, 0, -7)) / vec3(12.0, 4.4, 19.0))) * 4.4;
  if (wall < 2.6) {
    float n1 = 1.0 - abs(noise(p * 0.55) * 2.0 - 1.0);
    wall -= 1.25 * n1 * n1 + 0.45 * noise(p * 1.5) + 0.13 * noise(p * 4.3) - 0.25;
  }
  vec2 d = vec2(wall * 0.75, 1.0);
  float r = length(p.xz), m = pool(p.xz);
  float h = F + smoothstep(2.0, 4.0, r) * (0.16 * noise(vec3(p.xz * 1.1, 0.0)) + 0.05 * noise(vec3(p.xz * 3.7, 1.0)) - 0.05);
  h = mix(h, F - 0.35, smoothstep(0.02, -0.12, m));
  d = add(d, (p.y - h) * 0.7, 1.0);
  d = add(d, p.y - F + 0.05, 2.0);
  if (p.y > 0.6) {
    float tips = min(spike(p, vec2(-4.3, -9.0), 1.25, 0.85), spike(p, vec2(3.0, -12.0), 1.85, 0.62));
    tips = min(tips, min(spike(p, vec2(-1.7, -14.0), 2.05, 0.6), spike(p, vec2(6.0, -10.5), 1.45, 0.75)));
    tips = min(tips, min(spike(p, vec2(-5.4, -10.8), 2.0, 0.45), spike(p, vec2(2.2, -16.5), 1.9, 0.7)));
    tips = min(tips, min(spike(p, vec2(3.9, -11.6), 2.3, 0.35), spike(p, vec2(-3.6, -9.6), 2.2, 0.35)));
    if (tips < 0.25) tips += 0.08 * (noise(p * 3.0) - 0.5);
    d = add(d, min(tips, drips(p, 1.0)), 4.0);
  }
  if (p.y < 0.4 && r > 4.5) d = add(d, drips(p, 0.0), 4.0);
  for (int i = 0; i < N; ++i) d = add(d, cluster(p, i), 10.0 + float(i));
  if (p.y < F + 0.5) d = add(d, bits(p), 3.0);
  return d;
}
vec3 haze() { return vec3(0.016, 0.012, 0.042); }
// แสงฟุ้งรอบผลึกกับลำแสงจากช่องบน
vec3 air(vec3 ro, vec3 rd, float far) {
  vec3 sum = vec3(0);
  for (int i = 0; i < N; ++i) {
    vec3 c = K[i].xyz + normalize(D[i].xyz) * K[i].w * 0.8 - ro;
    float t = clamp(dot(c, rd), 0.0, far), s = K[i].w;
    vec3 off = c - rd * t;
    sum += tint(i) * 0.075 * s / (1.0 + 2.2 * dot(off, off) / (s * s)) * (s > 0.5 ? 1.0 : 0.4);
  }
  for (int i = 0; i < 3; ++i) {
    vec3 dir = normalize(FALL[i]), w = ro - HOLE[i];
    float b = dot(rd, dir), d = dot(rd, w), e = dot(dir, w), den = max(1.0 - b * b, 0.03);
    float t = (b * e - d) / den, s = (e - b * d) / den;
    vec3 off = w + rd * t - dir * s;
    float R = 0.55 + 0.09 * max(s, 0.0);
    float glow = exp(-dot(off, off) / (R * R)) * smoothstep(-R, R, t) * smoothstep(-R, R, far - t) * smoothstep(-0.5, 1.0, s);
    if (glow < 0.004) continue;
    float streak = 0.35 + 1.3 * noise(off * 3.4 + vec3(float(i) * 9.0));
    sum += vec3(0.34, 0.52, 0.85) * 0.30 * glow * streak / sqrt(den);
    // ละอองฝุ่นวิบวับในลำแสง
    vec2 g = vec2(atan(rd.x, -rd.z), rd.y) * 190.0, f = fract(g) - 0.5;
    if (hash2(floor(g) + float(i)) > 0.993) sum += vec3(1.0, 1.4, 2.0) * glow * exp(-dot(f, f) * 30.0);
  }
  return sum;
}
vec3 sky(vec3 rd) { return haze() + air(eye, rd, 30.0); }
vec3 surf(vec3 p, vec3 n, vec3 rd, float m, float t) {
  vec3 refl = reflect(rd, n);
  if (m > 2.5 && m < 3.5) {
    float h = hash2(floor(p.xz / 1.5) + 3.0);
    vec3 c = h < 0.33 ? vec3(0.46, 0.10, 1.0) : h < 0.66 ? vec3(0.03, 0.42, 1.0) : vec3(1.0, 0.10, 0.52);
    float facet = 0.25 + pow(abs(dot(n, normalize(vec3(0.75, 0.30, 0.55)))), 3.0) + 0.5 * max(n.y, 0.0);
    return c * facet * (1.5 - 2.5 * clamp(p.y - F, 0.0, 0.4)) + 0.8 * pow(max(dot(refl, normalize(vec3(-0.4, 0.7, 0.6))), 0.0), 20.0);
  }
  if (m > 9.0) {
    int i = int(m - 9.5);
    float s = K[i].w, g = clamp(length(p - K[i].xyz) / (s * 2.0), 0.0, 1.0);
    vec3 c = tint(i), inside = (p + rd * 0.22 * s) / s;
    float cloud = fbm(inside * vec3(4.0, 2.2, 4.0), 4);
    vec3 cell = floor(vec3(dot(inside, vec3(3.3, 1.1, 0.8)), dot(inside, vec3(-1.0, 0.7, 3.1)), dot(inside, vec3(0.7, 2.2, -1.6))));
    float plane = hash1(dot(cell, vec3(12.7, 41.3, 7.9)));
    float facet = 0.14 + 1.1 * pow(abs(dot(n, normalize(vec3(0.75, 0.30, 0.55)))), 3.0) + 0.45 * max(n.y, 0.0);
    float fres = pow(1.0 - max(dot(-rd, n), 0.0), 3.0);
    vec3 color = c * (0.06 + 1.5 * pow(1.0 - g, 2.0) + 1.0 * smoothstep(0.42, 0.75, cloud) + 0.55 * plane * plane) * facet;
    color += mix(c, vec3(1), 0.55) * (0.45 * step(0.84, plane) * (1.0 - 0.6 * g) + 1.5 * smoothstep(0.64, 0.84, cloud) * (1.0 - g));
    color += mix(c, vec3(1), 0.35) * (fres * 0.9 + 3.0 * pow(max(dot(refl, normalize(vec3(-0.4, 0.7, 0.6))), 0.0), 30.0));
    return color;
  }
  float grain = fbm(p * 2.3, 5);
  vec3 base = mix(vec3(0.050, 0.043, 0.070), vec3(0.085, 0.062, 0.078), smoothstep(0.4, 0.65, noise(p * 0.8))) * (0.35 + 1.3 * grain);
  base *= 0.85 + 0.15 * smoothstep(0.35, 0.65, noise(vec3(p.x * 0.5, p.y * 5.0 + 1.5 * noise(p * 1.3), p.z * 0.5)));
  base *= 0.75 + 0.5 * noise(p * 34.0);
  float stone = smoothstep(0.60, 0.70, noise(p * 6.5));
  base = mix(base, vec3(0.13, 0.11, 0.17) * (0.4 + grain), stone * 0.6);
  if (p.y < F + 0.25 && n.y > 0.6) {
    float lump = noise(p * 6.5), e = 0.04;
    n = normalize(n + vec3(lump - noise((p + vec3(e, 0, 0)) * 6.5), 0.0, lump - noise((p + vec3(0, 0, e)) * 6.5)) * 2.2);
    base *= 1.45;
  }
  n = normalize(n + 0.6 * (vec3(noise(p * 11.0), noise(p * 11.0 + 7.0), noise(p * 11.0 + 13.0)) - 0.5));
  refl = reflect(rd, n);
  float wet = smoothstep(0.45, 0.7, noise(p * 1.1 + 4.0));
  float ao = occlusion(p, n);
  vec3 diffuse = vec3(0.14, 0.12, 0.28) * (0.6 + 0.4 * n.y) + vec3(0.50, 0.40, 0.95) * pow(max(dot(n, normalize(vec3(-0.35, 0.65, 0.65))), 0.0), 2.0), spec = vec3(0);
  for (int i = 0; i < N; ++i) {
    float s = K[i].w;
    vec3 l = K[i].xyz + normalize(D[i].xyz) * s * 0.9 - p;
    float r2 = dot(l, l);
    l *= inversesqrt(r2);
    vec3 c = tint(i) * s * s / (1.0 + 0.35 * r2);
    diffuse += c * 2.6 * max(dot(n, l) * 0.8 + 0.2, 0.0);
    spec += c * pow(max(dot(refl, l), 0.0), n.y > 0.7 ? 9.0 : 30.0);
  }
  for (int i = 0; i < 3; ++i) {
    vec3 dir = normalize(FALL[i]), w = p - HOLE[i];
    vec3 off = w - dir * dot(w, dir);
    diffuse += vec3(0.8, 1.3, 2.4) * exp(-dot(off, off) / 1.6) * max(dot(n, -dir), 0.0) * 1.6;
  }
  if (m > 3.5) {
    base *= vec3(1.9, 1.7, 2.0) * (0.75 + 0.5 * noise(p * vec3(8.0, 1.2, 8.0)));
    wet = 1.0;
    spec += vec3(0.25, 0.45, 0.8) * pow(1.0 - max(dot(-rd, n), 0.0), 3.0);
  }
  vec3 color = base * diffuse * ao + spec * (0.06 + 0.55 * wet) * ao;
  // เกล็ดแร่ระยิบ
  color += vec3(0.9, 1.0, 1.4) * step(0.995, hash3(floor(p * 38.0))) * (spec + 0.12) * exp(-0.1 * t);
  for (int i = 0; i < 3; ++i) color += vec3(0.9, 1.5, 2.8) * smoothstep(0.75, 0.3, length(p.xz - HOLE[i].xz) + 2.2 * (noise(p * 2.0) - 0.5)) * step(2.4, p.y);
  return color;
}
vec3 shade(vec3 p, vec3 n, vec3 rd, float m, float t) {
  vec3 color;
  if (m > 1.5 && m < 2.5) {
    // น้ำนิ่ง สะท้อนผนังกับผลึก
    float e = 0.04;
    vec3 q = vec3(p.xz * 1.6, 0.0);
    float a = noise(q);
    n = normalize(vec3(a - noise(q + vec3(e, 0, 0)), 1.6, a - noise(q + vec3(0, e, 0))));
    vec3 r = reflect(rd, n);
    r.y = abs(r.y);
    vec3 from = p + vec3(0, 0.02, 0);
    vec2 hit = march(from, r, 45.0);
    vec3 mirror = hit.x < 0.0 ? haze() : surf(from + r * hit.x, normal_at(from + r * hit.x, 0.004), r, hit.y, hit.x);
    mirror += air(from, r, hit.x < 0.0 ? 30.0 : hit.x);
    float fresnel = 0.25 + 0.75 * pow(1.0 - max(dot(-rd, n), 0.0), 4.0);
    float edge = smoothstep(-0.35, 0.0, pool(p.xz));
    color = mirror * fresnel * 0.95 + mix(vec3(0.002, 0.012, 0.030), vec3(0.01, 0.05, 0.07), edge);
  } else color = surf(p, n, rd, m, t);
  color = mix(haze(), color, exp(-0.018 * t));
  return color + air(p - rd * t, rd, t);
}
)";

}  // namespace

const SceneStyle& crystal_scene() {
  static const SceneStyle style = {
      L"ถ้ำคริสตัล", kShader,
      {Eigen::Vector3f(-0.50f, 0.55f, 0.67f).normalized(), {3.0f, 2.8f, 3.3f}, Eigen::Vector3f(0.70f, 0.30f, -0.65f).normalized(), {2.3f, 0.7f, 2.6f}, 0.90f},
      {}, 0.0f};
  return style;
}

}  // namespace cloneface
