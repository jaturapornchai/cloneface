#include "live_face/scene_style.h"

namespace cloneface {
namespace {

constexpr char kShader[] = R"(
float entrance(vec3 ro, vec3 rd) { return 0.0; }
// ระยะถึงแม่น้ำลาวาในแนวราบ ติดลบคืออยู่ในร่อง
float river(vec2 p) {
  float a = abs(p.y + 10.0 - 2.0 * sin(p.x * 0.23 + 0.8) - 0.6 * sin(p.x * 0.71)) * 0.85 - 1.7 - 0.45 * sin(p.x * 0.43);
  float b = max(abs(p.x + 7.5 + 2.4 * sin(p.y * 0.16 + 1.0) + 0.7 * sin(p.y * 0.53)) - 1.0, p.y + 9.0);
  float c = max(abs(p.x - 10.5 - 2.0 * sin(p.y * 0.19)) - 0.95, p.y - 7.0);
  float d = max(abs(p.x - 4.3 - 0.9 * sin(p.y * 0.8)) - 0.55, p.y + 4.4) + 0.5 * noise(vec3(p * 1.6, 0.0)) - 0.2;
  return min(min(a, b), min(c, d));
}
float ground(vec2 p, float rv) {
  float r = length(p);
  float h = F + smoothstep(1.9, 3.4, r) * (0.20 * (noise(vec3(p * 0.9, 1.0)) - 0.45) + 0.07 * noise(vec3(p * 3.1, 2.0)));
  h += 0.13 * smoothstep(1.0, 0.3, rv) * smoothstep(0.0, 0.3, rv) * noise(vec3(p * 1.7, 4.0));
  return max(h, F - 0.07) - 0.30 * smoothstep(0.2, -0.2, rv);
}
vec4 hexcell(vec2 p) {
  const vec2 s = vec2(1.0, 1.7320508);
  vec4 c = floor(vec4(p, p - vec2(0.5, 1.0)) / s.xyxy) + 0.5;
  vec4 h = vec4(p - c.xy * s, p - (c.zw + 0.5) * s);
  return dot(h.xy, h.xy) < dot(h.zw, h.zw) ? vec4(h.xy, c.xy) : vec4(h.zw, c.zw + 0.5);
}
// กลุ่มเสาหินหกเหลี่ยม
vec2 columns(vec3 p, vec2 at, float R, float H, vec2 d) {
  float bound = max(length(p.xz - at) - R - 0.5, p.y - F - H * 1.2);
  if (bound > 0.2) return add(d, bound, 3.0);
  const float S = 0.78;
  vec4 hx = hexcell(p.xz / S);
  vec2 mid = p.xz - hx.xy * S;
  float q = 1.0 - length(mid - at) / R;
  float top = q > 0.0 ? F + H * pow(q, 0.55) * (0.45 + 0.7 * hash2(hx.zw)) : F - 2.0;
  vec2 a = abs(hx.xy);
  float hex = max(dot(a, vec2(0.5, 0.8660254)), a.x) * S;
  float col = max(hex - S * 0.44, p.y - top + 0.06 * (hex / S) + 0.04 * noise(p * 5.0));
  if (abs(col) < 0.1) col += 0.014 * noise(p * vec3(11.0, 3.0, 11.0));
  return add(d, min(col, S * 0.56 - hex) * 0.92, 3.0);
}
float boulder(vec3 p, vec3 at, float s, float near) {
  float d = length((p - at) * vec3(1.0, 1.35, 1.1)) - s;
  if (d < s * 0.6) d += s * 0.85 * (fbm(p * 2.2 / s, 3) - 0.45);
  return min(near, d * 0.65);
}
vec2 map(vec3 p) {
  float rv = river(p.xz);
  vec2 d = vec2((p.y - ground(p.xz, rv)) * mix(0.6, 1.9, smoothstep(7.0, 30.0, length(p.xz))), 1.0);
  d = add(d, p.y - F + 0.13 - 0.03 * noise(vec3(p.xz * 2.5, 0.0)), 2.0);
  d = columns(p, vec2(-6.4, -16.5), 3.6, 3.5, d);
  d = columns(p, vec2(8.0, -15.5), 3.4, 3.0, d);
  d = columns(p, vec2(-13.5, -1.0), 3.2, 2.6, d);
  d = columns(p, vec2(14.5, 1.0), 3.0, 2.4, d);
  d = columns(p, vec2(15.0, -27.0), 5.0, 4.0, d);
  d = columns(p, vec2(-16.0, -28.0), 5.5, 4.4, d);
  float rock = boulder(p, vec3(-2.7, F + 0.05, -3.4), 0.42, 1e9);
  rock = boulder(p, vec3(-3.3, F, -2.7), 0.22, rock);
  rock = boulder(p, vec3(2.5, F, -2.8), 0.27, rock);
  rock = boulder(p, vec3(5.2, F + 0.1, -7.0), 0.6, rock);
  rock = boulder(p, vec3(-4.8, F + 0.15, -6.8), 0.75, rock);
  rock = boulder(p, vec3(-7.6, F, 3.0), 0.9, rock);
  rock = boulder(p, vec3(7.4, F, 3.6), 0.8, rock);
  d = add(d, rock, 4.0);
  return d;
}
vec3 haze() { return mix(vec3(0.30, 0.085, 0.045), mix(vec3(0.16, 0.13, 0.13), vec3(0.45, 0.42, 0.44), snow), min(gloom * 1.2, 1.0)); }
vec3 embers(vec3 rd, float far) {
  vec3 sum = vec3(0);
  vec2 a = vec2(atan(rd.x, -rd.z), rd.y / max(length(rd.xz), 0.05));
  for (int i = 0; i < 3; ++i) {
    float k = float(i);
    if (7.0 + 6.0 * k > far) break;
    vec2 g = a * (26.0 + 17.0 * k) + vec2(3.1, 1.7) * k;
    g.x += 0.6 * sin(g.y * 1.7 + k);
    vec2 id = floor(g), f = fract(g) - 0.25 - 0.5 * vec2(hash2(id), hash2(id + 3.3));
    if (hash2(id + 9.1 + k) > 0.985 - 0.14 * noise(vec3(id * 0.13, k))) sum += vec3(5.0, 1.5, 0.25) * exp(-dot(f, f * vec2(4.0, 1.0)) * 90.0) * smoothstep(0.25, -0.05, a.y);
  }
  return sum;
}
vec3 sky(vec3 rd) {
  float a = atan(rd.x, -rd.z), e = rd.y / max(length(rd.xz), 0.05);
  float dull = smoothstep(0.0, 0.8, gloom);
  vec3 color = mix(vec3(1.35, 0.34, 0.07), vec3(0.16, 0.035, 0.05), smoothstep(-0.01, 0.13, e));
  color = mix(color, vec3(0.035, 0.022, 0.045), smoothstep(0.12, 0.6, e));
  if (rd.y > 0.0) {
    vec3 q = vec3(rd.xz / (rd.y + 0.10) * 0.9, 2.0);
    float w = fbm(q * 1.7, 4), c = smoothstep(0.42, 0.72, fbm(q + 1.1 * w, 6));
    vec3 ash = mix(vec3(0.62, 0.13, 0.045), vec3(0.030, 0.018, 0.024), smoothstep(0.35, 0.65, fbm(q + 1.1 * w + vec3(0.0, 0.0, 0.25), 5)));
    color = mix(color, ash, c * smoothstep(0.0, 0.09, rd.y));
  }
  color = mix(color, haze() * mix(1.4, 0.55, fbm(vec3(rd.xz / (max(rd.y, 0.0) + 0.2), 8.0), 4)), dull * 0.85);
  float x = a - 0.22;
  // เสาควันจากปากปล่อง
  float up = e - 0.118;
  if (up > -0.01) {
    float drift = x - up * 0.35 - 1.6 * up * up, width = 0.030 + up * 0.62;
    float puff = fbm(vec3(drift * 24.0, up * 24.0, 3.0), 5);
    float edge = abs(drift + 0.16 * (puff - 0.5)) / width;
    float smoke = smoothstep(1.15, 0.55, edge) * smoothstep(-0.01, 0.012, up);
    float lit = smoothstep(0.62, 0.30, fbm(vec3(drift * 24.0, up * 24.0 + 0.5, 3.0), 4));
    vec3 cloud = mix(vec3(0.028, 0.018, 0.022), vec3(0.20, 0.075, 0.05), lit) + vec3(3.2, 0.75, 0.08) * exp(-up * 30.0) * (0.3 + lit);
    color = mix(color, cloud * mix(1.0, 1.8, dull), smoke * 0.95);
    // ลาวาพุ่งเป็นสาย
    for (int i = 0; i < 9; ++i) {
      float k = float(i), vx = (hash1(k * 3.7) - 0.5) * 0.17, h = 0.012 + 0.040 * hash1(k * 7.1);
      float q = x / vx, y = 4.0 * h * q * (1.0 - q * 0.7);
      float dy = (up - y - 0.006) / (0.0014 + abs(up - y) * 0.05);
      if (q > 0.0 && q < 1.35 && abs(dy) < 3.0) color += vec3(7.0, 2.0, 0.2) * exp(-dy * dy) * smoothstep(0.42, 0.75, noise(vec3(q * 17.0, k, 0.0))) * (1.3 - q * 0.8);
    }
    vec2 g = vec2(x, up) * 260.0, id = floor(g);
    if (hash2(id) > 0.90 && abs(x) < 0.012 + up * 0.7) color += vec3(8.0, 2.4, 0.3) * exp(-dot(fract(g) - 0.5, fract(g) - 0.5) * 14.0) * exp(-up * 45.0);
  }
  float slope = 0.136 - 0.40 * abs(x) + 0.22 * x * x + 0.018 * (fbm(vec3(x * 26.0, 1.0, 1.0), 4) - 0.5);
  float rim = 0.118 + 0.012 * noise(vec3(x * 130.0, 2.0, 0.0));
  if (abs(x) < 0.6 && e < min(slope, rim)) {
    float u = x / (0.168 - e);
    float crag = fbm(vec3(u * 14.0, e * 22.0, 2.0), 5);
    vec3 rock = mix(vec3(0.016, 0.008, 0.010), vec3(0.11, 0.04, 0.035), smoothstep(0.35, 0.68, crag));
    float flow = abs(noise(vec3(u * 9.0 + 1.7 * noise(vec3(u * 7.0, e * 40.0, 0.0)), e * 7.0, 5.0)) - 0.5);
    float hot = smoothstep(-0.02, 0.115, e);
    rock += vec3(5.5, 1.25, 0.08) * (smoothstep(0.035, 0.004, flow) * hot + 0.12 * smoothstep(0.14, 0.0, flow) * hot);
    color = mix(haze(), rock, 0.84 - 0.25 * max(rain, snow));
  }
  color += vec3(2.6, 0.55, 0.06) * exp(-length(vec2(x * 0.7, (e - 0.120) * 2.0)) * 42.0);
  vec2 ra = vec2(sin(a), cos(a));
  for (int i = 0; i < 2; ++i) {
    float k = float(i), v = a - (i == 0 ? -1.22 : 1.30), top = 0.082 - 0.016 * k;
    float cone = min(top - 0.28 * abs(v) + 0.25 * v * v + 0.012 * (fbm(vec3(v * 30.0, k, 4.0), 4) - 0.5), top - 0.009);
    float rise = e - top + 0.01;
    if (rise > 0.0) {
      float d = v + (k - 0.5) * rise * 0.9, puff = fbm(vec3(d * 22.0, rise * 22.0, 9.0 + k), 5);
      float smoke = smoothstep(1.2, 0.5, abs(d + 0.14 * (puff - 0.5)) / (0.016 + rise * 0.45)) * smoothstep(0.2, 0.05, rise);
      color = mix(color, mix(vec3(0.04, 0.022, 0.025), vec3(0.22, 0.08, 0.05), puff) + vec3(2.0, 0.45, 0.04) * exp(-rise * 45.0), smoke * 0.85);
    }
    if (abs(v) < 0.4 && e < cone) {
      float flow = abs(noise(vec3(v / (0.12 - e) * 6.0, e * 9.0, k)) - 0.5);
      vec3 rock = vec3(0.03, 0.014, 0.016) + vec3(3.0, 0.65, 0.04) * smoothstep(0.04, 0.005, flow) * smoothstep(0.0, top, e);
      color = mix(haze(), rock, 0.66);
    }
    color += vec3(1.6, 0.34, 0.04) * exp(-length(vec2(v, (e - top + 0.008) * 2.0)) * 60.0);
  }
  for (int i = 0; i < 3; ++i) {
    float k = float(i);
    float top = 0.052 - 0.020 * k + (0.085 - 0.012 * k) * (fbm(vec3(ra * (3.0 + k * 1.3), 7.0 * k + 2.0), 6) - 0.5);
    if (e < top) {
      vec3 rock = vec3(0.030, 0.014, 0.016) * (0.5 + 1.2 * fbm(vec3(a * 45.0, e * 110.0, k), 4));
      rock += vec3(0.9, 0.22, 0.04) * smoothstep(0.012, 0.0, top - e) * 0.25;
      color = mix(haze() * 0.95, rock, 0.45 + 0.2 * k);
    }
    color += vec3(0.50, 0.11, 0.012) * exp(-abs(e - 0.006 * k + 0.012) * 70.0) * (0.3 + 0.5 * noise(vec3(ra * 7.0, k)));
  }
  return mix(color, haze() * 0.75, smoothstep(0.0, -0.006, e)) + embers(rd, 100.0);
}
vec2 cracks(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  float a = 8.0, b = 8.0, id = 0.0;
  for (int k = 0; k < 9; ++k) {
    vec2 o = vec2(k % 3, k / 3) - 1.0;
    vec2 c = o + 0.1 + 0.8 * vec2(hash2(i + o), hash2(i + o + 19.7)) - f;
    float d = dot(c, c);
    if (d < a) { b = a; a = d; id = hash2(i + o + 4.2); } else if (d < b) b = d;
  }
  return vec2(sqrt(b) - sqrt(a), id);
}
// แสงส้มจากลาวาที่ใกล้จุดนั้นที่สุด
vec3 lava_light(vec3 p, vec3 n) {
  float rv = river(p.xz);
  vec2 g = vec2(river(p.xz + vec2(0.05, 0)), river(p.xz + vec2(0, 0.05))) - rv;
  g /= max(length(g), 1e-4);
  vec3 to = vec3(-g.x * max(rv, 0.0), F + 0.25 - p.y, -g.y * max(rv, 0.0));
  float r = length(to);
  float facing = max(dot(n, to / max(r, 1e-3)) * 0.75 + 0.25, 0.0);
  return vec3(4.2, 1.05, 0.12) * facing / (1.0 + 0.55 * r * r) * (0.75 + 0.5 * noise(vec3(p.xz * 0.9, 0.0)));
}
vec3 shade(vec3 p, vec3 n, vec3 rd, float m, float t) {
  vec3 color;
  if (m > 1.5 && m < 2.5) {
    vec2 q = p.xz + 0.9 * vec2(noise(vec3(p.xz * 0.7, 0.0)), noise(vec3(p.xz * 0.7, 9.0)));
    float n1 = fbm(vec3(q * vec2(0.8, 1.5), 1.0), 5);
    float vein = 1.0 - abs(noise(vec3(q * 3.5, 2.0)) - 0.5) * 2.0;
    float core = smoothstep(0.1, -0.9, river(p.xz));
    vec3 hot = mix(vec3(2.6, 0.36, 0.01), vec3(6.0, 2.0, 0.18), core * smoothstep(0.35, 1.0, vein));
    vec3 crust = vec3(0.04, 0.013, 0.009) * (0.5 + noise(vec3(q * 11.0, 0.0))) + vec3(2.2, 0.28, 0.0) * smoothstep(0.585, 0.50, n1);
    color = mix(hot, crust, smoothstep(0.495, 0.535, n1 + 0.04 * (noise(vec3(q * 8.0, 4.0)) - 0.5)));
    color *= mix(1.0, 0.7, rain);
  } else {
    float rv = river(p.xz), r = length(p.xz);
    vec3 base = vec3(0.046, 0.040, 0.042) * (0.35 + 1.3 * fbm(p * 2.6, 5)) * (0.70 + 0.6 * noise(p * 38.0));
    vec3 glow = vec3(0);
    float gloss = 0.05;
    if (m < 1.5) {
      vec2 q = p.xz * 1.25 + 0.55 * vec2(noise(vec3(p.xz * 1.6, 2.0)), noise(vec3(p.xz * 1.6, 7.0)));
      vec2 cell = cracks(q);
      float c = cell.x;
      vec2 g = vec2(cracks(q + vec2(0.03, 0)).x, cracks(q + vec2(0, 0.03)).x) - c;
      n = normalize(n + vec3(-g.x, 0, -g.y) * 9.0 * smoothstep(0.16, 0.0, c) * exp(-0.05 * t));
      float crack = smoothstep(0.075, 0.012, c);
      // ลายเชือกแบบลาวาเย็นตัว
      float rope = smoothstep(0.5, 0.7, noise(vec3(p.xz * 0.8, 11.0))) * exp(-0.12 * t);
      float wave = cos(34.0 * (p.x * 0.6 + p.z * 0.8) + 9.0 * noise(vec3(p.xz * 2.2, 1.0)) + 20.0 * cell.y);
      n = normalize(n + vec3(0.6, 0.0, 0.8) * wave * 0.45 * rope + (vec3(cell.y, 0.5, fract(cell.y * 7.3)) - 0.5) * vec3(0.3, 0.0, 0.3));
      base *= 0.65 + 0.8 * cell.y;
      float pebble = smoothstep(0.70, 0.80, noise(vec3(p.xz * 13.0, 3.0)));
      base = mix(base, vec3(0.12, 0.085, 0.07) * noise(p * 50.0), pebble * 0.8);
      float warm = max(smoothstep(1.6, 0.1, rv), smoothstep(0.52, 0.74, fbm(vec3(p.xz * 0.28, 3.0), 3))) * smoothstep(2.3, 4.2, r) * smoothstep(26.0, 9.0, t);
      float fine = smoothstep(0.05, 0.005, cracks(q * 3.3 + 5.0).x) * smoothstep(0.42, 0.62, noise(vec3(p.xz * 1.1, 4.0))) * exp(-0.08 * t);
      base = mix(base, vec3(0.085, 0.062, 0.050), smoothstep(0.52, 0.72, fbm(vec3(p.xz * 0.9, 6.0), 4)) * 0.8);
      base *= (1.0 - 0.85 * crack * smoothstep(34.0, 12.0, t)) * (1.0 - 0.6 * fine);
      gloss = 0.05 + 0.25 * smoothstep(0.55, 0.75, noise(vec3(p.xz * 0.6, 8.0)));
      glow = vec3(5.5, 1.15, 0.07) * crack * warm * (0.5 + noise(vec3(p.xz * 5.0, 0.0))) + vec3(0.7, 0.09, 0.0) * smoothstep(0.22, 0.02, c) * warm;
    } else if (m < 3.5) {
      float joint = abs(fract(p.y * 0.55 + 3.0 * hash2(floor(p.xz * 1.3))) - 0.5);
      float streak = noise(p * vec3(9.0, 0.7, 9.0));
      base *= (0.6 + 0.4 * smoothstep(0.004, 0.02, joint)) * (0.55 + 0.9 * streak) * (n.y > 0.6 ? 2.0 : 1.1);
      base = mix(base, base * vec3(1.5, 1.05, 0.8), smoothstep(0.45, 0.7, noise(p * 1.4)));
      glow = vec3(1.6, 0.28, 0.01) * smoothstep(0.55, 0.0, p.y - F) * smoothstep(0.45, 0.75, noise(p * 2.3));
    }
    n = normalize(n + 0.5 * (vec3(noise(p * 14.0), noise(p * 14.0 + 7.0), noise(p * 14.0 + 13.0)) - 0.5));
    if (snow > 0.0) {
      float cover = smoothstep(0.55, 0.9, n.y) * smoothstep(0.40, 0.66, fbm(vec3(p.xz * 1.6, 4.0), 5) + 0.07) * smoothstep(0.3, 2.4, rv) * (1.0 - clamp(glow.r * 0.8, 0.0, 1.0));
      base = mix(base, vec3(0.52, 0.52, 0.58), snow * cover);
    }
    float ao = occlusion(p, n);
    vec3 light = sun_color * max(dot(n, sun), 0.0) * shadow(p + n * 0.02, sun, 18.0);
    light += mix(vec3(0.34, 0.10, 0.045), mix(vec3(0.22, 0.15, 0.30), vec3(0.45, 0.48, 0.55), gloom), n.y * 0.5 + 0.5) * ao;
    light += vec3(2.2, 0.62, 0.14) * pow(max(dot(n, normalize(vec3(0.45, 0.28, -0.85))), 0.0), 2.0) * ao;
    light += lava_light(p, n) * (0.35 + 0.65 * ao);
    color = base * light * mix(1.0, 0.65, rain) + glow;
    // หินเปียกและหินแก้วสะท้อนฟ้า
    vec3 rr = reflect(rd, n);
    rr.y = abs(rr.y) + 0.01;
    float fresnel = 0.04 + 0.96 * pow(1.0 - max(dot(-rd, n), 0.0), 5.0);
    color += (gloss + 0.5 * rain) * fresnel * (sky(normalize(rr)) + lava_light(p, rr) * 0.25) * ao;
  }
  // ไอน้ำเหนือลาวาตอนฝนตกและควันจางตามระยะ
  float steam = rain * smoothstep(1.2, -0.4, river(p.xz)) * smoothstep(0.35, 0.75, noise(p * vec3(1.6, 0.8, 1.6))) * 0.6;
  color = mix(color, vec3(0.45, 0.30, 0.26), steam);
  color = mix(haze() * (0.85 + 0.3 * noise(p * 0.15)), color, exp(-(0.012 + 0.022 * max(rain, snow)) * t));
  return color + embers(rd, t);
}
)";

}  // namespace

const SceneStyle& volcano_scene() {
  static const SceneStyle style = {
      L"ภูเขาไฟ", kShader,
      {Eigen::Vector3f(-0.50f, 0.55f, 0.66f).normalized(), {3.3f, 2.35f, 1.90f}, Eigen::Vector3f(0.55f, 0.30f, -0.75f).normalized(), {3.6f, 1.0f, 0.25f}, 0.95f},
      {.wind = 1, .rain = 1, .snow = 1, .lightning = 1}, 0.55f};
  return style;
}

}  // namespace cloneface
