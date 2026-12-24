#include "live_face/scene_style.h"

namespace cloneface {
namespace {

constexpr char kShader[] = R"(
float entrance(vec3 ro, vec3 rd) { return 0.0; }
const vec2 DECK = vec2(0.0, 1.0);  // ศูนย์กลางลานลอยฟ้า
float ring(vec3 p, float R, float r) { return length(vec2(length(p.xz) - R, p.y)) - r; }
// ตึกโค้ง: ลำตัวคอดป่อง ยอดครึ่งวงรี มีระเบียงรอบทุกชั้น
float tower(vec3 p, vec2 at, float R, float H, float cap, float wave) {
  vec3 q = p - vec3(at.x, 0, at.y);
  float far = length(q.xz) - R * (1.25 + wave);
  if (far > 0.5) return far;
  float r = R * (1.0 + wave * sin(q.y * 0.55 + at.x));
  float d = length(vec2(length(q.xz), max(q.y - H, 0.0) * r / cap)) - r;
  d = min(d, max(d - 0.16, abs(mod(q.y, 1.3) - 0.65) - 0.07));
  return d * 0.8;
}
vec2 island(vec3 q, float R, vec2 d) {
  float bound = length(q * vec3(1.0, 0.8, 1.0)) - R * 1.7;
  if (bound > 0.4) return add(d, bound, 3.0);
  float lip = cylinder(q, R, 0.11) - 0.06;
  float keel = max((length(q.xz) - R * 0.9 * clamp(1.0 + q.y / (R * 0.95), 0.03, 1.0)) * 0.7, max(q.y, -R * 0.92 - q.y));
  keel = max(keel, -(abs(q.y + R * 0.36) - 0.05));
  d = add(d, min(lip, keel), 3.0);
  d = add(d, min(ring(q + vec3(0, R * 0.36, 0), R * 0.52, 0.04), ring(q, R + 0.07, 0.025)), 8.0);
  d = add(d, cylinder(q + vec3(0, R * 1.02, 0), 0.07, R * 0.1), 8.0);
  float g = ring(q - vec3(0, 0.2, 0), R * 0.8, 0.16);
  for (int i = 0; i < 5; ++i) {
    float a = float(i) * 2.4 + R, k = R * (0.12 + 0.55 * hash1(float(i) + R));
    float s = R * (0.17 + 0.14 * hash1(float(i) * 7.0 + R));
    vec3 c = q - vec3(cos(a) * k, 0.25 + s * 1.25, sin(a) * k);
    g = min(g, length(c * vec3(1.0, 0.85, 1.0)) - s);
    g = min(g, max(length(c.xz) - 0.045, abs(c.y + s) - s * 1.1));
  }
  float cell = floor(atan(q.z, q.x) * 3.5);
  float along = (fract(atan(q.z, q.x) * 3.5) - 0.5) / 3.5 * R;
  float vine = length(vec2(length(q.xz) - R * 1.02, along)) - 0.075;
  g = min(g, max(vine, max(q.y - 0.1, -q.y - R * (0.15 + 0.6 * hash1(cell + R)))) * 0.8);
  if (g < 0.4) g += 0.17 * (noise(q * 7.0) - 0.5) + 0.11 * (noise(q * 19.0) - 0.5);
  return add(d, g * 0.65, 5.0);
}
vec2 lane(vec3 p, float y0, float z0, float sp, vec2 d) {
  float off = abs(p.y - y0) + abs(p.z - z0);
  if (off > 1.6) return add(d, off * 0.55 - 0.45, 6.0);
  vec3 q = p - vec3(0, y0, z0);
  float c = floor(q.x / sp), lx = q.x - (c + 0.5) * sp;
  q.x = lx - (hash1(c * 3.7 + z0) - 0.5) * 0.9;
  q.y -= (hash1(c * 5.1 + z0) - 0.5) * 0.45;
  float edge = sp - abs(lx) - 1.1;
  float body = (length(q / vec3(0.62, 0.15, 0.30)) - 1.0) * 0.15;
  body = min(body, box(q - vec3(-0.34, 0.02, 0), vec3(0.16, 0.018, 0.42)) - 0.015);
  d = add(d, min(body, edge), 6.0);
  d = add(d, (length((q - vec3(0.14, 0.10, 0)) / vec3(0.26, 0.12, 0.18)) - 1.0) * 0.11, 7.0);
  d = add(d, length(q - vec3(-0.62, 0.0, 0)) - 0.065, 9.0);
  return d;
}
vec2 map(vec3 p) {
  float rr = length(p.xz - DECK);
  vec2 d = vec2(max(rr - 11.0, abs(p.y - F + 0.35) - 0.35), 1.0);
  if (rr > 4.5) {
    // ราวกันตกและขอบเรืองแสง
    float a = atan(p.z - DECK.y, p.x);
    float along = (fract(a * 6.685) - 0.5) / 6.685 * rr;
    float rail = length(vec2(rr - 10.75, p.y - F - 0.62)) - 0.045;
    rail = min(rail, max(length(vec2(rr - 10.75, along)) - 0.03, abs(p.y - F - 0.31) - 0.31));
    d = add(d, rail * 0.9, 3.0);
    d = add(d, length(vec2(rr - 10.98, p.y - F + 0.12)) - 0.045, 8.0);
    // กระถางพุ่มไม้และเสาไฟโค้งรอบลาน
    float step9 = 6.28318 / 9.0;
    float k = floor((a + PI * 0.5) / step9);
    float an = -PI * 0.5 + (k + 0.5) * step9;
    vec3 q = p - vec3(DECK.x + 8.3 * cos(an), F, DECK.y + 8.3 * sin(an));
    float away = length(q.xz) - 0.9;
    if (away < 0.3 && p.y < F + 1.6) {
      d = add(d, cylinder(q - vec3(0, 0.19, 0), 0.62 + 0.18 * (q.y - 0.19), 0.15) - 0.05, 3.0);
      d = add(d, ring(q - vec3(0, 0.12, 0), 0.68, 0.018), 8.0);
      float bush = length((q - vec3(0, 0.58, 0)) * vec3(1.0, 1.25, 1.0)) - 0.46;
      bush = min(bush, length(q - vec3(0.2, 0.86, 0.1)) - 0.2);
      if (bush < 0.35) bush += 0.12 * (noise(q * 13.0) - 0.5) + 0.09 * (noise(q * 31.0) - 0.5);
      d = add(d, bush * 0.6, 5.0);
    } else d = add(d, max(away, p.y - F - 1.3) + 0.05, 3.0);
    float ap = -PI * 0.5 + (floor((a + PI * 0.5) / step9 + 0.5)) * step9 + step9 * 0.02;
    if (abs(ap + PI * 0.5) > 0.3) {
      vec3 l = p - vec3(DECK.x + 9.9 * cos(ap), F, DECK.y + 9.9 * sin(ap));
      float bend = 0.07 * l.y * l.y;
      vec2 inward = -vec2(cos(ap), sin(ap));
      vec2 h = l.xz - inward * bend;
      d = add(d, max(length(h) - 0.055 + 0.008 * l.y, l.y - 2.7) * 0.75, 3.0);
      d = add(d, length((l - vec3(inward.x * 0.51, 2.7, inward.y * 0.51)) * vec3(1, 2.2, 1)) * 0.45 - 0.07, 8.0);
    }
  } else {
    vec3 q = vec3(abs(p.x) - 2.3, p.y - F, p.z + 2.9);
    if (length(q.xz) < 0.8 && q.y < 0.7) {
      d = add(d, cylinder(q - vec3(0, 0.07, 0), 0.42, 0.055) - 0.02, 3.0);
      d = add(d, ring(q - vec3(0, 0.07, 0), 0.445, 0.014), 8.0);
      float herb = length((q - vec3(0, 0.2, 0)) * vec3(1.0, 1.5, 1.0)) - 0.26;
      if (herb < 0.2) herb += 0.09 * (noise(q * 27.0) - 0.5) + 0.05 * (noise(q * 55.0) - 0.5);
      d = add(d, herb * 0.55, 5.0);
    } else d = add(d, max(length(q.xz) - 0.5, q.y - 0.4) + 0.05, 3.0);
  }
  // หอคอยวงแหวน
  vec3 q = p - vec3(-10.5, 0.0, -34.0);
  float bound = length(q.xz) - 4.2;
  if (bound < 0.5) {
    float shaft = max(length(q.xz) - max(1.05 - 0.06 * q.y, 0.28) - 0.05 * cos(atan(q.z, q.x) * 8.0), q.y - 12.0) * 0.8;
    shaft = min(shaft, (length((q - vec3(0, 4.4, 0)) / vec3(1.9, 0.75, 1.9)) - 1.0) * 0.7);
    d = add(d, shaft, 2.0);
    vec3 a = q - vec3(0, 2.4, 0), b = q - vec3(0, 6.3, 0);
    a.yz = mat2(0.92, 0.39, -0.39, 0.92) * a.yz;
    b.xy = mat2(0.94, -0.34, 0.34, 0.94) * b.xy;
    d = add(d, min(ring(a, 3.3, 0.17), ring(b, 2.5, 0.12)) * 0.9, 3.0);
    d = add(d, min(min(ring(a, 3.52, 0.035), ring(b, 2.66, 0.03)), ring(q - vec3(0, 4.4, 0), 1.93, 0.045)) * 0.9, 8.0);
  } else d = add(d, bound, 2.0);
  // หมู่ตึกขาวโค้งมน
  float t = tower(p, vec2(10.5, -33.0), 2.3, 1.6, 4.6, 0.10);
  t = min(t, tower(p, vec2(15.5, -40.0), 1.7, 5.2, 3.4, 0.06));
  t = min(t, tower(p, vec2(7.6, -52.0), 1.6, 3.0, 4.0, 0.16));
  t = min(t, tower(p, vec2(-20.0, -41.0), 2.2, 2.0, 4.0, 0.12));
  t = min(t, tower(p, vec2(-27.0, -16.0), 2.6, 2.2, 4.8, 0.10));
  t = min(t, tower(p, vec2(-30.0, 2.0), 2.0, 4.6, 3.0, 0.14));
  t = min(t, tower(p, vec2(26.0, -14.0), 2.3, 1.2, 4.2, 0.15));
  t = min(t, tower(p, vec2(30.0, 5.0), 2.6, 3.8, 4.0, 0.08));
  d = add(d, t, 2.0);
  // สะพานโค้ง
  vec3 b = p - vec3(0, 0, -47.0);
  if (abs(b.z) < 1.8) {
    float deck = 3.0 - 0.0058 * b.x * b.x, arch = 2.2 - 0.013 * b.x * b.x;
    float span = max(abs(b.y - deck) - 0.17, abs(b.z) - 1.1) * 0.85;
    span = min(span, (length(vec2((b.y - arch) * 0.9, abs(b.z) - 0.85)) - 0.2) * 0.8);
    span = min(span, max(length(vec2(mod(b.x, 2.4) - 1.2, abs(b.z) - 0.85)) - 0.065, max(b.y - deck, arch - b.y)) * 0.8);
    d = add(d, span, 3.0);
    d = add(d, length(vec2(b.y - deck + 0.1, abs(b.z) - 1.13)) * 0.85 - 0.04, 8.0);
  } else d = add(d, abs(b.z) - 1.3, 3.0);
  d = island(p - vec3(5.6, 1.7, -15.0), 1.75, d);
  d = island(p - vec3(-19.0, 2.4, -7.0), 1.9, d);
  d = island(p - vec3(20.0, 3.0, -4.0), 1.5, d);
  d = lane(p, 4.3, -21.0, 3.4, d);
  d = lane(p, 6.7, -43.0, 4.2, d);
  return d;
}
vec3 haze() { return mix(vec3(1.05, 0.70, 0.50), mix(vec3(0.46, 0.50, 0.56), vec3(0.78, 0.82, 0.90), snow) * mix(1.0, 0.72, rain), min(gloom * 1.2, 1.0)); }
vec3 sky(vec3 rd) {
  vec2 h = normalize(rd.xz + 1e-5);
  float dawn = max(dot(h, vec2(0.50, -0.866)), 0.0), clear = 1.0 - smoothstep(0.0, 0.7, gloom);
  vec3 low = mix(vec3(0.95, 0.66, 0.72), vec3(2.2, 1.12, 0.40), pow(dawn, 1.5));
  vec3 color = mix(low, vec3(0.07, 0.24, 0.74), pow(smoothstep(-0.01, 0.40, rd.y), 0.60));
  float s = max(dot(rd, normalize(vec3(0.50, 0.13, -0.86))), 0.0);
  color += vec3(1.0, 0.62, 0.28) * (0.45 * pow(s, 10.0) + 2.6 * pow(s, 260.0));
  if (rd.y > 0.0) {
    vec3 q = vec3(rd.xz / (rd.y + 0.11) * vec2(0.6, 1.5), 2.0);
    float c = smoothstep(0.47, 0.82, fbm(q + 0.7 * fbm(q * 2.3, 3), 6));
    color = mix(color, mix(vec3(1.30, 0.72, 0.72), vec3(2.6, 1.55, 0.70), dawn * dawn), c * smoothstep(0.0, 0.10, rd.y) * 0.75);
  }
  if (gloom > 0.0) {
    float thick = fbm(vec3(rd.xz / (max(rd.y, 0.0) + 0.16) * 0.8, 6.0), 5);
    color = mix(color, haze() * mix(1.3, 0.45, smoothstep(0.30, 0.68, thick)), 1.0 - clear);
  }
  // ทิวตึกไกลสามชั้นโผล่จากทะเลเมฆ
  float a = atan(rd.x, -rd.z), e = rd.y / max(length(rd.xz), 0.05);
  for (int i = 0; i < 3; ++i) {
    float k = float(i), N = 96.0 - 26.0 * k;
    float u = (a / (2.0 * PI) + 0.5) * N + 0.37 * k;
    float id = mod(floor(u), N) + 101.0 * k, x = fract(u) - 0.5;
    float w = 0.14 + 0.24 * hash1(id * 1.7), kind = hash1(id * 5.3), tx = abs(x) / w;
    float top = 0.004 + 0.012 * k + (0.105 - 0.014 * k) * pow(hash1(id * 3.1), 2.2);
    float wide = w * 6.28318 / N, roof = -1.0;
    if (tx < 1.0) {
      roof = kind < 0.45 ? top + sqrt(1.0 - tx * tx) * wide * 1.3 : kind < 0.7 ? top + (1.0 - tx) * wide * 2.6 : top + wide * 0.4 * x / w;
      if (abs(x) < 0.02) roof = max(roof, top + wide * 3.2);
    }
    bool halo = kind > 0.6 && tx < 1.9 && abs(e - top * 0.72) < wide * 0.13;
    if (e < roof || halo) {
      float lit = smoothstep(-0.9, 0.9, -x / w);
      vec3 wall = mix(vec3(0.26, 0.30, 0.52), vec3(1.60, 1.00, 0.55), lit);
      wall *= 0.86 + 0.18 * step(0.45, fract(e * (190.0 - 40.0 * k)));
      wall = mix(wall, vec3(0.45, 0.48, 0.55), 1.0 - clear);
      color = mix(color, wall, (0.34 + 0.17 * k) * (1.0 - 0.6 * max(rain, snow)));
    }
    float billow = noise(vec3(a * (14.0 + 6.0 * k), e * 60.0, k));
    float sea = smoothstep(0.012, -0.045, e - 0.012 * (billow - 0.5) + 0.006 * k);
    vec3 puff = mix(mix(vec3(1.10, 0.80, 0.82), vec3(1.8, 1.15, 0.65), dawn), haze() * 0.92, 1.0 - clear);
    color = mix(color, puff * (0.82 + 0.35 * billow), sea * 0.75);
  }
  return color;
}
vec3 fog(vec3 color, float t) { return mix(haze(), color, exp(-(0.0055 + 0.022 * max(rain, snow)) * t)); }
vec3 surface(vec3 p, vec3 n, vec3 rd, float m) {
  if (m > 8.5) return vec3(4.5, 1.7, 0.45);
  if (m > 7.5) return vec3(0.22, 1.35, 1.9) * 1.25;
  vec3 base = vec3(0.76, 0.73, 0.69), glow = vec3(0);
  float gloss = 0.10, through = 0.0;
  vec3 r = reflect(rd, n);
  if (m < 1.5) {
    float rad = length(p.xz), a = atan(p.z, p.x) / 6.28318;
    float ri = rad < 1.82 ? (rad < 0.62 ? 0.0 : 1.0) : 1.0 + floor((rad - 1.82) / 1.3) + 1.0;
    float count = ri < 0.5 ? 1.0 : ri < 1.5 ? 6.0 : 8.0 * ri;
    float seam = ri < 0.5 ? 1.0 : abs(fract(a * count + 0.29 * ri) - 0.5) * 6.28318 * rad / count;
    float circle = min(abs(rad - 0.62), rad < 1.82 ? 1.0 : abs(mod(rad - 1.82 + 0.65, 1.3) - 0.65));
    float tone = hash2(vec2(floor(a * count + 0.29 * ri + 0.5), ri));
    base = mix(vec3(0.17, 0.18, 0.22), vec3(0.34, 0.29, 0.25), tone) * (0.9 + 0.2 * fbm(p * 5.0, 4)) * (0.95 + 0.1 * noise(p * 90.0));
    base *= 0.45 + 0.55 * smoothstep(0.003, 0.012, min(seam, circle));
    // เส้นไฟฟ้าอ่อนบนพื้น
    float line = min(abs(rad - 1.82), abs(rad - 5.72));
    float spoke = abs(fract(a * 8.0 + 0.5) - 0.5) * 6.28318 * rad / 8.0;
    if (rad > 1.82 && rad < 10.3) line = min(line, spoke + 0.004);
    float pulse = 0.55 + 0.45 * smoothstep(0.35, 0.75, noise(vec3(rad * 2.3, a * 40.0, 1.0)));
    glow = vec3(0.10, 0.90, 1.35) * (exp(-line * line / 0.00022) * 2.2 + exp(-line * 14.0) * 0.20) * pulse * (1.0 - 0.7 * snow);
    gloss = 0.65;
  } else if (m < 2.5) {
    float level = fract((p.y - 0.65) / 1.3);
    if (abs(n.y) < 0.6 && level > 0.13 && level < 0.87) {
      float bar = smoothstep(0.02, 0.05, abs(fract((p.x - p.z) * 1.1) - 0.5) - 0.02);
      base = mix(vec3(0.60, 0.56, 0.52), vec3(0.025, 0.085, 0.13), bar);
      gloss = 0.15 + 0.85 * bar;
    } else base *= 0.93 + 0.1 * noise(p * 6.0);
  } else if (m < 3.5) { base *= 0.9 + 0.14 * fbm(p * 7.0, 3); gloss = 0.22; }
  else if (m < 5.5) {
    base = mix(vec3(0.022, 0.085, 0.018), vec3(0.20, 0.32, 0.035), fbm(p * 3.5, 4)) * (0.25 + 1.6 * noise(p * 26.0) * noise(p * 11.0 + 4.0) + 0.3 * noise(p * 55.0));
    n = normalize(n + 1.1 * (vec3(noise(p * 21.0), noise(p * 21.0 + 7.0), noise(p * 21.0 + 13.0)) - 0.5));
    if (noise(p * 17.0) > 0.80 && n.y > 0.1) base = noise(p * 3.0) > 0.5 ? vec3(0.85, 0.22, 0.42) : vec3(0.95, 0.75, 0.22);
    gloss = 0.0;
    through = 0.5;
  } else if (m < 6.5) { base = mix(vec3(0.80, 0.80, 0.82), vec3(0.95, 0.35, 0.10), step(0.72, noise(vec3(floor(p.x / 3.4) * 7.0, p.z, 0.0)))); gloss = 0.3; }
  else { base = vec3(0.02, 0.05, 0.08); gloss = 1.0; }
  if (snow > 0.0 && n.y > 0.35) {
    float cover = m < 1.5 ? smoothstep(0.34, 0.58, fbm(vec3(p.xz * 1.6, 4.0), 4) + 0.04 * length(p.xz)) : smoothstep(0.35, 0.8, n.y);
    base = mix(base, vec3(0.80, 0.84, 0.92), snow * cover);
    gloss *= 1.0 - snow * cover;
  }
  base *= mix(1.0, m < 1.5 ? 0.55 : 0.8, rain);
  float ao = occlusion(p, n);
  float lit = max((dot(n, sun) + through) / (1.0 + through), 0.0);
  vec3 light = sun_color * lit * shadow(p + n * 0.015, sun, 16.0);
  light += mix(mix(vec3(0.62, 0.42, 0.34), vec3(0.40, 0.55, 0.92), n.y * 0.5 + 0.5), haze() * 1.05, min(gloom, 1.0)) * 0.85 * ao;
  light += vec3(1.7, 0.82, 0.28) * pow(max(dot(n, normalize(vec3(0.75, 0.2, -0.63))), 0.0), 2.0) * (1.0 - gloom) * ao;
  vec3 color = base * light + glow;
  if (gloss > 0.0 && (m > 1.5 || rain <= 0.0)) {
    float fresnel = 0.04 + 0.96 * pow(1.0 - max(dot(-rd, n), 0.0), 5.0);
    r.y = abs(r.y) + 0.01;
    float amount = m > 6.5 || (m > 1.5 && m < 2.5) ? mix(fresnel, 1.0, 0.22) : fresnel;
    color += sky(normalize(r)) * gloss * amount * ao;
  }
  return color;
}
vec3 shade(vec3 p, vec3 n, vec3 rd, float m, float t) {
  vec3 color = surface(p, n, rd, m);
  if (m < 1.5 && rain > 0.0) {  // พื้นเปียกสะท้อนเมือง
    float wet = rain * smoothstep(0.25, 0.60, fbm(vec3(p.xz * 0.8, 2.0), 4) + 0.25);
    vec3 off = vec3(noise(p * 28.0) - 0.5, 0, noise(p * 28.0 + 7.0) - 0.5) * 0.035 + vec3(hash1(seed + 2.0) - 0.5, 0, hash1(seed + 3.0) - 0.5) * 0.02;
    vec3 r = reflect(rd, normalize(n + off));
    r.y = abs(r.y);
    vec2 hit = march(p + n * 0.01, r, 60.0);
    vec3 q = p + r * hit.x;
    vec3 seen = hit.x < 0.0 ? sky(r) : hit.y > 7.5 ? surface(q, vec3(0, 1, 0), r, hit.y) : fog(surface(q, normal_at(q, 0.004), r, hit.y), hit.x);
    color += seen * (0.08 + 0.92 * pow(1.0 - max(dot(-rd, n), 0.0), 4.0)) * (0.35 + 0.65 * wet);
  }
  return fog(color, t);
}
)";

}  // namespace

const SceneStyle& future_scene() {
  static const SceneStyle style = {
      L"เมืองอนาคต", kShader,
      {Eigen::Vector3f(-0.70f, 0.46f, 0.55f).normalized(), {4.5f, 3.05f, 1.70f}, Eigen::Vector3f(0.70f, 0.35f, -0.62f).normalized(), {1.8f, 1.05f, 0.45f}, 0.72f},
      {.wind = 1, .rain = 1, .snow = 1, .lightning = 1, .foliage = true}, 0.85f};
  return style;
}

}  // namespace cloneface
