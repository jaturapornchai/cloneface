#include "live_face/stage.h"

#include <Eigen/Geometry>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "core/kinematics.h"
#include "live_face/gaze.h"
#include "live_face/outfit.h"

namespace cloneface {
namespace {

constexpr int kShadowSize = 2048;
constexpr int kMultisamples = 8;  // เส้นผมบางกว่าหนึ่งพิกเซล
constexpr int kMaxChannels = 80;
constexpr float kFieldOfView = 0.42f;  // แคบเหมือนเลนส์ถ่ายคน หน้าไม่บิด

// ขยับจุดตามสีหน้า ข้อต่อ การเอนตัว และการหายใจ
constexpr char kDeform[] = R"(#version 450
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec2 uv;
layout(location = 3) in vec3 tint;
layout(location = 4) in vec4 weights;
layout(location = 5) in vec4 limb;  // ข้อต่อแขนที่จุดนี้ตาม ส่วนเต็มคือเลขข้อ เศษคือน้ำหนัก
layout(location = 6) in vec2 flex;  // ระยะที่เอนตามลมได้, เฟส
layout(std430, binding = 0) readonly buffer Offsets { float offsets[]; };
uniform mat4 joints[4];
uniform mat4 limbs[40];
uniform int channel_count, vertex_count;
uniform int channels[80];
uniform float amounts[80];
uniform vec3 sway;
uniform float breath;
uniform vec3 wind, swing, twist;  // ลม และระยะกับมุมที่ผมตามหัวไม่ทัน
uniform float time, afloat;       // afloat คือไร้น้ำหนัก
vec3 bend(vec3 p) {
  float on_head = weights[1], blow = length(wind);
  vec3 center = mix(vec3(0, p.y, 0), (joints[1] * vec4(0, 0.30, 0, 1)).xyz, on_head);
  float wave = sin(time * (4.0 + 5.0 * blow) - p.x * 8.0 + p.y * 11.0 + 0.3 * flex.y);
  vec3 d = wind * (0.85 + 0.35 * wave);
  d += blow * 0.20 * vec3(sin(time * 7.3 + flex.y + p.y * 15.0), 0.5 * sin(time * 9.1 + flex.y * 1.7), cos(time * 6.1 + flex.y * 1.3 + p.x * 12.0));
  vec3 outward = normalize(p - center + vec3(0, 1e-5, 0));
  d += afloat * on_head * (vec3(0, 0.55, 0) + 0.45 * outward + 0.14 * vec3(sin(time * 0.7 + p.y * 6.0), sin(time * 0.9 + p.x * 7.0), cos(time * 0.6 + p.x * 6.0)));
  d *= flex.x;
  d += on_head * flex.x / (flex.x + 0.08) * (swing + cross(twist, p - center));
  d -= 0.85 * min(dot(d, outward), 0.0) * outward;  // ไม่ให้จมเข้าไปในหัวหรือตัว
  d.y += 0.35 * dot(d, d) / (flex.x + 0.03);        // เส้นยาวเท่าเดิม เอนมากจึงยกขึ้น
  return p + d;
}
void deform(out vec3 p, out vec3 n) {
  p = position;
  n = normal;
  if (vertex_count > 0) for (int i = 0; i < channel_count; ++i) {
    int at = (channels[i] * vertex_count + gl_VertexID) * 6;
    p += amounts[i] * vec3(offsets[at], offsets[at + 1], offsets[at + 2]);
    n += amounts[i] * vec3(offsets[at + 3], offsets[at + 4], offsets[at + 5]);
  }
  float body = 1.0 - dot(weights, vec4(1));
  float chest = body * exp(-pow((position.y + 0.10) / 0.16, 2.0));
  p += normal * chest * breath * 0.0022 * smoothstep(-0.05, 0.10, position.z);
  p.y += breath * 0.0012 * smoothstep(-0.30, 0.05, position.y);
  vec4 share = fract(limb) / 0.9998;
  float arm = dot(share, vec4(1));
  mat4 pose = mat4(1) * (1.0 - arm);
  for (int k = 0; k < 4; ++k) if (share[k] > 0.0) pose += share[k] * limbs[int(limb[k])];
  pose *= body;
  for (int j = 0; j < 4; ++j) pose += weights[j] * joints[j];
  p = (pose * vec4(p, 1)).xyz;
  n = mat3(pose) * n;
  p += sway * mix(smoothstep(-0.95, 0.0, position.y), 1.0, arm);
  if (flex.x > 0.0) p = bend(p);
}
)";

constexpr char kActorVertex[] = R"(
uniform mat4 clip, light_clip;
uniform vec3 eye;
uniform int surface;
out vec3 world, rest;
centroid out vec3 world_normal, color_tint;
out vec2 at;
out vec4 light_at;
flat out float eye_side;
void main() {
  vec3 p, n;
  deform(p, n);
  world = p;
  rest = position;
  world_normal = n;
  color_tint = tint;
  at = uv;
  eye_side = weights[2] > 0.5 ? 1.0 : -1.0;
  light_at = light_clip * vec4(p + normalize(n) * 0.0012, 1);
  gl_Position = clip * vec4(p, 1);
  if (surface <= 1 && uv.x > 0.86 && uv.y < 0.10 && weights[2] + weights[3] < 0.01) {
    // ผนังในปากหุบตัวแล้วทะลุริมฝีปากได้ จึงให้อยู่หลังริมฝีปากเสมอ
    vec4 behind = clip * vec4(p + normalize(p - eye) * 0.007, 1);
    gl_Position.z = behind.z / behind.w * gl_Position.w;
  }
}
)";

constexpr char kShadowVertex[] = R"(
uniform mat4 light_clip;
void main() {
  vec3 p, n;
  deform(p, n);
  gl_Position = light_clip * vec4(p, 1);
}
)";

constexpr char kShadowFragment[] = R"(#version 450
void main() {}
)";

constexpr char kVersion[] = "#version 450\n";

constexpr char kLighting[] = R"(
layout(binding = 1) uniform sampler2DShadow shadow_map;
layout(binding = 2) uniform sampler2D environment;
uniform vec3 key_direction, key_color, rim_direction, rim_color;
uniform float shadow_softness;
uniform float flash;  // ฟ้าแลบ
const float PI = 3.14159265;
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float shadow_at(vec4 light_at, int taps) {
  vec3 q = light_at.xyz * 0.5 + 0.5;
  if (max(max(abs(light_at.x), abs(light_at.y)), abs(light_at.z)) > 0.995) return 1.0;
  float turn = 6.28318 * hash(gl_FragCoord.xy), sum = 0.0;
  for (int i = 0; i < taps; ++i) {
    float r = sqrt((float(i) + 0.5) / float(taps)) * shadow_softness, a = float(i) * 2.39996 + turn;
    sum += texture(shadow_map, vec3(q.xy + r * vec2(cos(a), sin(a)), q.z));
  }
  return sum / float(taps);
}
vec3 around(vec3 d, float level) {
  return textureLod(environment, vec2(atan(d.x, d.z) / (2.0 * PI) + 0.5, asin(clamp(d.y, -1.0, 1.0)) / PI + 0.5), level).rgb * (1.0 + 2.2 * flash);
}
vec3 irradiance(vec3 n) {
  vec3 u = normalize(cross(n, abs(n.y) < 0.9 ? vec3(0, 1, 0) : vec3(1, 0, 0))), v = cross(n, u);
  vec3 sum = around(n, 6.0) * 2.0;
  for (int i = 0; i < 6; ++i) { float a = float(i) * 1.0472; sum += around(normalize(n + 1.05 * (cos(a) * u + sin(a) * v)), 6.0); }
  return sum / 8.0;
}
)";

constexpr char kActorFragment[] = R"(
#ifndef HAIRLINE
// ไม่คิดแสงของจุดที่ถูกบัง ผมยาวซ้อนกันหลายสิบชั้นจึงวาดเร็วขึ้นกว่าเท่าตัว
layout(early_fragment_tests) in;
#endif
in vec3 world, rest;
// centroid: สามเหลี่ยมบางมากที่ขอบจะไม่ถูกคาดค่าออกไปนอกรูปจนสีล้นเป็นจุดขาว
centroid in vec3 world_normal, color_tint;
in vec2 at;
in vec4 light_at;
flat in float eye_side;
layout(binding = 0) uniform sampler2D image;
layout(binding = 3) uniform sampler2D relief;
uniform float relief_range;  // 0 คือไม่มี
uniform vec3 eye, tone, eye_centers[2];
uniform mat4 head_inverse;
uniform int surface;
uniform float mouth_depth;
uniform float wet, snow;  // ผิวเปียกฝน และหิมะที่เกาะ
out vec4 result;

float hash3(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float noise(vec3 x) {
  vec3 i = floor(x), f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash3(i), hash3(i + vec3(1,0,0)), f.x), mix(hash3(i + vec3(0,1,0)), hash3(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(hash3(i + vec3(0,0,1)), hash3(i + vec3(1,0,1)), f.x), mix(hash3(i + vec3(0,1,1)), hash3(i + vec3(1,1,1)), f.x), f.y), f.z);
}
const int SKIN = 1, CLOTH = 2, DENIM = 3, LEATHER = 4, METAL = 5, HAIR = 6, EYE = 7, GLOW = 8, WET = 9, FUZZ = 10, LENS = 11, NAIL = 12, GLOSS = 13;
vec3 face_axis;
float height(vec3 p) {
  vec2 q = face_axis.x > 0.5 ? p.zy : face_axis.y > 0.5 ? p.xz : p.xy;
  if (surface == CLOTH) {
    float rib = abs(sin(q.x * 1150.0 + 1.3 * sin(q.y * 1700.0)));
    return 0.00022 * rib * (0.7 + 0.3 * sin(q.y * 1700.0)) + 0.0011 * noise(p * 38.0);
  }
  if (surface == DENIM) return 0.00020 * sin((q.x + q.y) * 1900.0) + 0.00010 * noise(p * 900.0) + 0.0018 * noise(p * vec3(24, 60, 24));
  if (surface == LEATHER) return 0.00042 * abs(noise(p * 330.0) - 0.5) + 0.0008 * noise(p * 42.0);
  if (surface == SKIN) {
    // ร่องผิวละเอียดไขว้กันเป็นตาราง
    vec3 r = vec3(p.x + p.y, p.y - p.x, p.z + 0.4 * p.x);
    return 0.00013 * abs(noise(p * 780.0) - 0.5) + 0.00011 * abs(noise(r * 640.0 + 3.0) - 0.5) + 0.00016 * noise(p * 330.0);
  }
  if (surface == METAL) return 0.000025 * noise(p * vec3(900, 60, 900)) + 0.00035 * noise(p * 30.0);
  return 0.0;
}
float ggx(float nh, float a) { float d = nh * nh * (a * a - 1.0) + 1.0; return a * a / (PI * d * d); }
vec3 specular(vec3 n, vec3 v, vec3 l, float rough, vec3 f0) {
  vec3 h = normalize(v + l);
  float a = rough * rough, nl = max(dot(n, l), 0.0), nv = max(dot(n, v), 0.001), k = (rough + 1.0) * (rough + 1.0) / 8.0;
  float g = 0.25 / ((nl * (1.0 - k) + k) * (nv * (1.0 - k) + k));
  return (f0 + (1.0 - f0) * pow(1.0 - max(dot(v, h), 0.0), 5.0)) * ggx(max(dot(n, h), 0.0), a) * g * nl;
}
vec3 mirror(vec3 n, vec3 v, float rough, vec3 f0) {
  float nv = max(dot(n, v), 0.0);
  vec4 r = rough * vec4(-1, -0.0275, -0.572, 0.022) + vec4(1, 0.0425, 1.04, -0.04);
  float a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
  vec2 ab = vec2(-1.04, 1.04) * a004 + r.zw;
  return around(reflect(-v, n), rough * 7.0) * (f0 * ab.x + ab.y);
}
float strand(vec3 t, vec3 v, vec3 l, float power) {
  float d = dot(t, normalize(v + l));
  return smoothstep(-1.0, 0.0, d) * pow(sqrt(max(1.0 - d * d, 0.0)), power);
}
void main() {
  vec3 v = normalize(eye - world), n = normalize(world_normal);
  vec3 axis = abs(n);
  face_axis = step(max(axis.yzx, axis.zxy), axis);
  bool strands = surface == HAIR || surface == FUZZ;  // เส้นเล็กกว่าพิกเซล ไม่ต้องคิดแสงละเอียด
  if (!gl_FrontFacing && surface != HAIR && surface != FUZZ) n = -n;
  float world_up = n.y;
  if (surface == HAIR && dot(n, v) < 0.0) n = -n;

  vec2 where = at;
#ifdef HAIRLINE
  // ไรผมค่อยๆ บางลงด้วยจำนวนจุดย่อยของ MSAA จึงไม่แตกเป็นเม็ด
  float dither = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  int covered = int(smoothstep(0.0, 0.95, at.x - 2.0) * 8.0 + dither);
  if (covered == 0) discard;
  gl_SampleMask[0] = (1 << covered) - 1;
#endif
  vec3 local = (head_inverse * vec4(world, 1)).xyz;
  vec3 from_eye = local - eye_centers[eye_side > 0.0 ? 0 : 1];
  vec3 albedo = pow(max(texture(image, where).rgb * color_tint.bgr * tone, vec3(0)), vec3(2.2));

  // รายละเอียดเล็กจางลงเมื่อมองไกล ภาพจะได้ไม่ระยิบ
  float footprint = length(fwidth(rest));
  float detail = 1.0 - smoothstep(0.0009, 0.0026, footprint);
  vec3 broad = n;  // ผิวก่อนใส่รายละเอียด แสงแดงในเนื้อผิวเห็นแค่รูปทรงใหญ่
  if (surface >= SKIN && surface <= METAL && detail > 0.0 && relief_range <= 0.0) {
    const float e = 0.00012;
    float h = height(rest);
    vec3 slope = (vec3(height(rest + vec3(e, 0, 0)), height(rest + vec3(0, e, 0)), height(rest + vec3(0, 0, e))) - h) / e;
    n = normalize(n - detail * (slope - dot(slope, n) * n));
  }

  float oil = 0.0;
  if (surface == SKIN) {
    // เลือดฝาดใต้ผิวไม่เท่ากันทั้งผืน และความมันเป็นหย่อม
    float patchy = noise(rest * 130.0) * 0.5 + noise(rest * 420.0) * 0.5 * detail + 0.25 * (1.0 - detail) - 0.5;
    albedo *= 0.80 * (1.0 + patchy * vec3(0.10, 0.20, 0.24));
    oil = 0.55 * noise(rest * 48.0 + 9.0) + 0.45 * noise(rest * 900.0) * detail;
  }
  if (surface == NAIL) albedo *= 0.80;
  // ผ้าและผมที่เปียกเข้มขึ้น หิมะเกาะเฉพาะส่วนที่หงายขึ้น
  bool soaks = strands || surface == CLOTH || surface == DENIM;
  if (soaks) albedo *= mix(1.0, 0.55, wet);
  float settled = 0.0;
  if (snow > 0.0 && surface >= CLOTH && surface <= HAIR) {
    float grain = noise(rest * 210.0) * 0.6 + noise(rest * 60.0) * 0.4;
    settled = snow * smoothstep(0.52, 0.62, grain + 0.45 * (world_up - 0.72)) * smoothstep(0.25, 0.7, world_up);
    albedo = mix(albedo, vec3(0.86, 0.90, 0.96), settled);
  }
  // ทิศของผัง uv บนผิว ใช้ยกความนูนและมองทะลุกระจกตา
  vec3 px = dFdx(world), py = dFdy(world), across = cross(py, n), along = cross(n, px);
  vec2 ux = dFdx(at), uy = dFdy(at);
  float area = dot(px, across), cavity = 1.0;
  if (relief_range > 0.0) {
    float h = texture(relief, at).r;
    vec2 slope = vec2(texture(relief, at + ux).r, texture(relief, at + uy).r) - h;
    cavity = smoothstep(0.36, 0.54, h);
    n = normalize(abs(area) * n - sign(area) * relief_range * (slope.x * across + slope.y * along));
  }
  if (surface == EYE) {
    // ม่านตาอยู่ลึกหลังกระจกตา มองเฉียงจึงเห็นเลื่อน
    vec3 inside = refract(-v, n, 1.0 / 1.336);
    vec3 slide = 0.0021 * (inside - dot(inside, n) * n) / max(-dot(inside, n), 0.3) * smoothstep(0.150, 0.095, length(at - 0.5));
    where = at + (ux * dot(slide, across) + uy * dot(slide, along)) / (abs(area) > 1e-20 ? area : 1.0);
    albedo = pow(texture(image, where).rgb, vec3(2.2));
    // แสงที่ผ่านกระจกตาไปรวมกันฝั่งตรงข้าม
    float disc = smoothstep(0.150, 0.110, length(at - 0.5));
    vec3 radial = from_eye / max(length(from_eye.xy), 1e-4);
    albedo *= mix(1.0, 0.72 + 0.95 * smoothstep(-0.2, 1.0, -dot(vec3(radial.xy, 0), key_direction)), disc);
  }
  float key = dot(n, key_direction);
  float lit = shadow_at(light_at, strands ? 6 : 32);
  vec3 fill = strands ? 0.5 * (around(n, 6.0) + around(vec3(0, 1, 0), 7.0)) : irradiance(n);
  float ao = 1.0;
  vec3 color;
  if (surface == LENS) {
    vec3 glare = mirror(n, v, 0.05, vec3(0.045)) + key_color * lit * specular(n, v, key_direction, 0.09, vec3(0.03));
    result = vec4(glare, clamp(0.03 + max(glare.r, max(glare.g, glare.b)) * 0.3, 0.0, 0.6));
    return;
  } else if (surface == GLOW) {
    color = albedo * 5.0;
  } else if (surface == FUZZ) {
    color = albedo * (key_color * mix(0.35, 1.0, lit) * clamp((key + 0.5) / 1.5, 0.0, 1.0) * 0.8 + fill) + mirror(n, v, 0.6, vec3(0.04)) * 0.25;
  } else if (surface == HAIR) {
    // ทิศของเส้นผมคือทิศที่ v ของผัง uv เพิ่ม
    vec3 flat_normal = cross(px, py);
    vec3 t = cross(flat_normal, px * uy.y - py * ux.y);
    t = dot(t, t) > 1e-30 ? normalize(t) : vec3(0, -1, 0);
    float grain = texture(image, where).g - 0.86;
    vec3 t1 = normalize(t + n * (grain * 1.1 - 0.06)), t2 = normalize(t + n * (grain * 1.4 + 0.12));
    float wrap = clamp((key + 0.30) / 1.30, 0.0, 1.0);
    color = albedo * (key_color * wrap * mix(0.25, 1.0, lit) / 1.0 * 0.62 + fill * 0.95);
    vec3 shine = (vec3(0.075) + 0.25 * albedo) * (1.0 + 1.6 * wet);
    float cover = dot(color_tint, vec3(0.3333));
    color += key_color * lit * smoothstep(-0.2, 0.4, key) * cover * (shine * 0.55 * strand(t1, v, key_direction, 110.0) + albedo * 0.85 * strand(t2, v, key_direction, 22.0));
    color += rim_color * smoothstep(-0.1, 0.5, dot(n, rim_direction)) * cover * (shine * 0.7 * strand(t1, v, rim_direction, 50.0) + albedo * 0.35);
    color += mirror(n, v, 0.55, vec3(0.045)) * 0.55 * cover;
  } else {
    float rough = 0.6;
    vec3 f0 = vec3(0.04), diffuse = albedo;
    vec3 wrap = vec3(0);
    float sheen = 0.0;
    if (surface == SKIN) { rough = 0.58; f0 = vec3(0.026); wrap = vec3(0.30, 0.13, 0.08); }
    else if (surface == 0) { rough = 0.60; f0 = vec3(0.022); wrap = vec3(0.26, 0.15, 0.11); }
    else if (surface == CLOTH) { rough = 0.86; sheen = 0.35; }
    else if (surface == DENIM) { rough = 0.80; sheen = 0.18; }
    else if (surface == LEATHER) rough = 0.42;
    else if (surface == METAL) { rough = 0.24 + 0.16 * noise(rest * 55.0); f0 = max(albedo, vec3(0.05)); diffuse = vec3(0); }
    else if (surface == NAIL) { rough = 0.34; f0 = vec3(0.034); wrap = vec3(0.24, 0.12, 0.09); }
    else if (surface == GLOSS) { rough = 0.07; }
    else if (surface == WET) { rough = 0.20; f0 = vec3(0.035); wrap = vec3(0.25, 0.10, 0.08); }
    else if (surface == EYE) {
      // เงาเปลือกตาบนลูกตา และกระจกตาใส
      rough = 0.045;
      f0 = vec3(0.030);
      wrap = vec3(0.30, 0.20, 0.18);
      ao = (1.0 - 0.72 * smoothstep(0.0005, 0.0085, from_eye.y)) * (1.0 - 0.40 * smoothstep(0.004, 0.0095, -from_eye.y)) * (1.0 - 0.45 * smoothstep(0.007, 0.0135, abs(from_eye.x)));
    }
    if (surface == WET) ao = mix(0.10, 1.0, smoothstep(mouth_depth - 0.040, mouth_depth - 0.004, local.z));
    rough *= mix(1.0, surface == 0 || surface == SKIN ? 0.68 : soaks ? 0.55 : 1.0, wet);
    rough = mix(rough, 0.8, settled);
    // แดงซึมในผิวไกลกว่าเขียวและน้ำเงิน รูขุมขนจึงนุ่มในสีแดงแต่ชัดในสีน้ำเงิน
    vec3 bright = vec3(key);
    if (surface == SKIN) bright = mix(vec3(dot(broad, key_direction)), vec3(key), vec3(0.35, 0.75, 1.0));
    vec3 facing = clamp((bright + wrap) / (1.0 + wrap), 0.0, 1.0);
    // แสงซึมผ่านผิว ขอบเงาจึงออกแดง
    vec3 soft = surface <= SKIN || surface == WET || surface == NAIL ? pow(vec3(lit), vec3(0.80, 1.0, 1.06)) : vec3(lit);
    color = diffuse * (key_color * facing * soft + fill * ao * 1.05) * mix(1.0, ao, 0.6);
    float rim = max(dot(n, rim_direction), 0.0);
    color += diffuse * rim_color * rim * 0.9 * ao;
    if (surface == SKIN) { f0 *= mix(0.35, 1.15, cavity); ao *= mix(0.72, 1.0, cavity); }
    color += (key_color * lit * specular(n, v, key_direction, rough, f0) + rim_color * specular(n, v, rim_direction, rough, f0) * 0.8) * ao;
    if (surface == SKIN) color += key_color * lit * specular(n, v, key_direction, mix(0.42, 0.33, oil), f0) * ao * 0.42 * oil * oil;
    // ประกายตาเหมือนมีไฟนุ่มข้างกล้อง ตาจึงดูมีชีวิตทุกฉาก
    if (surface == EYE || surface == GLOSS) {
      vec3 right = normalize(cross(vec3(0, 1, 0), v)), up = cross(v, right);
      vec2 lamp = vec2(key_direction.x * right.x + key_direction.z * right.z > 0.0 ? 0.34 : -0.34, 0.40);
      vec3 r = reflect(-v, n);
      vec2 q = abs(vec2(dot(r, right), dot(r, up)) - lamp) - vec2(0.10, 0.13);
      color += (key_color * 0.55 + 0.25) * smoothstep(0.03, -0.03, max(q.x, q.y)) * step(0.0, dot(r, v)) * smoothstep(0.0, 0.5, ao);
    }
    float gap = surface >= CLOTH && surface <= METAL ? smoothstep(0.05, 0.7, dot(color_tint, vec3(0.3333))) : 1.0;
    color += mirror(n, v, rough, f0) * ao * gap * (surface == SKIN ? 0.45 + 0.5 * oil : 1.0);
    if (surface == SKIN) color += albedo * fill * 0.30 * pow(1.0 - max(dot(n, v), 0.0), 3.0);  // ขนอ่อนรับแสงที่ขอบ
    color += sheen * albedo * pow(1.0 - max(dot(n, v), 0.0), 3.0) * fill;
  }
  result = vec4(color, 1);
}
)";

constexpr char kFullscreenVertex[] = R"(#version 450
out vec2 at, screen;
void main() {
  at = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  screen = at;
  gl_Position = vec4(at * 2.0 - 1.0, 1, 1);
})";

// ฉากหลังเบลอตามระยะซูม เหมือนกล้องชัดตื้น
constexpr char kBackdropFragment[] = R"(#version 450
in vec2 screen;
layout(binding = 0) uniform sampler2D image;
uniform float blur, time, flash, foliage;  // foliage คือแรงลมที่พัดใบไม้และหญ้า
uniform mat4 unproject;
uniform vec3 eye;
uniform vec2 outside;  // ฝนและหิมะนอกหน้าต่างของห้อง
out vec4 result;
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
// ความหนาของฝนหรือหิมะที่เห็นผ่านหน้าต่าง
float falling() {
  vec4 far = unproject * vec4(screen * 2.0 - 1.0, 1, 1);
  vec3 rd = normalize(far.xyz / far.w - eye);
  if (rd.x <= 0.0) return 0.0;
  vec2 q = (eye + rd * (2.72 - eye.x) / rd.x).zy - vec2(0.75, 0.42);
  float pane = smoothstep(1.51, 1.50, abs(q.x)) * smoothstep(0.96, 0.95, abs(q.y)) * smoothstep(0.015, 0.022, abs(q.y - 0.25));
  pane *= smoothstep(0.015, 0.022, abs(abs(q.x) - 0.52));
  float sum = 0.0;
  for (int k = 0; k < 3 && pane > 0.0; ++k) {
    float deep = float(k);
    if (outside.x > 0.0) {
      vec2 g = vec2(q.x * (24.0 + 11.0 * deep) - q.y * 2.0, q.y * (1.6 + 0.5 * deep) + time * (7.0 - deep));
      g.y += 13.0 * hash(vec2(floor(g.x), deep));
      vec2 f = fract(g);
      sum += outside.x * step(0.55, hash(floor(g) + deep)) * smoothstep(0.16, 0.02, abs(f.x - 0.5)) * smoothstep(0.0, 0.25, f.y) * smoothstep(0.75, 0.45, f.y) * 0.30;
    } else {
      vec2 g = q * (17.0 + 8.0 * deep) + vec2(0.5 * sin(time * 0.6 + deep), time * (6.0 - deep) );
      vec2 id = floor(g), drop = 0.25 + 0.5 * vec2(hash(id + 3.1), hash(id + 7.7));
      sum += outside.y * smoothstep(0.17, 0.07, length(fract(g) - drop)) * step(0.35, hash(id + deep)) * 0.8;
    }
  }
  return min(sum, 1.0) * pane;
}
void main() {
  vec2 size = vec2(textureSize(image, 0)), at = screen;
  if (foliage > 0.0) {
    vec3 near = textureLod(image, screen, 3.0).rgb;
    float green = smoothstep(0.02, 0.22, (near.g - max(near.r * 0.92, near.b)) / max(near.g, 0.02));
    vec2 q = screen * vec2(size.x / size.y, 1);
    vec2 wave = vec2(sin(q.x * 9.0 + time * 2.1 + 2.0 * sin(q.y * 7.0)) + 0.5 * sin(q.x * 31.0 - time * 5.3 + q.y * 23.0),
                     0.5 * sin(q.x * 17.0 + time * 3.7 + q.y * 11.0));
    at += foliage * green * wave * vec2(size.y / size.x, 1) * 0.0045;
  }
  vec3 sum = textureLod(image, at, 0.0).rgb;
  if (blur > 0.6) {
    float level = max(log2(blur / 3.2), 0.0);
    sum = vec3(0);
    float total = 0.0;
    for (int i = 0; i < 40; ++i) {
      float r = sqrt((float(i) + 0.5) / 40.0), a = float(i) * 2.39996;
      vec3 c = textureLod(image, at + r * blur * vec2(cos(a), sin(a)) / size, level).rgb;
      float w = 1.0 + 0.5 * min(max(c.r, max(c.g, c.b)), 4.0);
      sum += c * w;
      total += w;
    }
    sum /= total;
  }
  if (outside.x + outside.y > 0.0) sum = mix(sum, vec3(2.3, 2.5, 2.8), falling() / (1.0 + 0.4 * blur));
  result = vec4(sum * (1.0 + 1.6 * flash), 1);
})";

constexpr char kFloorVertex[] = R"(#version 450
uniform mat4 clip, light_clip;
uniform float level;
out vec3 world;
out vec4 light_at;
void main() {
  vec2 q = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 2.0;
  world = vec3(q.x, level + 0.0015, q.y);
  light_at = light_clip * vec4(world, 1);
  gl_Position = clip * vec4(world, 1);
})";

// เงาของตัวละครบนพื้น คูณลงบนฉากที่วาดไว้แล้ว
constexpr char kFloorFragment[] = R"(
in vec3 world;
in vec4 light_at;
uniform float time, wet;
out vec4 result;
// วงน้ำจากเม็ดฝน
float ripple(vec2 p) {
  float sum = 0.0;
  for (int k = 0; k < 2; ++k) {
    vec2 q = p / 0.13 + float(k) * 5.37, id = floor(q);
    float turn = time * 1.7 + 9.0 * hash(id + 0.5), phase = fract(turn);
    vec2 drop = 0.3 + 0.4 * vec2(hash(id + floor(turn) * 0.37 + 1.1), hash(id + floor(turn) * 0.71 + 2.3));
    float r = length(q - id - drop) - 0.3 * phase;
    sum += (1.0 - phase) * exp(-pow(r / 0.022, 2.0)) * step(0.35, hash(id + floor(turn) * 0.53));
  }
  return sum;
}
void main() {
  float fade = smoothstep(1.9, 1.1, length(world.xz));
  float contact = 0.0;
  for (int i = 0; i < 2; ++i) {
    vec2 q = (world.xz - vec2(i == 0 ? 0.085 : -0.085, 0.045)) / vec2(0.085, 0.17);
    contact = max(contact, exp(-dot(q, q) * 0.9));
  }
  float body = exp(-dot(world.xz, world.xz) * 5.0);
  vec3 key = key_color * max(key_direction.y, 0.0), fill = irradiance(vec3(0, 1, 0));
  vec3 light = (key * shadow_at(light_at, 32) + fill * (1.0 - 0.80 * contact) * (1.0 - 0.35 * body)) / (key + fill);
  if (wet > 0.0) light *= 1.0 + 1.1 * wet * ripple(world.xz);
  result = vec4(mix(vec3(1), light, fade), 1);
})";

// เม็ดฝนและเกล็ดหิมะ กระจายเท่ากันทั้งภาพทุกระยะลึก จึงหนาแน่นเท่ากันไม่ว่าซูมแค่ไหน
constexpr char kFallVertex[] = R"(#version 450
uniform mat4 projection;
uniform vec2 drift;     // ความเร็วลมในระนาบภาพ (เมตรต่อวินาที)
uniform float time, distance_to_actor, size_y;
uniform bool flakes;
out vec2 at;
flat out float strength;
float hash(float n) { return fract(sin(n) * 43758.5453); }
void main() {
  float id = float(gl_VertexID / 6);
  int corner = int[6](0, 1, 2, 2, 1, 3)[gl_VertexID % 6];
  at = vec2(corner & 1, corner >> 1) * 2.0 - 1.0;
  float depth = distance_to_actor * 0.4 + pow(hash(id * 1.31 + 0.7), 1.6) * (flakes ? 5.0 : 7.0);
  vec2 extent = vec2(1.0 / abs(projection[0][0]), 1.0 / projection[1][1]) * depth;  // ครึ่งความกว้างและสูงของภาพที่ระยะนี้
  float fall = flakes ? 0.7 + 0.5 * hash(id * 2.17) : 7.5 + 2.0 * hash(id * 2.17);
  vec2 speed = vec2(drift.x, -fall + drift.y);
  vec2 span = 2.0 * extent + 0.5;
  vec2 where = fract(vec2(hash(id * 3.71 + 0.2), hash(id * 4.93 + 0.9)) + speed * time / span) * span - 0.5 * span;
  float width, wide = depth * 2.0 / (projection[1][1] * size_y);  // ความกว้างของหนึ่งพิกเซล
  vec2 offset;
  if (flakes) {
    where += 0.03 * vec2(sin(time * (1.0 + hash(id)) + id), 0.5 * cos(time * 1.3 + id * 2.0));
    float radius = 0.0016 + 0.0022 * hash(id * 5.3);
    width = max(radius, wide);
    offset = at * width;
    strength = 0.85 * min(1.0, pow(radius / wide, 2.0));
  } else {
    vec2 along = normalize(speed);
    width = max(0.0009, 0.75 * wide);
    offset = along * at.y * 0.045 + vec2(along.y, -along.x) * at.x * width;
    strength = 0.30 * min(1.0, 0.0009 / wide + 0.55);
  }
  strength *= smoothstep(distance_to_actor * 0.4, distance_to_actor * 0.7, depth);
  gl_Position = projection * vec4(where + offset, -depth, 1);
})";

constexpr char kFallFragment[] = R"(
in vec2 at;
flat in float strength;
uniform bool flakes;
out vec4 result;
void main() {
  float shape = flakes ? smoothstep(1.0, 0.2, length(at)) : (1.0 - at.x * at.x) * (1.0 - at.y * at.y);
  vec3 light = around(vec3(0, 1, 0), 7.0) * 0.8 + around(vec3(0, 0, -1), 6.0) * 0.5 + key_color * 0.12;
  result = vec4(light * (flakes ? 1.0 : 0.9), shape * strength);
})";

constexpr char kGlowFragment[] = R"(#version 450
in vec2 at;
layout(binding = 0) uniform sampler2D image;
uniform float exposure;
out vec4 result;
void main() {
  vec3 c = textureLod(image, at, 0.0).rgb * exposure;
  float peak = max(c.r, max(c.g, c.b));
  result = vec4(c * smoothstep(1.25, 3.0, peak), 1);
})";

constexpr char kFinishFragment[] = R"(#version 450
in vec2 at;
layout(binding = 0) uniform sampler2D image;
layout(binding = 1) uniform sampler2D glow;
uniform float exposure;
out vec4 result;
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
void main() {
  vec3 c = texture(image, at).rgb * exposure;
  c += 0.16 * textureLod(glow, at, 1.5).rgb + 0.14 * textureLod(glow, at, 3.0).rgb + 0.12 * textureLod(glow, at, 4.5).rgb;
  // ACES (Stephen Hill)
  c = mat3(0.59719, 0.07600, 0.02840, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566, 0.83777) * c;
  c = (c * (c + 0.0245786) - 0.000090537) / (c * (0.983729 * c + 0.4329510) + 0.238081);
  c = clamp(mat3(1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367, -0.00605, 1.07602) * c, 0.0, 1.0);
  vec2 q = at - 0.5;
  c *= 1.0 - 0.42 * dot(q, q);
  result = vec4(pow(c, vec3(1.0 / 2.2)) + (hash(gl_FragCoord.xy) - 0.5) / 255.0, 1);
})";

Eigen::Matrix4f look_at(const Eigen::Vector3f& eye, const Eigen::Vector3f& back) {
  const Eigen::Vector3f right = Eigen::Vector3f::UnitY().cross(back).normalized();
  Eigen::Matrix3f axes;
  axes << right, back.cross(right), back;
  Eigen::Matrix4f view = Eigen::Matrix4f::Identity();
  view.topLeftCorner<3, 3>() = axes.transpose();
  view.topRightCorner<3, 1>() = -axes.transpose() * eye;
  return view;
}

void set(const GpuProgram& program, const char* name, const Eigen::Matrix4f& value) {
  glUniformMatrix4fv(program.at(name), 1, GL_FALSE, value.data());
}
void set(const GpuProgram& program, const char* name, const Eigen::Vector3f& value) {
  glUniform3fv(program.at(name), 1, value.data());
}
void set(const GpuProgram& program, const char* name, float value) { glUniform1f(program.at(name), value); }

float blend(float a, float b, float t) { return a + (b - a) * t; }

}  // namespace

struct Stage::Canvas {
  explicit Canvas(cv::Size canvas_size)
      : size(canvas_size),
        color(GL_RGBA16F, size, 1),
        glow(GL_RGBA16F, {std::max(1, size.width / 2), std::max(1, size.height / 2)}, 7),
        color_target({&color}),
        glow_target({&glow}),
        backdrop(size) {
    glTextureParameteri(glow.id(), GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glCreateRenderbuffers(2, buffers);
    glNamedRenderbufferStorageMultisample(buffers[0], kMultisamples, GL_RGBA16F, size.width, size.height);
    glNamedRenderbufferStorageMultisample(buffers[1], kMultisamples, GL_DEPTH_COMPONENT32F, size.width, size.height);
    glCreateFramebuffers(1, &multisampled);
    glNamedFramebufferRenderbuffer(multisampled, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, buffers[0]);
    glNamedFramebufferRenderbuffer(multisampled, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, buffers[1]);
    glCreateFramebuffers(1, &resolved);
    glNamedFramebufferTexture(resolved, GL_COLOR_ATTACHMENT0, color.id(), 0);
    if (glCheckNamedFramebufferStatus(multisampled, GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
      throw std::runtime_error("เตรียมพื้นที่วาดบนการ์ดจอไม่ได้");
    }
  }
  ~Canvas() {
    glDeleteFramebuffers(1, &multisampled);
    glDeleteFramebuffers(1, &resolved);
    glDeleteRenderbuffers(2, buffers);
  }
  Canvas(const Canvas&) = delete;
  Canvas& operator=(const Canvas&) = delete;

  cv::Size size;
  GpuTexture color, glow;
  GpuTarget color_target, glow_target;
  SceneView backdrop;
  GLuint buffers[2] = {};
  GLuint multisampled = 0, resolved = 0;
};

Stage::Stage()
    : actor_(std::make_unique<GpuProgram>((std::string(kDeform) + kActorVertex).c_str(),
                                          (std::string(kVersion) + kLighting + kActorFragment).c_str())),
      hairline_(std::make_unique<GpuProgram>((std::string(kDeform) + kActorVertex).c_str(),
                                             (std::string(kVersion) + "#define HAIRLINE\n" + kLighting + kActorFragment).c_str())),
      shadow_(std::make_unique<GpuProgram>((std::string(kDeform) + kShadowVertex).c_str(), kShadowFragment)),
      fall_(std::make_unique<GpuProgram>(kFallVertex, (std::string(kVersion) + kLighting + kFallFragment).c_str())),
      floor_(std::make_unique<GpuProgram>(kFloorVertex, (std::string(kVersion) + kLighting + kFloorFragment).c_str())),
      backdrop_(std::make_unique<GpuProgram>(kFullscreenVertex, kBackdropFragment)),
      glow_(std::make_unique<GpuProgram>(kFullscreenVertex, kGlowFragment)),
      finish_(std::make_unique<GpuProgram>(kFullscreenVertex, kFinishFragment)),
      shadow_map_(std::make_unique<GpuTexture>(GL_DEPTH_COMPONENT32F, cv::Size(kShadowSize, kShadowSize), 1)) {
  glTextureParameteri(shadow_map_->id(), GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
  glCreateFramebuffers(1, &shadow_target_);
  glNamedFramebufferTexture(shadow_target_, GL_DEPTH_ATTACHMENT, shadow_map_->id(), 0);
  glCreateVertexArrays(1, &empty_array_);
  model_array_ = GpuModel::make_array();
}

Stage::~Stage() {
  glDeleteFramebuffers(1, &shadow_target_);
  glDeleteVertexArrays(1, &empty_array_);
  glDeleteVertexArrays(1, &model_array_);
}

void Stage::set_face(const Face& face, std::shared_ptr<const GpuModel> model) {
  if (face.expression_names.size() > kMaxChannels) throw std::runtime_error("ช่องสีหน้ามากเกินไป");
  face_ = std::move(model);
  skin_tone_ = face.skin_tone;
  joints_ = face.joints;
  joint_parents_ = face.joint_parents;
  nose_.setZero();
  for (const ModelPart& part : face.parts) {
    for (Eigen::Index v = 0; v < part.positions.rows(); ++v) {
      if (std::abs(part.positions(v, 0)) < 0.006f && part.positions(v, 2) > nose_.z()) nose_ = part.positions.row(v).transpose();
    }
  }
}

void Stage::draw_model(const GpuProgram& program, const GpuModel& model, float strands, Pieces pieces) const {
  const GLint relief_range = program.at("relief_range");
  const bool shaded = relief_range >= 0;  // เงาไม่มีสีและไม่มีเลนส์
  for (const auto& piece : model.pieces()) {
    const bool glass = piece->surface == Surface::kLens;
    if (glass && !shaded) continue;
    if (pieces != Pieces::kAll && (pieces == Pieces::kHairline) != piece->hairline()) continue;
    glUniform1i(program.at("vertex_count"), piece->moving_vertices);
    if (piece->offsets != 0) glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, piece->offsets);
    glUniform1i(program.at("surface"), static_cast<int>(piece->surface));
    const cv::Vec3f color = piece->tone == Tone::kSkin   ? skin_tone_
                            : piece->tone == Tone::kHair ? hair_color_
                                                         : cv::Vec3f(1, 1, 1);
    glUniform3f(program.at("tone"), color[2], color[1], color[0]);
    piece->texture.bind(0);
    glUniform1f(relief_range, piece->relief ? kReliefRange : 0.0f);
    if (piece->relief) piece->relief->bind(3);
    GpuModel::use(*piece, model_array_);
    const int bundles = piece->bundle > 0 ? piece->index_count / piece->bundle : 0;
    const int count = bundles > 0 ? cvCeil(static_cast<float>(bundles) * strands) * piece->bundle : piece->index_count;
    if (glass) {
      glEnable(GL_BLEND);
      glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
      glDepthMask(GL_FALSE);
    }
    glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_INT, nullptr);
    if (glass) {
      glDepthMask(GL_TRUE);
      glDisable(GL_BLEND);
    }
  }
}

void Stage::draw_actors(const GpuProgram& program, float strands, Pieces pieces) const {
  for (const auto& model : {outfit_, face_, hair_, glasses_}) {
    if (model) draw_model(program, *model, strands, pieces);
  }
}

void Stage::draw_critters(const GpuProgram& program, const std::vector<CritterFrame>& frames, float strands) const {
  if (frames.empty()) return;
  // สัตว์ใช้ข้อต่อแขนของ shader อย่างเดียว ไม่ตามหัว ลม หรือการหายใจของตัวละคร
  glUniform1i(program.at("channel_count"), 0);
  set(program, "sway", Eigen::Vector3f(Eigen::Vector3f::Zero()));
  set(program, "breath", 0.0f);
  set(program, "mouth_depth", -100.0f);
  for (const CritterFrame& frame : frames) {
    glUniformMatrix4fv(program.at("limbs"), kLimbMatrices, GL_FALSE, frame.bones.front().data());
    draw_model(program, *critter_models_[static_cast<std::size_t>(frame.species)], strands, Pieces::kAll);
  }
}

void Stage::draw(ActorPose pose, const StageView& view, GLuint framebuffer, cv::Size size) {
  std::unique_ptr<Canvas>& kept = canvases_[framebuffer];
  if (!kept || kept->size != size) {
    kept.reset();
    kept = std::make_unique<Canvas>(size);
  }
  Canvas& canvas = *kept;

  // กล้อง
  const float height = blend(0.335f, 1.98f, std::pow(view.zoom, 1.4f));
  const float rise = std::pow(view.zoom, 1.4f);
  const Eigen::Vector3f target(0, blend(0.292f, -0.405f, rise), blend(0.035f, 0.0f, view.zoom));
  const Eigen::Vector3f back(std::sin(view.yaw) * std::cos(view.pitch), std::sin(view.pitch),
                             std::cos(view.yaw) * std::cos(view.pitch));
  const float tangent = std::tan(kFieldOfView / 2);
  Eigen::Vector3f eye = target + back * (height / 2 / tangent);
  eye.y() = std::max(eye.y(), kFloor + 0.08f);
  constexpr float kNear = 0.05f, kFar = 60.0f;
  Eigen::Matrix4f projection = Eigen::Matrix4f::Zero();
  projection(0, 0) = (view.mirrored ? -1.0f : 1.0f) * static_cast<float>(size.height) / static_cast<float>(size.width) / tangent;
  projection(0, 2) = -view.shift;
  projection(1, 1) = 1 / tangent;
  projection(2, 2) = -(kFar + kNear) / (kFar - kNear);
  projection(2, 3) = -2 * kFar * kNear / (kFar - kNear);
  projection(3, 2) = -1;
  const Eigen::Matrix4f clip = projection * look_at(eye, (eye - target).normalized());

  scene_.render(canvas.backdrop, clip, eye);
  const SceneLight light = scene_.light();
  const Air air = scene_.air();
  const auto time = static_cast<float>(view.seconds);
  const Eigen::Vector3f wind = wind_at(air.wind, view.seconds);
  const float flash = air.lightning > 0 ? air.lightning * lightning_at(view.seconds) : 0.0f;

  // แสงหลักมองเห็นส่วนที่อยู่ในภาพพอดี เงาจึงละเอียดเมื่อซูมหน้า
  const bool playful = critter_models_[0] != nullptr;
  const float reach = blend(0.30f, playful ? 1.75f : 1.30f, rise);
  const Eigen::Vector3f lit(0, blend(0.24f, -0.42f, rise), 0);
  Eigen::Matrix4f light_projection = Eigen::Matrix4f::Identity();
  light_projection.diagonal() = Eigen::Vector4f(1 / reach, 1 / reach, -1 / 2.5f, 1);
  const Eigen::Matrix4f light_clip = light_projection * look_at(lit, light.key_direction);

  focus_eyes(pose, joints_, joint_parents_, eye);
  const std::vector<JointTransform<float>> transforms = joint_transforms<float>(joints_, pose.rotations, joint_parents_);
  Eigen::Matrix<float, 16, kJointCount> joints;
  for (int j = 0; j < kJointCount; ++j) {
    Eigen::Matrix4f matrix = Eigen::Matrix4f::Identity();
    matrix.topRows<3>() = transforms[static_cast<std::size_t>(j)];
    joints.col(j) = Eigen::Map<const Eigen::Matrix<float, 16, 1>>(matrix.data());
  }
  Eigen::Matrix4f head = Eigen::Matrix4f::Identity();
  head.topRows<3>() = transforms[kHead];
  head.topRightCorner<3, 1>() += pose.sway;
  inertia_.follow(head.topLeftCorner<3, 3>(), (head * Eigen::Vector4f(0, 0.3f, 0, 1)).head<3>(), view.seconds);
  const float strands = blend(1.0f, 0.45f, std::min(1.0f, view.zoom / 0.5f));  // มองไกลเส้นผมเล็กกว่าพิกเซลมาก
  const std::array<Eigen::Matrix4f, kLimbMatrices> limbs = limb_matrices(pose.limbs);
  std::vector<CritterFrame> critters;
  if (playful) {
    Surroundings around;
    around.seconds = view.seconds;
    around.rise = rise;
    around.yaw = view.yaw;
    around.pitch = view.pitch;
    around.eye = eye;
    around.target = target;
    around.tangent = tangent;
    around.weightless = air.weightless;
    around.head = head;
    around.sway = pose.sway;
    around.crown = Eigen::Vector3f::Zero();
    for (const auto& model : {outfit_, face_, hair_}) {
      if (model) around.crown.y() = std::max(around.crown.y(), model->crown());
    }
    around.nose = nose_;
    around.shoulder = outfit_ ? outfit_->shoulder() : 0.0f;
    critters = critters_.step(around);
  }
  std::vector<GLint> channels;
  std::vector<float> amounts;
  for (std::size_t c = 0; c < pose.expression.size(); ++c) {
    if (std::abs(pose.expression[c]) < 1e-3f) continue;
    channels.push_back(static_cast<GLint>(c));
    amounts.push_back(pose.expression[c]);
  }
  const auto use = [&](const GpuProgram& program) {
    program.use();
    glUniformMatrix4fv(program.at("joints"), kJointCount, GL_FALSE, joints.data());
    glUniformMatrix4fv(program.at("limbs"), kLimbMatrices, GL_FALSE, limbs.front().data());
    glUniform1i(program.at("channel_count"), static_cast<GLint>(channels.size()));
    if (!channels.empty()) {
      glUniform1iv(program.at("channels"), static_cast<GLsizei>(channels.size()), channels.data());
      glUniform1fv(program.at("amounts"), static_cast<GLsizei>(amounts.size()), amounts.data());
    }
    set(program, "sway", pose.sway);
    set(program, "breath", pose.breath);
    set(program, "wind", wind);
    set(program, "swing", inertia_.swing());
    set(program, "twist", inertia_.twist());
    set(program, "time", time);
    set(program, "afloat", air.weightless ? 1.0f : 0.0f);
    set(program, "light_clip", light_clip);
  };

  glDisable(GL_BLEND);
  glEnable(GL_DEPTH_TEST);
  glDepthFunc(GL_LEQUAL);
  glBindFramebuffer(GL_FRAMEBUFFER, shadow_target_);
  glViewport(0, 0, kShadowSize, kShadowSize);
  glClear(GL_DEPTH_BUFFER_BIT);
  glEnable(GL_POLYGON_OFFSET_FILL);
  glPolygonOffset(2.0f, 3.0f);
  glEnable(GL_DEPTH_CLAMP);
  use(*shadow_);
  draw_actors(*shadow_, 0.4f * strands, Pieces::kAll);
  draw_critters(*shadow_, critters, 0.4f * strands);
  glDisable(GL_DEPTH_CLAMP);
  glDisable(GL_POLYGON_OFFSET_FILL);

  glBindFramebuffer(GL_FRAMEBUFFER, canvas.multisampled);
  glViewport(0, 0, size.width, size.height);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  glEnable(GL_MULTISAMPLE);
  glDisable(GL_DEPTH_TEST);
  glBindVertexArray(empty_array_);
  backdrop_->use();
  canvas.backdrop.image().bind(0);
  set(*backdrop_, "blur", static_cast<float>(size.height) * 0.013f * std::pow(std::max(0.0f, 1 - 1.35f * view.zoom), 1.5f));
  set(*backdrop_, "time", time);
  set(*backdrop_, "flash", flash);
  set(*backdrop_, "eye", eye);
  set(*backdrop_, "unproject", Eigen::Matrix4f(clip.inverse()));
  glUniform2f(backdrop_->at("outside"), air.outside.x(), air.outside.y());
  set(*backdrop_, "foliage", air.foliage ? air.wind : 0.0f);
  glDrawArrays(GL_TRIANGLES, 0, 3);

  shadow_map_->bind(1);
  scene_.environment().bind(2);
  const auto use_light = [&](const GpuProgram& program) {
    set(program, "clip", clip);
    set(program, "light_clip", light_clip);
    set(program, "key_direction", light.key_direction);
    set(program, "key_color", light.key_color);
    set(program, "rim_direction", light.rim_direction);
    set(program, "rim_color", light.rim_color);
    set(program, "flash", flash);
  };
  if (view.zoom > 0.35f) {
    glEnable(GL_BLEND);
    glBlendFunc(GL_ZERO, GL_SRC_COLOR);
    floor_->use();
    use_light(*floor_);
    set(*floor_, "level", kFloor);
    set(*floor_, "time", time);
    set(*floor_, "wet", air.rain);
    set(*floor_, "shadow_softness", 0.010f);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glDisable(GL_BLEND);
  }

  glEnable(GL_DEPTH_TEST);
  if (view.mirrored) glFrontFace(GL_CW);  // ภาพกระจกสลับทิศของสามเหลี่ยม
  const Eigen::Matrix<float, 3, 2> eyes = joints_.rightCols<2>();
  const auto use_actor = [&](const GpuProgram& program) {
    use(program);
    use_light(program);
    set(program, "eye", eye);
    set(program, "wet", air.rain);
    set(program, "snow", air.snow);
    set(program, "shadow_softness", 0.0035f / reach);
    set(program, "head_inverse", Eigen::Matrix4f(head.inverse()));
    glUniform3fv(program.at("eye_centers"), 2, eyes.data());
    set(program, "mouth_depth", joints_(2, kLeftEye) + 0.022f);
  };
  use_actor(*hairline_);
  draw_actors(*hairline_, strands, Pieces::kHairline);
  use_actor(*actor_);
  draw_actors(*actor_, strands, Pieces::kOthers);
  draw_critters(*actor_, critters, strands);
  glFrontFace(GL_CCW);
  if (air.rain > 0 || air.snow > 0) {
    const bool flakes = air.snow > 0;
    fall_->use();
    use_light(*fall_);
    set(*fall_, "projection", projection);
    const Eigen::Vector3f right = Eigen::Vector3f::UnitY().cross(back).normalized();
    const Eigen::Vector2f drift = (flakes ? 1.6f : 5.0f) * air.wind * Eigen::Vector2f(-right.x() + 0.35f * right.z(), 0);
    glUniform2f(fall_->at("drift"), drift.x(), drift.y());
    set(*fall_, "time", time);
    set(*fall_, "distance_to_actor", (eye - target).norm());
    set(*fall_, "size_y", static_cast<float>(size.height));
    glUniform1i(fall_->at("flakes"), flakes ? 1 : 0);
    glBindVertexArray(empty_array_);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glDepthMask(GL_FALSE);
    glDrawArrays(GL_TRIANGLES, 0, 6 * cvRound(flakes ? 2600 * air.snow : 3600 * air.rain));
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
  }
  glDisable(GL_DEPTH_TEST);

  glBlitNamedFramebuffer(canvas.multisampled, canvas.resolved, 0, 0, size.width, size.height, 0, 0, size.width,
                         size.height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
  glBindVertexArray(empty_array_);
  canvas.glow_target.bind();
  glow_->use();
  canvas.color.bind(0);
  set(*glow_, "exposure", light.exposure);
  glDrawArrays(GL_TRIANGLES, 0, 3);
  glGenerateTextureMipmap(canvas.glow.id());

  glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
  glViewport(0, 0, size.width, size.height);
  finish_->use();
  canvas.color.bind(0);
  canvas.glow.bind(1);
  set(*finish_, "exposure", light.exposure);
  glDrawArrays(GL_TRIANGLES, 0, 3);
}

}  // namespace cloneface
