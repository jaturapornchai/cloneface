#include "live_face/scene_style.h"

namespace cloneface {
namespace {

// shader อัดช่องว่างออกเพื่อให้อยู่ใต้ 15,000 ไบต์
constexpr char kShader[] = R"(
float entrance(vec3 ro,vec3 rd) { return 0.0; }
float smin(float a,float b,float k) { float h = clamp(0.5 + 0.5*(b - a) / k,0.0,1.0); return mix(b,a,h) - k*h*(1.0 - h); }
float limb(vec3 p,vec3 a,vec3 b,float ra,float rb) {
vec3 pa = p - a,ba = b - a;
float h = clamp(dot(pa,ba) / dot(ba,ba),0.0,1.0);
return length(pa - ba*h) - mix(ra,rb,h);
}
float blob(vec3 p,vec3 r) { return (length(p / r) - 1.0)*min(r.x,min(r.y,r.z)); }
float sauropod(vec3 q) {
float bound = box(q - vec3(-0.8,3.9,0),vec3(7.2,4.3,1.9));
if (bound > 0.4) return bound;
float d = blob(q - vec3(0.1,3.1,0),vec3(2.3,1.5,1.25));
d = smin(d,blob(q - vec3(-1.3,3.25,0),vec3(1.5,1.45,1.15)),0.5);
float neck = limb(q,vec3(1.5,3.3,0),vec3(3.0,4.6,0),0.95,0.52);
neck = smin(neck,limb(q,vec3(3.0,4.6,0),vec3(3.7,6.2,0),0.52,0.31),0.3);
neck = smin(neck,limb(q,vec3(3.7,6.2,0),vec3(4.5,7.15,0),0.31,0.22),0.25);
neck = smin(neck,limb(q,vec3(4.55,7.2,0),vec3(5.4,6.95,0),0.31,0.16),0.08);
d = smin(d,neck,0.55);
float tail = limb(q,vec3(-2.1,3.35,0),vec3(-4.2,2.5,0),0.95,0.48);
tail = min(tail,limb(q,vec3(-4.2,2.5,0),vec3(-6.0,1.5,0),0.48,0.23));
tail = min(tail,limb(q,vec3(-6.0,1.5,0),vec3(-7.8,1.45,0),0.23,0.03));
d = smin(d,tail,0.4);
vec3 m = vec3(q.x - step(q.z,0.0)*0.75,q.y,abs(q.z));
float legs = min(limb(m,vec3(1.25,2.8,0.75),vec3(1.55,1.35,0.85),0.6,0.36),limb(m,vec3(1.55,1.35,0.85),vec3(1.45,0.2,0.85),0.36,0.34));
legs = min(legs,min(limb(m,vec3(-1.55,2.8,0.75),vec3(-1.05,1.45,0.9),0.75,0.42),limb(m,vec3(-1.05,1.45,0.9),vec3(-1.45,0.2,0.9),0.42,0.38)));
return smin(d,legs,0.28);
}
vec3 rex_local(vec3 p) {
vec3 q = p - vec3(5.4,F - 0.08,-16.0);
q.xz = mat2(-0.91,-0.42,0.42,-0.91)*q.xz;
return q;
}
vec2 rex(vec3 q,vec2 d) {
float bound = box(q - vec3(-0.4,2.3,0),vec3(4.6,2.5,1.3));
if (bound > 0.4) return add(d,bound,4.0);
float body = blob(q - vec3(-0.1,2.35,0),vec3(1.2,0.88,0.74));
body = smin(body,blob(q - vec3(0.95,2.62,0),vec3(1.1,0.82,0.64)),0.4);
body = smin(body,limb(q,vec3(1.45,2.85,0),vec3(2.35,3.65,0),0.6,0.4),0.3);
vec3 w = q*vec3(1,1,1.25);
float head = limb(w,vec3(2.35,3.82,0),vec3(3.65,3.74,0),0.46,0.25)*0.82;
head = smin(head,blob(vec3(q.x - 2.6,q.y - 4.18,abs(q.z) - 0.24),vec3(0.28,0.14,0.12)),0.1);
head = min(head,limb(w,vec3(2.3,3.28,0),vec3(3.45,2.82,0),0.27,0.12)*0.82);
body = smin(body,head,0.16);
float tail = limb(q,vec3(-0.8,2.5,0),vec3(-2.6,2.3,0),0.7,0.38);
tail = min(tail,limb(q,vec3(-2.6,2.3,0),vec3(-4.6,2.55,0),0.38,0.04));
body = smin(body,tail,0.35);
vec3 m = vec3(q.x - (q.z > 0.0 ? 0.45 : -0.35),q.y,abs(q.z));
float leg = limb(m,vec3(-0.1,2.35,0.55),vec3(0.45,1.35,0.72),0.5,0.25);
leg = smin(leg,limb(m,vec3(0.45,1.35,0.72),vec3(-0.2,0.65,0.72),0.24,0.15),0.1);
leg = min(leg,limb(m,vec3(-0.2,0.65,0.72),vec3(0.08,0.14,0.72),0.15,0.14));
leg = min(leg,limb(vec3(m.x,m.y,abs(m.z - 0.72)),vec3(0.08,0.13,0.04),vec3(0.62,0.08,0.15),0.14,0.06));
body = smin(body,leg,0.18);
m = vec3(q.xy,abs(q.z));
float arm = min(limb(m,vec3(1.7,2.35,0.5),vec3(1.95,1.85,0.62),0.15,0.09),limb(m,vec3(1.95,1.85,0.62),vec3(2.45,1.95,0.56),0.09,0.04));
d = add(d,smin(body,arm,0.06),4.0);
d = add(d,length(m - vec3(2.78,4.04,0.34)) - 0.085,6.0);
float cx = (fract(q.x / 0.16) - 0.5)*0.16;
float up = 3.47 - 0.05*(q.x - 2.6) - q.y,down = q.y - (3.52 - 0.39*(q.x - 2.3));
float tooth = max(length(vec2(cx,m.z - 0.27 + 0.08*(q.x - 2.6))) - 0.036*(1.0 - up / 0.13),max(-up - 0.05,up - 0.11));
tooth = min(tooth,max(length(vec2(cx,m.z - 0.18 + 0.07*(q.x - 2.6))) - 0.028*(1.0 - down / 0.1),max(-down - 0.05,down - 0.08)));
return add(d,max(tooth,max(2.65 - q.x,q.x - 3.7))*0.6,5.0);
}
float fronds(vec3 q,float n,float L,float rise,float droop,float turn) {
float a = atan(q.z,q.x) + turn;
float id = floor(a*n / 6.28318 + 0.5);
a -= id*6.28318 / n;
vec2 f = length(q.xz)*vec2(cos(a),sin(a));
float h = hash1(mod(id,n) + turn*13.0),len = L*(0.7 + 0.4*h);
float x = clamp(f.x,0.0,len),u = x / len;
float y = x*rise*(0.6 + 0.8*h) - droop*x*x / len;
float wide = min(0.19*len*sin(PI*(0.1 + 0.9*u)),0.34*x + 0.02)*(0.22 + 0.78*sqrt(abs(sin((x - abs(f.y)*0.8)*30.0 / L))));
float blade = max(abs(q.y - y - 0.25*abs(f.y))*0.55 - 0.014,abs(f.y) - wide);
float rib = length(vec2((q.y - y)*0.6,f.y)) - 0.022*(1.15 - u);
return max(min(blade,rib),f.x - len)*0.75;
}
vec2 fern(vec3 p,vec2 at,float L,float trunk,vec2 d) {
vec3 q = p - vec3(at.x,F - 0.05,at.y);
float bound = max(length(q.xz) - L*1.15,q.y - trunk - L*0.9);
if (bound > 0.3) return add(d,bound,7.0);
float turn = hash2(at)*6.0;
if (trunk > 0.0) {
float bark = 0.035*abs(sin(q.y*17.0 + atan(q.z,q.x)*3.0));
d = add(d,max(length(q.xz) - 0.08 - 0.07*L + 0.02*q.y - bark,q.y - trunk)*0.8,9.0);
q.y -= trunk;
}
float leaves = fronds(q,9.0,L,1.1,1.15,turn);
leaves = min(leaves,fronds(q,6.0,L*0.72,2.0,1.3,turn + 2.1));
return add(d,leaves,7.0);
}
float ground(vec2 p) {
float r = length(p);
float h = F + smoothstep(1.9,4.0,r)*0.16*(noise(vec3(p*0.8,1.0)) - 0.4) + smoothstep(34.0,60.0,r)*4.0*noise(vec3(p*0.06,2.0));
vec2 w = (p - vec2(-0.5,-10.5)) / vec2(8.0,4.6);
return h - 0.5*smoothstep(1.15,0.6,length(w) + 0.5*(noise(vec3(p*0.6,7.0)) - 0.5));
}
float mossy(vec2 p) { return smoothstep(0.42,0.62,fbm(vec3(p*0.6,3.0),2)*1.25); }
vec2 map(vec3 p) {
float r = length(p.xz),h = p.y - ground(p.xz);
float tuft = 0.0;
if (h < 0.3 && r > 1.8) tuft = (0.11*noise(vec3(p.xz*19.0,2.0)) + 0.05*noise(vec3(p.xz*53.0,5.0)))*mossy(p.xz)*smoothstep(1.8,2.3,r);
vec2 d = vec2((h - tuft)*0.6,1.0);
d = add(d,p.y - F + 0.13,8.0);
if (r < 12.0 && p.y < F + 1.6) {
vec3 q = p - vec3(2.9,F + 0.1,-3.2);
float rock = min(length(q) - 0.3,length(p - vec3(-4.3,F,-2.3)) - 0.42);
rock = min(rock,length((p - vec3(7.6,F + 0.1,1.0))*vec3(1,1.4,1)) - 0.8);
rock = min(rock,length((p - vec3(-7.4,F + 0.1,1.6))*vec3(1,1.3,1)) - 0.9);
if (rock < 0.3) rock += 0.24*(fbm(p*3.5,3) - 0.45);
d = add(d,rock*0.7,2.0);
float wood = limb(p,vec3(3.0,F + 0.14,-5.0),vec3(5.6,F + 0.2,-3.6),0.24,0.19);
if (wood < 0.2) wood += 0.05*noise(p*vec3(14,30,14));
d = add(d,wood*0.8,9.0);
q = p - vec3(-2.35,F,-3.1);
float nest = length(vec2(length(q.xz) - 0.43,q.y - 0.05)) - 0.11;
if (nest < 0.2) nest += 0.09*(noise(q*vec3(22,40,22)) - 0.5);
d = add(d,nest*0.6,9.0);
vec3 e = vec3(abs(q.x) - 0.15,q.y - 0.17,abs(q.z) - 0.11);
d = add(d,blob(e,vec3(0.13,0.18,0.13)),10.0);
}
d = add(d,sauropod(p - vec3(-8.1,F - 0.1,-30.0)),3.0);
vec3 far = p - vec3(-34.0,F,-5.0);
far.xz = vec2(far.z,-far.x);
d = add(d,sauropod(far),3.0);
d = rex(rex_local(p),d);
d = fern(p,vec2(-3.9,-5.4),1.5,0.0,d);
d = fern(p,vec2(4.6,-6.8),1.4,0.0,d);
d = fern(p,vec2(-7.2,-9.5),2.5,0.0,d);
d = fern(p,vec2(8.3,-9.0),1.7,1.7,d);
d = fern(p,vec2(-9.0,-1.0),2.4,0.0,d);
d = fern(p,vec2(9.4,-0.5),2.3,0.0,d);
d = fern(p,vec2(-8.0,5.0),1.8,1.2,d);
d = fern(p,vec2(8.0,5.5),1.8,0.0,d);
d = fern(p,vec2(-13.5,-17.0),2.4,2.6,d);
d = fern(p,vec2(13.5,-22.0),2.6,4.2,d);
if (r > 12.0) {
vec2 cell = floor(p.xz / 7.0),mid = (cell + 0.5)*7.0;
float edge = 3.5 - max(abs(p.x - mid.x),abs(p.z - mid.y));
d.x = min(d.x,edge + 0.4);
vec2 at = mid + vec2(hash2(cell),hash2(cell + 5.0)) - 0.5;
bool open = at.y < 6.0 && at.y > -38.0 && abs(at.x) < 15.0;
if (length(at) > 14.0 && !open && !(at.y > 5.0 && r < 20.0) && !(abs(at.x + 34.0) < 7.0 && abs(at.y + 5.0) < 9.0)) {
float k = hash2(cell + 2.0);
d = fern(p,at,1.6 + 1.0*k,k < 0.35 ? 0.0 : 1.0 + 4.0*hash2(cell + 9.0),d);
}
}
return d;
}
vec3 haze() { return mix(vec3(0.80,0.78,0.62),mix(vec3(0.42,0.47,0.50),vec3(0.76,0.80,0.86),snow)*mix(1.0,0.75,rain),min(gloom*1.2,1.0)); }
vec3 sky(vec3 rd) {
float clear = 1.0 - smoothstep(0.0,0.7,gloom);
float a = atan(rd.x,-rd.z),e = rd.y / max(length(rd.xz),0.05);
vec3 color = mix(vec3(1.55,1.10,0.58),vec3(0.09,0.36,0.66),pow(smoothstep(-0.02,0.30,rd.y),0.65));
if (rd.y > 0.0) {
vec3 q = vec3(rd.xz / (rd.y + 0.13)*1.1,4.0);
float c = smoothstep(0.52,0.80,fbm(q + 0.6*fbm(q*2.1,3),6));
color = mix(color,mix(vec3(1.05,0.78,0.72),vec3(2.2,1.7,1.1),fbm(q*2.0 + 3.0,3)),c*smoothstep(0.02,0.14,rd.y)*0.85);
}
if (gloom > 0.0) {
float thick = fbm(vec3(rd.xz / (max(rd.y,0.0) + 0.16)*0.8,6.0),5);
color = mix(color,haze()*mix(1.3,0.4,smoothstep(0.30,0.68,thick)),1.0 - clear);
}
float x = a + 0.25;
float up = e - 0.15;
if (up > -0.01) {
float drift = x - up*1.3 - 0.6*up*up,width = 0.022 + up*0.55;
float puff = fbm(vec3(drift*38.0,up*34.0,3.0),5);
float smoke = smoothstep(width,width*0.2,abs(drift + 0.09*(puff - 0.5)))*smoothstep(0.28,0.55,puff)*smoothstep(-0.01,0.02,up);
color = mix(color,mix(vec3(0.20,0.16,0.15),vec3(0.85,0.70,0.58),smoothstep(0.35,0.65,puff)*smoothstep(0.02,-0.04,drift)),smoke*0.85*(1.0 - 0.5*gloom));
}
float slope = 0.165 - 0.42*abs(x) + 0.16*x*x + 0.012*(fbm(vec3(x*40.0,1.0,1.0),4) - 0.5);
if (e < min(slope,0.152 + 0.006*noise(vec3(x*160.0)))) {
float gully = fbm(vec3(x*70.0 / (0.25 + abs(x)),e*14.0,2.0),4);
vec3 rock = mix(vec3(0.17,0.20,0.25),vec3(0.44,0.34,0.30),smoothstep(0.35,0.65,gully)*smoothstep(0.05,-0.05,x));
color = mix(haze(),rock*mix(1.0,0.7,gloom),0.66 - 0.25*max(rain,snow));
}
vec2 ra = vec2(sin(a),cos(a));
for (int i = 0; i < 3; ++i) {
float k = float(i);
float top = 0.075 - 0.028*k + (0.09 - 0.012*k)*(fbm(vec3(ra*(2.6 + k),7.0*k + 2.0),5) - 0.5);
top += (0.014 + 0.006*k)*(noise(vec3(ra*(55.0 - 10.0*k),k)) - 0.3) + 0.008*noise(vec3(ra*190.0,k));
if (e < top) {
vec3 leaf = mix(vec3(0.20,0.33,0.34),vec3(0.055,0.14,0.055),k*0.5)*(0.65 + 0.8*fbm(vec3(a*55.0,e*130.0,k),4));
leaf = mix(leaf,vec3(0.8),snow*0.45);
color = mix(haze(),leaf*mix(1.0,0.7,gloom),(0.42 + 0.2*k)*(1.0 - 0.4*max(rain,snow)));
}
float mist = smoothstep(0.028 - 0.012*k,-0.02,e)*(0.45 + 0.6*noise(vec3(ra*9.0,k + e*60.0)));
color = mix(color,haze()*1.18,clamp(mist,0.0,1.0)*0.55);
}
for (int i = 0; i < 5; ++i) {
vec4 b = vec4[](vec4(.10,.165,.030,.3),vec4(.21,.135,.018,-.2),vec4(1.05,.15,.040,.2),vec4(-1.2,.14,.034,-.3),vec4(1.35,.17,.022,.1))[i];
vec2 w = vec2(a - b.x,e - b.y) / b.z;
if (abs(w.x) > 1.3 || abs(w.y) > 1.0) continue;
w.y -= b.w*w.x;
float x2 = abs(w.x),wing = abs(w.y - 0.55*x2 + 0.42*x2*x2) - 0.17*(1.0 - x2);
float head = length((w - vec2(0.22,0.12))*vec2(1.0,3.2)) - 0.3;
if (min(max(wing,x2 - 1.0),min(head,length(w*vec2(2.6,1.6)) - 0.45)) < 0.0) color = mix(color,vec3(0.07,0.055,0.05),0.8*clear);
}
return color;
}
vec3 fog(vec3 color,vec3 p,float t) {
float amount = 1.0 - exp(-(0.0065 + 0.022*max(rain,snow))*t);
float low = smoothstep(2.6,-0.6,p.y)*smoothstep(13.0,38.0,t)*smoothstep(0.25,0.75,fbm(vec3(p.x*0.12,p.y*0.5,p.z*0.12),3));
return mix(color,haze()*1.05,max(amount,low*0.75));
}
vec3 surface(vec3 p,vec3 n,vec3 rd,float m) {
vec3 base = vec3(0.3),bump = vec3(noise(p*17.0),noise(p*17.0 + 7.0),noise(p*17.0 + 13.0)) - 0.5;
float gloss = 0.0,through = 0.0;
if (m < 1.5) {
float moss = mossy(p.xz),grain = noise(p*75.0);
base = mix(vec3(0.13,0.085,0.045),vec3(0.30,0.20,0.10),fbm(p*2.3,4))*(0.65 + 0.7*grain);
base = mix(base,mix(vec3(0.045,0.11,0.012),vec3(0.19,0.28,0.035),fbm(p*4.0,3))*(0.5 + noise(vec3(p.xz*53.0,5.0))),moss);
float pebble = smoothstep(0.70,0.76,noise(p*14.0));
base = mix(base,vec3(0.23,0.19,0.14)*(0.6 + grain),pebble*(1.0 - moss));
n = normalize(n + bump*0.5*(1.0 - moss));
} else if (m < 2.5) {
base = mix(vec3(0.16,0.14,0.12),vec3(0.36,0.32,0.26),fbm(p*5.0,4));
base = mix(base,vec3(0.07,0.15,0.02),smoothstep(0.45,0.8,n.y + noise(p*7.0) - 0.5));
n = normalize(n + bump*0.6);
} else if (m < 3.5) {
base = mix(vec3(0.105,0.125,0.10),vec3(0.31,0.27,0.17),smoothstep(0.35,0.68,fbm(p*1.4,4)));
base *= 1.0 - 0.45*smoothstep(0.55,0.72,noise(p*3.6));
base = mix(base,vec3(0.42,0.36,0.25),smoothstep(0.1,-0.7,n.y));
base *= 0.82 + 0.3*noise(p*vec3(11.0,3.0,3.0)) + 0.1*noise(p*22.0);
n = normalize(n + bump*0.45);
if (length(p.xy - vec2(-3.12,F + 7.12)) < 0.085 && p.z < -29.0) base = vec3(0.012);
} else if (m < 4.5) {
vec3 q = rex_local(p);
base = mix(vec3(0.22,0.095,0.030),vec3(0.46,0.26,0.085),fbm(p*2.2,4));
float stripe = smoothstep(0.35,0.75,sin(q.x*7.5 + 3.5*noise(q*2.2) - q.y*1.4))*smoothstep(2.2,2.9,q.y + 0.25*n.y)*step(q.x,2.9);
base = mix(base,vec3(0.045,0.025,0.012),stripe*0.9);
base = mix(base,vec3(0.50,0.37,0.19),smoothstep(0.0,-0.75,n.y));
base *= 0.6 + 0.75*noise(p*14.0) + 0.15*noise(p*40.0);
float inside = max(abs(q.y - (3.45 - 0.22*(q.x - 2.4))) - 0.12 - 0.12*(q.x - 2.4),abs(q.z) - 0.27);
if (q.x > 2.3 && q.x < 3.6 && inside < 0.04) base = vec3(0.24,0.025,0.022);
n = normalize(n + bump*0.65);
gloss = 0.03;
} else if (m < 5.5) base = vec3(0.50,0.38,0.19);
else if (m < 6.5) { base = abs(rex_local(p).x - 2.81) < 0.022 ? vec3(0.01) : vec3(0.95,0.55,0.03); gloss = 0.4; }
else if (m < 7.5) {
base = mix(vec3(0.025,0.105,0.012),vec3(0.17,0.31,0.025),fbm(p*1.7,3))*(0.7 + 0.6*noise(p*23.0));
base = mix(base,vec3(0.40,0.33,0.04),smoothstep(0.62,0.82,noise(p*0.9)));
n = dot(n,rd) > 0.0 ? -n : n;
through = 0.6;
} else if (m < 9.5) base = mix(vec3(0.075,0.042,0.022),vec3(0.24,0.15,0.075),fbm(p*vec3(9,26,9),4));
else { base = vec3(0.80,0.70,0.50)*(1.0 - 0.6*smoothstep(0.60,0.70,noise(p*23.0))); gloss = 0.08; }
if (snow > 0.0) {
float cover = m < 1.5 ? smoothstep(0.36,0.60,fbm(vec3(p.xz*2.0,4.0),4) + 0.3*noise(vec3(p.xz*21.0,1.0)) - 0.1) : smoothstep(0.35,0.85,n.y + 0.5*(noise(p*8.0) - 0.5));
base = mix(base,vec3(0.80,0.84,0.90),snow*cover*0.95);
through *= 1.0 - 0.6*snow*cover;
}
base *= mix(1.0,0.68,rain);
float ao = occlusion(p,n);
float wrap = max((dot(n,sun) + through) / (1.0 + through),0.0);
vec3 light = sun_color*wrap*shadow(p + n*0.02,sun,25.0);
light += mix(mix(vec3(0.24,0.22,0.10),vec3(0.45,0.66,0.88),n.y*0.5 + 0.5),haze()*1.05,min(gloom,1.0))*ao;
light += vec3(0.9,0.85,0.6)*pow(max(dot(n,normalize(vec3(0.7,0.3,-0.65))),0.0),2.0)*(1.0 - gloom)*ao;
vec3 color = base*light;
gloss += rain*(m < 6.5 ? 0.12 : 0.04);
if (gloss > 0.0) {
vec3 r = reflect(rd,n);
r.y = abs(r.y);
color += gloss*(0.06 + 0.94*pow(1.0 - max(dot(-rd,n),0.0),5.0))*sky(r)*ao;
}
return color;
}
vec3 shade(vec3 p,vec3 n,vec3 rd,float m,float t) {
if (m > 7.5 && m < 8.5) {
vec3 ripple = vec3(noise(p*vec3(2.2,1,5.0)) - 0.5,0,noise(p*vec3(2.2,1,5.0) + 9.0) - 0.5)*(0.025 + 0.06*rain);
vec3 r = reflect(rd,normalize(vec3(0,1,0) + ripple));
r.y = abs(r.y);
vec2 hit = march(p + vec3(0,0.01,0),r,60.0);
vec3 q = p + r*hit.x;
vec3 seen = hit.x < 0.0 ? sky(r) : fog(surface(q,normal_at(q,0.004),r,hit.y),q,hit.x);
float fresnel = 0.10 + 0.90*pow(1.0 - max(-rd.y,0.0),5.0);
vec3 water = mix(vec3(0.035,0.050,0.020),seen*vec3(0.80,0.90,0.82),fresnel);
water = mix(water,vec3(0.09,0.19,0.02),smoothstep(0.62,0.70,fbm(vec3(p.xz*1.6,0.0),4))*0.8);
return fog(water,p,t);
}
return fog(surface(p,n,rd,m),p,t);
}
)";

}  // namespace

const SceneStyle& dinosaur_scene() {
  static const SceneStyle style = {
      L"ยุคไดโนเสาร์", kShader,
      {Eigen::Vector3f(-0.52f, 0.62f, 0.58f).normalized(), {4.6f, 3.8f, 2.6f}, Eigen::Vector3f(0.70f, 0.45f, -0.60f).normalized(), {1.1f, 1.0f, 0.65f}, 0.76f},
      {.wind = 1, .rain = 1, .snow = 1, .lightning = 1, .foliage = true}, 0.88f};
  return style;
}

}  // namespace cloneface
