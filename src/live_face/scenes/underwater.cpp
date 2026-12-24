#include "live_face/scene_style.h"

namespace cloneface {
namespace {

constexpr char kShader[] = R"(
#define V vec3
#define S smoothstep
float entrance(V ro,V rd){return 0.;}
const V BEAM=normalize(V(.42,.88,-.16));// ทิศลำแสงจากผิวน้ำ
const V TURTLE=V(2.35,.36,-5.),WRECK=V(-6.5,-.6,-18.);
const V TX=normalize(V(-.86,.13,.50));
const V TY=normalize(V(0.,1.,.72)- TX*dot(V(0.,1.,.72),TX));
const V TZ=cross(TX,TY);
// ปะการัง: x, z, ขนาด, ชนิด (0 สมอง 1 เขากวาง 2 พัด 3 ฟองน้ำ 4 โต๊ะ 5 สาหร่าย 6 โขดหิน)
const vec4 REEF[30]=vec4[](
vec4(-1.95,-2.2,.40,0),vec4(2.15,-2.7,.72,1),vec4(-5.6,-4.1,.75,2),vec4(1.7,-4.4,.62,3),vec4(-3.9,-2.7,.72,4),
vec4(3.3,-3.6,.90,5),vec4(-3.7,-6.,1.05,5),vec4(3.9,-1.5,.55,0),vec4(-3.6,-.7,.80,1),vec4(-4.6,-9.,1.35,6),
vec4(5.2,-9.6,1.5,6),vec4(-1.2,-8.3,.95,1),vec4(1.2,-9.2,.65,0),vec4(2.5,-6.5,1.,2),vec4(-2.6,-6.6,.9,3),
vec4(.6,-16.,1.7,6),vec4(-6.3,-12.,1.7,5),vec4(6.6,-13.,1.9,5),vec4(2.4,-12.5,1.3,5),vec4(-9.5,-3.6,1.5,6),
vec4(8.8,-3.4,1.5,6),vec4(-6.5,-.4,.95,2),vec4(6.,-1.8,.85,3),vec4(6.5,-6.2,.95,4),vec4(-7.,-6.6,1.1,1),
vec4(-8.5,1.7,1.5,5),vec4(8.4,1.,1.7,5),vec4(-11.,-10.,2.2,6),vec4(11.2,-6.9,1.3,1),vec4(10.,-17.,2.6,6));
const vec4 SCHOOL[5]=vec4[](vec4(-2.7,1.55,-6.2,.35),vec4(3.6,1.65,-8.6,2.85),vec4(-9.2,1.2,-4.5,1.9),vec4(1.55,-.55,-1.9,2.7),vec4(-6.,.4,-2.8,1.3));

const vec2 SPAN[7]=vec2[](vec2(1.15,1.6),vec2(1.15,1.5),vec2(1.75,2.),vec2(.65,1.4),vec2(1.25,1.1),vec2(.55,1.7),vec2(1.55,1.7));
float ell(V p,V r){float a=length(p/r),b=length(p/(r*r));return a*(a-1.)/b;}
float capsule(V p,V a,V b,float r){V q=p-a,s=b-a;return length(q-s*clamp(dot(q,s)/dot(s,s),0.,1.))- r;}
mat2 rot(float a){return mat2(cos(a),sin(a),-sin(a),cos(a));}
float ripple(vec2 p){return sin(p.x*4.+p.y*14.+2.5*sin(p.x*1.7-p.y*.6)+ 1.5*sin(p.y*2.9+p.x));}
float ground(vec2 p){
float r=length(p),h=F;
if(r>.8&&r<14.)h +=.012*S(.8,2.3,r)*S(14.,8.,r)*ripple(p);
if(r>9.)h +=S(9.,18.,r)*.3*(noise(V(p*.25,5.))- .4)+ S(16.,40.,r)*1.1*noise(V(p*.09,1.));
return h;
}
float coral(V q,float s,int kind){
if(kind==0){
float d=length((q-V(0,s*.45,0))*V(1,1.2,1))- s;
if(d>.08)return d*.8;
float g=abs(sin(noise(q*5.5/sqrt(s))*24.));
return(d-.030*S(0.,.7,g))*.55;
}
if(kind==1){
V p=q/s;
float d=capsule(p,V(0,-.2,0),V(0,.3,0),.085),k=1.;
p.y -=.26;
for(int i=0;i<4;++i){
p.xz=abs(rot(.75)*p.xz);
p.xy=rot(.52)*p.xy;
p.zy=rot(.36)*p.zy;
d=min(d,capsule(p,V(0),V(0,.36,0),.058-.008*float(i))*k);
p.y -=.34;
p*=1.2;k/=1.2;
}
return d*s*.85;
}
if(kind==2){
q.xz=rot(q.x>0.?0.:.001)*q.xz;
float z=q.z-.07*sin(q.x*5./s)*q.y/s;
float stem=capsule(q,V(0,-.1,0),V(0,s*.45,0),.045*s);
vec2 v=q.xy-vec2(0,s*.25);
float r=length(v),a=atan(v.x,v.y);
float edge=s*(1.35+.35*noise(V(a*5.,s*9.,1.)));
float fan=max(max(abs(z)- .011,r-edge),(abs(a)- 1.25)*r);
if(fan<.03){
float w=noise(V(v*7./s,3.));
float ray=(.5-abs(fract(a*10.+w*1.7)- .5))*r/10.-.008;
float ring=(.5-abs(fract(r*11.+w*1.4)- .5))/11.-.0055;
fan=max(fan,min(ray,ring));
}
return min(fan*.7,stem);
}
if(kind==3){
float d=1e9;
for(int i=0;i<4;++i){
float a=float(i)*2.4,h=s*(.55+.75*hash1(float(i)*3.3+s));
vec2 o=vec2(cos(a),sin(a))*s*(i==0?0.:.33);
vec2 c=q.xz-o*(1.+.5*q.y/s);
float rad=s*(.11+.05*q.y/s);
float tube=max(abs(length(c)- rad)- .022*s,abs(q.y-h*.5)- h*.5);
d=min(d,tube+.006*sin(q.y*60.+float(i)));
}
return d*.8;
}
if(kind==4){
float r=length(q.xz),bump=noise(q*14.);
float top=length(vec2(max(r-s*.95,0.),q.y-s*.72-.12*r*r/s-.05*bump))- .035;
float stem=max(r-s*(.16+.5*pow(max(q.y/s-.25,0.),2.)),q.y-s*.72);
return min(top,stem)*.6;
}
if(kind==5){
float d=1e9;
for(int i=0;i<5;++i){
float a=float(i)*2.4,h=s*(.7+.9*hash1(float(i)+ s*7.));
V p=q-V(cos(a),0,sin(a))*s*.20;
p.xz -=vec2(sin(q.y*3.1+a),sin(q.y*2.3+a*2.))*.11*q.y;
p.xz=rot(a*1.7+q.y*.9)*p.xz;
float wide=.062*s*clamp(1.-q.y/h,0.,1.)+ .008+.012*sin(q.y*21.+a);
d=min(d,max(length(vec2(max(abs(p.x)- wide,0.),p.z))- .007,abs(q.y-h*.5)- h*.5));
}
return d*.6;
}
float d=ell(q-V(0,s*.25,0),V(1.15,.80,.95)*s);
if(d<.35)d +=.55*s*(fbm(q*2.3/s+s,3)- .45)+ .05*noise(q*9.);
// ปะการังนิ้วบนยอดหิน
for(int i=0;i<5;++i){
float a=float(i)*2.4+s*5.,r=s*.16*float(i);
V base=V(cos(a)*r,s*(.90-.04*float(i)),sin(a)*r*.8);
d=min(d,capsule(q,base,base+V(cos(a)*.12,.30+.2*hash1(a),sin(a)*.12)*s,.055*s));
}
return d*.6;
}
// คืนพิกัดในตัวปลาที่ใกล้สุดและระยะ
vec4 school(V p,int k){
vec4 c=SCHOOL[k],best=vec4(0,0,0,.3);
float size=k==3?.85:k==2?1.15:1.25;
int count=k==3?7:k==2?16:11;
for(int i=0;i<count;++i){
float id=float(i)+ 23.*float(k);
V at=c.xyz+(V(hash1(id+.3),hash1(id+7.1),hash1(id+13.7))- .5)*(k==3?V(1.1,.5,.8):V(2.3,1.15,1.7));
V q=p-at;
float rough=dot(q,q);
if(rough>.16){if(rough<(best.w+.25)*(best.w+.25))best.w=sqrt(rough)- .25;continue;}
float h=c.w+.5*(hash1(id+5.)- .5);
q.xz=vec2(dot(q.xz,vec2(cos(h),sin(h))),dot(q.xz,vec2(-sin(h),cos(h))));
q.xy=rot((hash1(id+2.)- .5)*.35)*q.xy;
q/=size;
float body=ell(q,V(.125,k==2?.055:.072,.028));
float tail=max(max(abs(q.z)- .006,abs(q.y)-(-q.x-.085)*.95),max(q.x+.09,-q.x-.175))*.7;
float fin=max(ell(q-V(-.015,0.,0),V(.09,k==2?.075:.098,.007)),-q.x-.09);
float d=min(min(body,tail),fin)*size;
if(d<best.w)best=vec4(q,d);
}
return best;
}
V turtle_local(V p){V q=(p-TURTLE)/1.3;return V(dot(q,TX),dot(q,TY),dot(q,TZ));}
float turtle(V q){
float shell=max(ell(q-V(-.02,.02,0),V(.47,.22,.37)),-q.y-.03);
shell=min(shell,ell(q-V(-.02,-.02,0),V(.45,.085,.355)));
float head=min(ell(q-V(.62,.05,0),V(.14,.10,.10)),capsule(q,V(.34,-.01,0),V(.56,.04,0),.068));
V s=V(q.x,q.y,abs(q.z));
vec2 f=vec2(s.x-.24,s.z-.27);
float along=dot(f,vec2(-.52,.854)),across=dot(f,vec2(.854,.52));
float front=ell(V(across-.30*along*along,s.y+.02+.28*along*along,along-.28),V(.11,.028,.36));
f=vec2(s.x+.36,s.z-.21);
along=dot(f,vec2(-.75,.66));across=dot(f,vec2(.66,.75));
float rear=ell(V(across,s.y+.03,along-.10),V(.09,.024,.18));
return min(min(shell,head),min(front,rear));
}
V wreck_local(V p){
V q=p-WRECK;
q.xz=rot(.42)*q.xz;
q.xy=rot(-.13)*q.xy;
q.yz=rot(.24)*q.yz;
return q;
}
float wreck(V q){
float u=clamp(q.x/6.,-1.,1.),u2=u*u;
float width=1.9*sqrt(max(1.-u2*u2,.015)),keel=1.*u2*u2,deck=2.3+.8*u2;
float sec=(length(vec2(q.z/width,min(q.y-deck,0.)/(deck-keel)))- 1.)*min(width,1.6);
float hull=max(max(abs(sec+.09)- .09,q.y-deck),abs(q.x)- 6.);
hull=max(hull,1.15+.6*noise(q*2.2)- length(q-V(1.,1.1,1.8)));
float ribs=max(max(abs(sec+.25)- .09,abs(fract(q.x*1.4)- .5)/1.4-.07),max(q.y-deck-.15,abs(q.x)- 5.5));
hull=min(hull,ribs);
hull=min(hull,box(q-V(-4.3,deck+.35,0),V(1.25,.55,min(width,1.1))));
float mast=min(capsule(q,V(1.6,1.2,0),V(2.5,7.4,0),.15),capsule(q,V(-2.,1.2,0),V(-1.8,5.,.1),.13));
mast=min(mast,min(capsule(q,V(.6,5.5,-.3),V(4.1,5.8,.3),.08),capsule(q,V(5.4,2.9,0),V(8.,3.9,0),.10)));
V r=V(mod(q.x,.55)- .275,q.y-deck-.28,abs(q.z)- width*.96);
float rail=max(min(length(r.xz)- .045,length(vec2(r.y-.28,r.z))- .05),max(abs(r.y)- .3,abs(q.x)- 4.6));
return min(min(hull,mast),rail)*.7;
}
vec2 map(V p){
float up=p.y-F;
vec2 d=vec2(up>4.5?up-3.5:(p.y-ground(p.xz))*.62,1);
// ลูปตัวเล็กหากอที่ใกล้สุดก่อน แล้วค่อยคิดรูปจริง (ขอบเขตของแต่ละกอไม่ซ้อนกัน)
float a=1e9,b=1e9;
vec4 one=vec4(0);
for(int i=0;i<30;++i){
vec4 it=REEF[i];
vec2 span=SPAN[int(it.w)];
float bound=max(length(p.xz-it.xy)- it.z*span.x,up-it.z*span.y-.4);
if(bound<a){b=a;a=bound;one=it;}
else b=min(b,bound);
}
d.x=min(d.x,max(b,.02));
if(a>.06)d.x=min(d.x,a);
else d=add(d,coral(V(p.x-one.x,up+.04,p.z-one.y),one.z,int(one.w)),2.+one.w);
float near=1e9;
int pick=0;
for(int k=0;k<5;++k){
float bound=box(p-SCHOOL[k].xyz,k==3?V(.75,.45,.6):V(1.35,.8,1.05));
if(bound<near){near=bound;pick=k;}
}
if(near>.1)d.x=min(d.x,near);
else d=add(d,school(p,pick).w*.8,10.+float(pick));
float tb=length(p-TURTLE)- 1.25;
d=add(d,tb>.1?tb:turtle(turtle_local(p))*1.3,20);
V w=wreck_local(p);
float wb=box(w-V(.8,3.3,0),V(7.4,4.4,2.4));
d=add(d,wb>.2?wb:wreck(w),30);
// ดาวทะเล
V st=p-V(1.55,F+.012,-1.75);
if(dot(st,st)<.2){
float a=atan(st.z,st.x),r=length(st.xz);
float arm=.075+.085*pow(.5+.5*cos(a*5.),2.5);
d=add(d,max((r-arm)*.5,abs(st.y)- .028*(1.-r/.19)),31);
}
return d;
}
V water(V rd){
V c=mix(V(.004,.050,.095),V(.010,.175,.270),S(-.24,.03,rd.y));
c=mix(c,V(.045,.400,.520),S(.02,.30,rd.y));
return c+V(.08,.30,.30)*pow(max(dot(rd,BEAM),0.),3.);
}
// ลำแสงจากผิวน้ำ สะสมตามเส้นมอง
float rays(V rd,float far){
float sum=0.,len=min(far,30.)/11.;
for(int i=0;i<11;++i){
float t=(float(i)+ hash1(seed+float(i)*1.31))*len;
V q=eye+rd*t;
vec2 s=q.xz-BEAM.xz/BEAM.y*q.y;
float v=noise(V(s.x*1.05,s.y*.22,1.))*.7+noise(V(s.x*3.1,s.y*.3,4.))*.3;
sum +=S(.54,.76,v)*S(-1.2,2.4,q.y)*exp(-.05*t)*S(3.,9.,t);
}
return sum*len;
}
V bubbles(V color,V rd,float t){
for(int i=0;i<34;++i){
float k=float(i),h=hash1(k*5.7);
V column=i<14?V(-3.3,-.7,-4.8):i<26?V(4.3,-.9,-6.6):V(-7.,-.6,-1.);
float n=i<14?k:i<26?k-14.:k-26.;
V v=column+V(.09*sin(n*1.9+h*6.),n*.24+.1*h,.09*cos(n*2.7))- eye;
float along=dot(v,rd),r=(.013+.030*h*h)*(.6+.05*n);
if(along<.2||along>t)continue;
V off=rd*along-v;
float q=length(off)/r;
if(q<1.){
float shine=S(.35,.05,length(off/r-V(-.3,.45,0.)));
color=mix(color,V(.45,.95,1.05),.08+.75*S(.55,.98,q))+ shine*.9;
}
}
return color;
}
V seen(V color,V rd,float t){
float far=max(t-3.5,0.);
color=color*exp(-V(.060,.022,.018)*far)*exp(-.018*far)+ water(rd)*(1.-exp(-.040*far));
color=mix(color,water(rd),S(17.,36.,t));
return color+V(.14,.50,.52)*rays(rd,t)*.13;
}
V sky(V rd){
V color=water(rd);
// แนวเดินลำแสงหมดระยะก่อนถึงพื้น ให้กลืนเป็นทรายในหมอก
if(rd.y<-.004)return bubbles(seen(V(.75,.95,.70),rd,(F-eye.y)/rd.y),rd,90.);
// ผิวน้ำระยิบและแนวปะการังไกล
if(rd.y>.02){
vec2 q=eye.xz+rd.xz*(7.5-eye.y)/rd.y;
float w=abs(noise(V(q.x*.8,q.y*1.3,0.))+ .5*noise(V(q*2.3,7.))- .76);
color +=V(.10,.45,.50)*pow(1.-S(0.,.16,w),2.)*S(.05,.20,rd.y)*exp(-.02*length(q));
}
float a=atan(rd.x,rd.z);
for(int i=0;i<3;++i){
float k=float(i),x=7.+4.*k;
float h=fbm(V(sin(a)*x,cos(a)*x,3.*k),5)*(.20-.045*k)- .075+.005*k;
if(rd.y<h&&rd.y>-.004)color=mix(water(V(rd.x,-.03,rd.z)),V(.004,.030,.050),.22+.17*k);
}
color +=V(.14,.50,.52)*rays(rd,30.)*.13;
return bubbles(color,rd,90.);
}
float cells(vec2 p){
vec2 i=floor(p),f=fract(p);
float a=8.,b=8.;
for(int k=0;k<9;++k){
vec2 o=vec2(k % 3,k/3)- 1.;
vec2 r=o+.9*vec2(hash2(i+o+3.1),hash2(i+o+17.3))+ .05-f;
float d=dot(r,r);
if(d<a){b=a;a=d;}else if(d<b)b=d;
}
return sqrt(b)- sqrt(a);
}
float caustic(vec2 p){
p +=.55*vec2(noise(V(p*1.4,0.)),noise(V(p*1.4,9.)));
float a=cells(p*1.9),b=cells(p*1.25+7.7);
return pow(1.-S(0.,.42,a),3.)*.8+pow(1.-S(0.,.40,b),3.)*.5;
}
V shade(V p,V n,V rd,float m,float t){
V base=V(.5),glow=V(0);
float gloss=0.;
float tint=noise(V(p.xz*.45,2.));
if(m<1.5){
float grain=noise(p*90.),blot=fbm(V(p.xz*1.3,4.),4);
base=mix(V(.42,.32,.18),V(.68,.57,.37),blot)*(.82+.36*grain);
base*=.93+.13*ripple(p.xz)*S(.4,1.4,length(p.xz))*S(14.,7.,length(p.xz));
vec2 id=floor(p.xz*9.),q=fract(p.xz*9.)- .25-.5*vec2(hash2(id),hash2(id+4.));
if(hash2(id+9.)>.82&&length(q*vec2(1.,1.7))<.20)base=mix(V(.86,.80,.70),V(.30,.20,.17),hash2(id+2.));
}else if(m<2.5){
float g=abs(sin(noise(V(p.xz*0.,0.)+ p*8.)*24.));
base=(tint>.5?V(.66,.62,.14):V(.70,.30,.36))*(.45+.75*S(0.,.8,g));
}else if(m<3.5){
float tip=S(.1,.85,p.y-F);
base=tint>.52?mix(V(.32,.08,.55),V(.72,.60,1.),tip):mix(V(.85,.22,.04),V(1.,.82,.35),tip);
base*=.8+.4*noise(p*60.);
}else if(m<4.5){
base=(tint>.48?V(.95,.06,.30):V(.95,.20,.03))*(.7+.6*noise(p*22.));
glow=base*.10;
}else if(m<5.5)base=(tint>.5?V(.95,.66,.05):V(.50,.14,.62))*(.65+.7*noise(p*45.));
else if(m<6.5)base=mix(V(.04,.35,.26),V(.55,.62,.30),S(.35,.75,noise(p*11.)))*(.7+.5*noise(p*60.));
else if(m<7.5){base=mix(V(.03,.17,.03),V(.36,.45,.05),clamp((p.y-F)*.45+tint-.3,0.,1.));glow=base*.12;}
else if(m<8.5){
base=mix(V(.16,.13,.12),V(.36,.30,.24),fbm(p*5.,4));
float a=fbm(p*1.7+3.,4),b=fbm(p*2.3+11.,4);
base=mix(base,V(.52,.10,.34),S(.52,.60,a));
base=mix(base,V(.90,.36,.05),S(.56,.64,b));
base=mix(base,V(.20,.48,.18),S(.55,.64,fbm(p*3.1+23.,3)));
base*=.65+.7*noise(p*38.);
}else if(m<19.5){
int k=int(m-9.5);
V q=school(p,k).xyz;
if(k==0)base=V(1.,.78,.02);
else if(k==1)base=q.x<-.09?V(1.,.80,.03):mix(V(.02,.22,.85),V(.01,.01,.04),step(abs(q.y-.018-.02*sin(q.x*30.)),.014)*step(q.x,.05));
else if(k==2)base=mix(V(.75,.82,.86),V(.03,.04,.07),step(.62,fract(q.x*17.+.1))*step(-.08,q.x));
else if(k==3){
float band=min(min(abs(q.x-.055),abs(q.x+.015)- .003),abs(q.x+.085));
base=band<.010?V(.02):band<.020?V(.95):V(1.,.30,.01);
if(abs(q.x-.055)<.014||abs(q.x+.015)<.015)base=V(.95);
}else base=mix(V(.95,.16,.20),V(1.,.55,.12),S(-.05,.05,q.y));
if(length(q.xy-vec2(.078,.014))<.013)base=V(.01);
glow=base*.16;
gloss=.25;
}else if(m<20.5){
V q=turtle_local(p);
float shell=step(length((q.xz-vec2(-.02,0))/vec2(.48,.385)),1.)*step(-.005,q.y);
if(shell>.5){
vec2 g=q.xz*vec2(5.2,5.8)+ vec2(.3,.5);
float e=cells(g);
base=mix(V(.22,.12,.03),V(.62,.40,.08),noise(V(atan(fract(g.y)- .5,fract(g.x)- .5)*6.,floor(g))));
base=mix(V(.75,.62,.30),base,S(.02,.09,e));
gloss=.35;
}else{
float e=cells(q.xz*19.+q.y*8.);
base=mix(V(.82,.74,.50),V(.13,.11,.07),S(.08,.20,e));
if(q.y<-.04&&abs(q.z)<.34)base=V(.75,.66,.38);
if(length(V(q.x-.67,q.y-.075,abs(q.z)- .082))<.027)base=V(.01);
}
glow=base*.08;
}else if(m<30.5){
V q=wreck_local(p);
float plank=S(0.,.05,abs(fract(q.y*3.6)- .5)- .02);
base=V(.17,.10,.05)*(.5+.7*fbm(q*V(1.5,9.,9.),4))*(.45+.55*plank);
base=mix(base,V(.08,.24,.14),S(.48,.65,fbm(q*1.4,4)));
base=mix(base,V(.45,.20,.22),S(.60,.68,fbm(q*2.7+5.,3)));
}else base=V(.95,.30,.05)*(.6+.8*noise(p*70.));
float ao=occlusion(p,n);
float light_at=caustic(p.xz-BEAM.xz/BEAM.y*p.y);
light_at=mix(light_at,.22,S(9.,26.,t));
float flat_floor=m<1.5?1.:.6;
V light=sun_color*max(dot(n,sun)*.85+.15,0.)*(m<1.5&&t>16.?1.:shadow(p+n*(.012+.002*t),sun,8.))*.55;
light +=V(1.1,2.5,2.6)*light_at*flat_floor*max(n.y*.8+.3,0.)*(.4+.6*ao);
light +=mix(V(.05,.13,.19),V(.22,.55,.68),n.y*.5+.5)*ao;
V color=base*light+glow;
float fresnel=pow(1.-max(dot(-rd,n),0.),4.);
color +=fresnel*V(.05,.22,.28)*ao*(m<1.5?0.:.6);
if(gloss>0.)color +=gloss*pow(max(dot(reflect(rd,n),sun),0.),24.)*V(1.2,1.6,1.7);
return bubbles(seen(color,rd,t),rd,t);
}
)";

}  // namespace

const SceneStyle& underwater_scene() {
  static const SceneStyle style = {
      L"ใต้ทะเล", kShader,
      {Eigen::Vector3f(0.30f, 0.80f, 0.52f).normalized(), {2.9f, 3.4f, 3.3f}, Eigen::Vector3f(-0.65f, 0.55f, -0.55f).normalized(), {0.35f, 1.35f, 1.6f}, 0.95f},
      {.weightless = true}, 0.0f};
  return style;
}

}  // namespace cloneface
