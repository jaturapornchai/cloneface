#include "live_face/scene_style.h"

namespace cloneface {
namespace {

constexpr char kShader[] = R"(
#define V vec3
#define S smoothstep
float entrance(vec3 ro,vec3 rd){return 0.;}
const V TORII=V(-3.6,F,-11.),BRIDGE=V(4.9,F,-12.2),PAGODA=V(8.2,F,-28.);
// ต้นซากุระ: x, z, ขนาด (ขอบเขตไม่ซ้อนกัน)
const V TREE[16]=V[](V(-5.7,-6.4,1.1),V(10.4,-7.8,1.),V(-8.6,-1.4,1.),V(9.,-1.6,1.05),V(-7.6,-20.5,1.3),V(11.6,-19.,1.35),V(-13.5,-9.5,1.35),
V(13.5,-10.,1.3),V(-10.,4.5,1.1),V(10.,5.,1.1),V(-15.5,-25.,1.5),V(18.,-31.,1.6),V(-4.,-33.,1.4),V(2.5,-43.,1.1),V(-22.,-9.,1.4),V(23.,-13.,1.5));
const V LAMP[4]=V[](V(-2.,-2.9,1.),V(1.75,-5.2,.9),V(-5.6,.2,1.1),V(5.6,-.6,1.1));
const V BUSH[8]=V[](V(-3.3,-4.4,.55),V(3.1,-3.,.40),V(-5.,-2.6,.62),V(.9,-8.8,.55),V(-6.8,-12.5,.9),V(5.2,-3.4,.5),V(-1.3,-15.5,.8),V(12.,-3.4,.9));
float capsule(V p,V a,V b,float r){V q=p-a,s=b-a;return length(q-s*clamp(dot(q,s)/dot(s,s),0.,1.))- r;}
mat2 rot(float a){return mat2(cos(a),sin(a),-sin(a),cos(a));}
float pond(vec2 p){return length((p-vec2(4.9,-9.6))/vec2(3.4,3.8))- 1.+.10*sin(p.x*2.1)*sin(p.y*2.6);}
float land(vec2 p){
float r=length(p);
return r>15.?F+S(15.,45.,r)*3.*(noise(V(p*.07,1.))- .25):F;
}
vec2 torii(V q){
float bend=.045*q.x*q.x;
float red=max(length(vec2(abs(q.x)- 1.52+.03*q.y,q.z))- .18+.01*q.y,q.y-3.1);
red=min(red,box(q-V(0,2.42,0),V(2.,.11,.075)));
red=min(red,box(q-V(0,2.82,0),V(.21,.30,.09)));
red=min(red,box(V(q.x,q.y-3.13-bend,q.z),V(2.02,.09,.12)));
float black=box(V(q.x,q.y-3.31-bend,q.z),V(2.16+.3*(q.y-3.3),.085,.17));
black=min(black,cylinder(V(abs(q.x)- 1.52,q.y-.16,q.z),.23,.18));
return red<black?vec2(red*.85,3):vec2(black*.85,4);
}
vec2 bridge(V q){
float u=q.x/2.5,arch=.06+.92*(1.-u*u);
float deck=max(max(abs(q.y-arch)- .07,abs(q.z)- .66),abs(q.x)- 2.55);
float side=abs(q.z)- .62,px=q.x-clamp(round(q.x/.55),-4.,4.)*.55,pu=(q.x-px)/2.5;
float pa=.06+.92*(1.-pu*pu);
float rail=max(max(abs(px)- .045,abs(side)- .045),abs(q.y-pa-.32)- .32);
rail=min(rail,length(V(px,q.y-pa-.70,side))- .072);
rail=min(rail,max(min(length(vec2(q.y-arch-.52,side))- .045,length(vec2(q.y-arch-.28,side))- .028),abs(q.x)- 2.3));
float leg=max(max(abs(abs(q.x)- 1.25)- .08,side),q.y-arch);
float beam=max(max(abs(q.y-arch+.14)- .07,side),abs(q.x)- 2.45);
float red=min(min(rail,leg),beam)*.75,wood=deck*.75;
return red<wood?vec2(red,3):vec2(wood,13);
}
vec2 pagoda(V q){
vec2 d=vec2(box(q-V(0,.22,0),V(1.55,.24,1.55)),2);
float i=clamp(floor((q.y-.46)/1.04),0.,4.),y=q.y-.46-i*1.04,w=.94-.07*i,R=1.95-.15*i;
vec2 a=abs(q.xz);
float wide=max(a.x,a.y),narrow=min(a.x,a.y);
d=add(d,box(V(q.x,y-.38,q.z),V(w,.40,w)),8);
float deck=min(box(V(q.x,y-.06,q.z),V(w+.22,.04,w+.22)),max(abs(wide-w-.2)- .025,abs(y-.26)- .03));
d=add(d,min(deck,box(V(q.x,y-.71,q.z),V(w+.26,.07,w+.26))),3);
float slope=clamp(1.-wide/R,0.,1.),corner=narrow/R;
float ys=.74+.40*slope*slope+.17*corner*corner*corner*wide/R;
d=add(d,max(abs(y-ys)- .055,wide-R)*.6,7);
float h=q.y-5.78,rad=length(q.xz);
float spire=max(rad-.035,abs(h-.75)- .75);
spire=min(spire,max(length(vec2(rad-.21+.07*h,mod(h,.17)- .085))- .034,abs(h-.70)- .45));
spire=min(spire,length(q-V(0,7.34,0))- .09);
spire=min(spire,box(V(q.x,h-.02,q.z),V(.3,.07,.3)));
return add(d,spire,9);
}
float lantern(V q){
float a=atan(q.z,q.x),r=length(q.xz),hex=r*cos(mod(a,PI/3.)- PI/6.);
float d=max(hex-.25+.5*q.y,abs(q.y-.08)- .08);
d=min(d,max(r-.095+.02*sin(q.y*9.),abs(q.y-.45)- .31));
d=min(d,max(hex-.23,abs(q.y-.77)- .055));
float lamp=max(hex-.15,abs(q.y-.95)- .13);
lamp=max(lamp,-max(abs(mod(a,PI/3.)- PI/6.)*r-.052,abs(q.y-.95)- .075));
d=min(d,min(lamp,max(hex-.085,abs(q.y-.95)- .12)));
float roof=1.09+.20*pow(clamp(1.-hex/.34,0.,1.),1.4)+ .05*S(.22,.34,hex);
d=min(d,max(abs(q.y-roof)- .035,hex-.34)*.7);
return min(d,length((q-V(0,1.35,0))*V(1,.8,1))- .065);
}
vec2 sakura(V q,float s,float id){
q/=s;
q.xz=rot(id*2.4)*q.xz;
float c=min(length(q-V(0,3.15,0))- 1.08,length(q-V(-1.35,2.62,.25))- .74);
c=min(c,min(length(q-V(1.38,2.78,-.3))- .76,length(q-V(.3,2.45,1.15))- .60));
c=min(c,min(length(q-V(-.6,3.85,-.4))- .66,length(q-V(.9,3.70,.4))- .60));
c=min(c,length(q-V(-.35,2.55,-1.1))- .62);
if(c<.5){
c -=.66*(fbm(q*2.3+id,3)- .43)+ .22*(noise(q*6.5)- .5)+ .12*(noise(q*15.)- .5);
c=max(c,(.41-noise(q*7.5+3.))*.32);
}
float w=length(q.xz-vec2(.16*sin(q.y*2.1),.09*sin(q.y*2.9)))- max(.22-.055*q.y,.06)- .12*S(.4,0.,q.y);
float trunk=max(w,max(q.y-2.6,-q.y-.4));
trunk=min(trunk,capsule(q,V(0,1.2,0),V(-1.35,2.55,.25),.075));
trunk=min(trunk,capsule(q,V(.05,1.6,0),V(1.35,2.70,-.3),.065));
trunk=min(trunk,capsule(q,V(0,1.9,0),V(.3,2.6,1.1),.055));
trunk=min(trunk,capsule(q,V(0,2.2,0),V(-.6,3.8,-.4),.045));
trunk=min(trunk,capsule(q,V(0,2.4,0),V(.9,3.6,.4),.035));
return c*.5<trunk*.8?vec2(c*.5*s,6):vec2(trunk*.8*s,5);
}
vec2 map(vec3 p){
float pd=pond(p.xz);
vec2 d=vec2((p.y-land(p.xz)+ .45*S(.02,-.14,pd))*.65,1);
d=add(d,max(p.y-F+.09,pd*2.6),11);
if(abs(pd)<.45){
float a=atan(p.z+9.6,(p.x-4.9)*1.12),cell=floor(a*5.+.5)/5.;
V at=V(4.9+3.44*cos(cell),F-.02,-9.6+3.84*sin(cell)),q=p-at;
float size=.09+.17*hash1(cell*13.);
float rock=length(q*V(1.,1.5,1.))- size;
if(rock<.15)rock +=.14*(noise(p*6.)- .5);
d=add(d,rock*.6,12);
}
V q=p-TORII;
q.xz=rot(-.18)*q.xz;
float bound=box(q-V(0,1.8,0),V(2.5,1.9,.4));
if(bound>.1)d.x=min(d.x,bound);
else{vec2 h=torii(q);d=add(d,h.x,h.y);}
q=p-V(7.2,F,-5.);
q.xz=rot(1.77)*q.xz;
bound=box(q-V(0,1.05,1.7),V(1.35,1.1,1.85));
if(bound>.1)d.x=min(d.x,bound);
else{q.z -=.85*clamp(floor(q.z/.85+.5),0.,4.);vec2 h=torii(q/.6);d=add(d,h.x*.6,h.y);}
q=p-V(-6.,F,-5.2);
bound=box(q-V(0,1.25,0),V(1.35,1.3,1.35));
if(bound>.1)d.x=min(d.x,bound);
else{
float r=length(q.xz);
float red=max(abs(q.y-2.38+.30*r)- .022,r-1.3)*.9;
red=min(red,box(q-V(.2,.40,.35),V(.85,.05,.33)));
red=min(red,box(V(q.x-.2,q.y-.30,q.z-.69),V(.86,.15,.012)));
d=add(d,red,3);
d=add(d,min(max(r-.035,q.y-2.45),box(V(abs(q.x-.2)- .72,q.y-.18,q.z-.35),V(.045,.18,.26))),13);
}
q=p-BRIDGE;
bound=box(q-V(0,.8,0),V(2.65,.9,.75));
if(bound>.1)d.x=min(d.x,bound);
else{vec2 h=bridge(q);d=add(d,h.x,h.y);}
q=p-PAGODA;
bound=box(q-V(0,3.7,0),V(2.1,3.8,2.1));
if(bound>.1)d.x=min(d.x,bound);
else{q.xz=rot(.5)*q.xz;vec2 h=pagoda(q);d=add(d,h.x,h.y);}
// เลือกของใกล้สุดด้วยลูปตัวเล็กก่อน
V one=LAMP[0];
float near=1e9;
for(int i=0;i<4;++i){float b=length(p.xz-LAMP[i].xy);if(b<near){near=b;one=LAMP[i];}}
bound=max(near-.45,p.y-F-1.7);
if(bound>.08)d.x=min(d.x,bound);
else d=add(d,lantern((p-V(one.x,F,one.y))/one.z)*one.z,14);
near=1e9;
for(int i=0;i<8;++i){float b=length(p.xz-BUSH[i].xy)- BUSH[i].z;if(b<near){near=b;one=BUSH[i];}}
bound=max(near-.25,p.y-F-one.z*1.2);
if(bound>.06)d.x=min(d.x,bound);
else{
q=p-V(one.x,F,one.y);
d=add(d,(length(q*V(1.,1.35,1.))- one.z-.09*(noise(p*11.)- .5)- .14*(noise(p*3.5)- .5))*.55,15);
}
near=1e9;
float next=1e9,id=0.;
for(int i=0;i<16;++i){
float b=length(p.xz-TREE[i].xy)- 2.3*TREE[i].z;
if(b<near){next=near;near=b;one=TREE[i];id=float(i);}
else next=min(next,b);
}
bound=max(near,p.y-F-5.4*one.z-2.);
d.x=min(d.x,max(next,.05));
if(bound>.08)d.x=min(d.x,bound);
else{vec2 h=sakura(p-V(one.x,land(one.xy),one.y),one.z,id);d=add(d,h.x,h.y);}
return d;
}
V haze(){return mix(V(.80,.82,.95),mix(V(.42,.47,.52),V(.78,.83,.90),snow)*mix(1.,.72,rain),min(gloom*1.2,1.));}
V sky(vec3 rd){
float up=max(rd.y,0.);
V color=mix(V(.93,.83,.93),V(.40,.62,1.05),S(0.,.22,up));
color=mix(color,V(.16,.34,.80),S(.2,.8,up))*1.12;
float s=max(dot(rd,sun),0.);
color +=V(1.,.80,.60)*(.25*pow(s,6.)+ .8*pow(s,90.));
if(rd.y>.02){
V q=V(rd.xz/(rd.y+.12)*V(.7,1.5,0).xy,5.);
float cover=S(.45,.76,fbm(q+.5*fbm(q*2.5,3),5));
color=mix(color,V(1.45,1.30,1.35),cover*S(.02,.20,rd.y)*.75);
}
if(gloom>0.){
V q=V(rd.xz/(up+.16)*.8,6.);
float thick=fbm(q+.8*fbm(q*1.7,3),5);
V cloud=mix(haze()*1.15,haze()*mix(1.3,.38,S(.30,.68,thick)),S(0.,.22,rd.y));
color=mix(color,cloud,S(0.,.7,gloom));
}
float a=atan(rd.x,-rd.z),el=rd.y/max(length(rd.xz),.001);
// ภูเขาไฟฟูจิ
float da=a-.158,x=clamp((abs(da)- .030)/.66,0.,1.);
float peak=.180*pow(1.-x,1.7)+ .006*(noise(V(a*90.,0.,0.))- .5)- .006;
if(el<peak){
float fan=da/max(.235-el,.02);
float streak=fbm(V(fan*9.,el*14.,2.),4);
float white=S(-.006,.006,el-.118+.11*(streak-.5));
V rock=mix(V(.17,.22,.43),V(.27,.31,.52),fbm(V(fan*16.,el*40.,7.),4));
V cap=mix(V(1.35,1.38,1.50),V(.75,.82,1.10),S(-.05,.08,da+.08*(streak-.5)));
V mount=mix(rock,cap,white)*mix(1.,.6,gloom);
color=mix(mount,haze()*1.02,.12+.75*S(.095,0.,el)+ .45*max(rain,snow));
}
// ทิวเขาใกล้มีดงซากุระ
for(int i=0;i<3;++i){
float k=float(i);
float h=fbm(V(sin(a)*(3.+k),cos(a)*(3.+k),4.*k),5)*(.135-.030*k)- .030-.004*k;
h +=.008*noise(V(a*70.,k,0.));
if(el<h){
vec2 g=rot(.6+k)*vec2(a,el*1.7);
float tuft=fbm(V(g*85.,k+.5),3)*1.6-.3,patchy=fbm(V(g*15.,k+5.5),3);
V land_color=mix(V(.10,.20,.17),V(.80,.42,.55),S(.52,.66,patchy))*(.6+.8*tuft)*mix(1.,.65,gloom);
land_color=mix(land_color,V(.85),snow*(.25+.5*S(.3,.7,tuft)));
color=mix(haze(),land_color,(.35+.22*k)*(1.-.5*max(rain,snow)));
}
}
return color;
}
float petals(vec2 p,float much){
float c=0.;
for(int k=0;k<2;++k){
vec2 g=rot(.6+float(k))*p*(9.+2.*float(k))+ float(k)*vec2(3.7,8.1),id=floor(g);
if(hash2(id+1.3)>much)continue;
vec2 o=fract(g)- .3-.4*vec2(hash2(id+1.7),hash2(id+5.1));
o=rot(hash2(id+9.3)*6.28)*o;
c=max(c,S(.27,.19,length(o*vec2(1.,1.6))+ .6*max(o.x-.15,0.)*S(.1,0.,abs(o.y))));
}
return c;
}
// สีผิววัสดุ ใช้ทั้งภาพตรงและเงาในน้ำ
V albedo(V p,V n,float m,float t){
V base=V(.5);
if(m<1.5){
float r=length(p.xz);
vec2 way=normalize(TORII.xz);
float along=dot(p.xz,way),across=dot(p.xz,vec2(-way.y,way.x));
float grain=mix(.5,noise(p*55.),S(16.,4.,t)),blot=fbm(V(p.xz*.8,4.),4);
base=mix(V(.045,.125,.018),V(.24,.32,.055),S(.3,.7,blot))*(.55+.9*fbm(p*11.,3))*(.7+.6*grain);
float edge=r+1.1*(fbm(V(p.xz*1.1,2.),3)- .5);
if(edge<4.2){
float line=sin(r*34.+2.5*noise(V(p.xz*1.6,0.)));
base=V(.52,.48,.40)*(.65+.7*grain)*(.88+.16*line*S(14.,5.,t));
base=mix(base,V(.12,.19,.04),S(.66,.78,fbm(V(p.xz*2.3,6.),3))*S(2.2,3.4,r));
}
if(r<1.78){
vec2 g=rot(.32)*p.xz/.58;
g.x +=.5*mod(floor(g.y),2.);
vec2 f=abs(fract(g)- .5);
base=mix(V(.30,.29,.28),V(.47,.44,.40),hash2(floor(g))*.5+.5*fbm(p*5.,4))*(.8+.35*grain);
base*=.45+.55*S(.49,.465,max(f.x,f.y));
if(r>1.70)base=V(.22,.21,.20);
}else if(abs(across)<.72&&along>0.&&along<17.){
vec2 g=vec2(across*1.45+.5,along*1.7);
g.x +=.22*sin(floor(g.y)*2.4);
vec2 f=abs(fract(g)- .5);
float stone=S(.46,.40,length(max(f-.18,0.))+ .18+.06*noise(p*9.));
base=mix(base,V(.37,.36,.34)*(.7+.5*fbm(p*7.,4)),stone);
}
float much=.06+.80*S(.48,.72,fbm(V(p.xz*.9,9.),3))+ .15*S(3.,7.,r);
float near=S(17.,8.,t);
base=mix(base,mix(V(.90,.33,.47),V(1.,.72,.78),noise(p*31.)),petals(p.xz,much)*near);
base=mix(base,V(.55,.30,.34),.40*much*(1.-near));
}else if(m<2.5)base=mix(V(.34,.33,.31),V(.55,.53,.48),fbm(p*6.,4))*(.8+.35*noise(p*70.));
else if(m<3.5){
base=V(.66,.045,.018)*(.8+.35*fbm(p*V(14,3,14),3));
vec2 rib=p.xz-vec2(-6.,-5.2);
if(p.y>F+1.6&&dot(rib,rib)<1.8)base*=.6+.6*S(0.,.2,abs(fract(atan(rib.y,rib.x)*4.456)- .5));
}
else if(m<4.5)base=V(.025,.022,.025);
else if(m<5.5){
base=V(.11,.065,.05)*(.45+1.1*fbm(p*V(17,6,17),4));
base=mix(base,V(.20,.22,.12),S(.55,.70,fbm(p*5.,3))*.5);
}else if(m<6.5){
float tuft=noise(p*16.),patchy=noise(p*2.6);
base=mix(V(.90,.30,.48),V(1.,.68,.76),S(.28,.66,tuft));
base=mix(base,V(1.,.91,.92),S(.55,.75,noise(p*29.))*.8);
base=mix(base,V(.62,.10,.25),S(.66,.80,noise(p*41.))*.7)*(.80+.35*patchy);
}else if(m<7.5){
base=V(.075,.095,.12)*(.55+.9*S(0.,.5,abs(fract((abs(p.x)>abs(p.z)?p.x+p.z:p.x-p.z)*5.)- .5)));
}else if(m<8.5){
V q=p-PAGODA;
q.xz=rot(.5)*q.xz;
float along=min(abs(q.x),abs(q.z)),y=fract((q.y-.46)/1.04)*1.04;
base=V(.84,.80,.70);
if(abs(fract(along/.42+.5)- .5)<.12||y>.56||y<.14)base=V(.62,.05,.02);
if(along<.16&&y<.56)base=V(.10,.05,.03);
}else if(m<9.5)base=V(.75,.50,.14);
else if(m<11.5)base=V(.02);
else if(m<12.5)base=mix(V(.20,.20,.19),V(.42,.40,.35),fbm(p*5.,4))*mix(1.,.55,S(F+.05,F-.08,p.y));
else if(m<13.5)base=V(.30,.12,.07)*(.6+.8*S(0.,.1,abs(fract(p.x*4.5)- .5)));
else if(m<14.5){
base=mix(V(.33,.33,.30),V(.58,.56,.50),fbm(p*8.,4))*(.75+.5*noise(p*60.));
base=mix(base,V(.16,.25,.07),S(.52,.68,fbm(p*4.,3))*S(.2,.8,n.y));
}else{
base=mix(V(.035,.11,.022),V(.17,.30,.05),noise(p*24.));
if(noise(p*2.+3.)>.50)base=mix(base,V(.90,.12,.38),S(.58,.68,noise(p*19.)));
}
return base;
}
V shade(vec3 p,vec3 n,vec3 rd,float m,float t){
V glow=V(0);
float through=0.;
bool water=m>10.5&&m<11.5;
if(m>5.5&&m<6.5){through=.55;glow=V(.10,.03,.05);}
if(m>14.5)through=.3;
if(m>13.5&&m<14.5){
V q=p-V(p.x<0.?(p.z>-1.4?LAMP[2]:LAMP[0]).x:(p.z>-2.9?LAMP[3]:LAMP[1]).x,F,p.x<0.?(p.z>-1.4?LAMP[2]:LAMP[0]).y:(p.z>-2.9?LAMP[3]:LAMP[1]).y);
float s=abs(p.x)>4.?1.1:1.;
q/=s;
if(abs(q.y-.95)<.085&&length(q.xz)<.12)glow=V(3.2,1.65,.55);
}
V base=albedo(p,n,m,t);
if(m<1.5)n=normalize(mix(n,V(0,1,0),clamp(t*.04,0.,1.)));
base*=mix(1.,.65,rain);
if(snow>0.&&!water){
float patchy=fbm(V(p.xz*2.6,8.),4)+ .35*noise(V(p.xz*23.,3.))- .12;
float cover=m<1.5?S(.20,.50,patchy):S(.20,.70,n.y+.6*(noise(p*9.)- .5));
base=mix(base,V(.80,.84,.90),snow*cover*(m>5.5&&m<6.5?.55:.95));
}
float ao=occlusion(p,n);
float wrap=max((dot(n,sun)+ through)/(1.+through),0.);
V light=sun_color*wrap*shadow(p+n*(.015+.001*t),sun,14.);
light +=mix(V(.34,.24,.20),mix(V(.50,.62,.95),haze()*1.05,gloom),n.y*.5+.5)*(.90+.5*through)*ao;
V color=base*light+glow;
if(water){
n=normalize(V(.035*(noise(p*V(3,1,7))- .5+.6*rain*(noise(p*14.)- .5)),1,.035*(noise(p*V(5,1,9)+ 4.)- .5)));
V r=reflect(rd,n);
vec2 hit=march(p+n*.02,r,40.);
V q=p+r*hit.x;
V seen=hit.x<0.?sky(r):albedo(q,V(0,1,0),hit.y,hit.x+t)*(sun_color*.25+.5);
float fresnel=.04+.96*pow(1.-max(dot(-rd,n),0.),5.);
color=mix(V(.015,.075,.07),seen,.30+.70*fresnel);
color=mix(color,V(.95,.62,.70)*light*.5,petals(p.xz*.8,.10+.30*S(.5,.7,noise(V(p.xz,2.)))));
}else if(rain>0.&&(m<2.5||m>2.5&&m<4.5)){
V r=reflect(rd,normalize(n+.05*(V(noise(p*30.),.5,noise(p*30.+7.))- .5)));
color +=rain*(.05+.90*pow(1.-max(dot(-rd,n),0.),5.))*sky(normalize(V(r.x,abs(r.y)+ .02,r.z)))*S(.35,.6,noise(p*3.)+ .3)*ao;
}
float fog=1.-exp(-(.006+.022*max(rain,snow))*max(t-6.,0.));
return mix(color,haze(),fog);
}
)";

}  // namespace

const SceneStyle& japan_scene() {
  static const SceneStyle style = {
      L"ญี่ปุ่นซากุระ", kShader,
      {Eigen::Vector3f(-0.48f, 0.64f, 0.60f).normalized(), {4.1f, 3.6f, 3.0f}, Eigen::Vector3f(0.70f, 0.45f, -0.70f).normalized(), {1.1f, 0.70f, 0.85f}, 0.72f},
      {.wind = 1, .rain = 1, .snow = 1, .lightning = 1, .foliage = true}, 0.90f};
  return style;
}

}  // namespace cloneface
