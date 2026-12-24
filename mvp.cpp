#include <embree3/rtcore.h>
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdio>
using namespace mitsuba;
using namespace std;
struct V{
 float x,y,z;
 V operator+(V a)const{return {x+a.x,y+a.y,z+a.z};}
 V operator-(V a)const{return {x-a.x,y-a.y,z-a.z};}
 V operator*(float s)const{return {x*s,y*s,z*s};}
 V operator*(V a)const{return {x*a.x,y*a.y,z*a.z};}
};
inline float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline V norm(V a){return a*(1/sqrtf(max(1e-20f,dot(a,a))));}
inline float sat(float x){return clamp(x,0.f,1.f);}
inline float smooth(float x){x=sat(x);return x*x*(3-2*x);}
inline float mix(float a,float b,float f){return a+(b-a)*f;}
inline V mix(V a,V b,float f){return a+(b-a)*f;}
inline unsigned hash2(unsigned n){n^=n>>16;n*=0x7feb352d;n^=n>>15;n*=0x846ca68b;n^=n>>16;return n;}
inline float rn(unsigned x){return (hash2(x)>>8)*(1.f/16777216);}
inline float noise(float x,float y){
 int i=floorf(x),j=floorf(y);unsigned a=i*5483u+j*130033u;
 float f=smooth(x-i),g=smooth(y-j);
 return mix(mix(rn(a),rn(a+5483u),f),mix(rn(a+130033u),rn(a+135516u),f),g)*2-1;
}
float fb(float x,float y,int n=5,float f=.53f){
 float a=1,v=0;for(int i=0;i<n;i++){v+=a*noise(x,y);float q=x;x=1.81*x-.97*y+8.421;y=.97*q+1.81*y+3.31;a*=f;}return v;
}
float patch(float x,float y){return fb(.29*x+20,.48*y+3,4)+.36f*noise(1.6*x,2*y);}
float relief(float x,float y){
 float p=patch(x,y),s=sat(.45f+.65f*p);
 float w=fb(.33*x,.31*y,3);
 float ripple=cosf(31*(.32*x+y)+4.1*w+.35*p);
 float low=.032f*fb(x*.25f,y*.28f,5,.46f)+.012f*fb(1.1*x,1.5*y,4,.46f);
 float fine=.0045*(.4+s)*fb(7*x,7*y,4,.5)+.003*(1-s)*(ripple+.23*ripple*ripple);
 return low+fine;
}
float hill(float x,float y,float z){
 float a=smooth((y-19)/42);
 if(a<=0)return 0;
 float g=fb(.012*x,.018*y,7,.53f);
 float b=fb(x*.039, y*.018,6,.54);
 float out=2.6*g+.95*b+.46*fb(.31*x,.13*y,5,.57);
 float ledge=y-84+15*noise(x*.023,93)+2*b;
 float wall=smooth(ledge/19);
 float band=4.4f+3.7*noise(.022*x,42)+2.5*noise(x*.009,62);
 out+=wall*(band+1.3*b)+.38f*sinf(4*z+b)*wall;
 float ridge=36+24*fb(x*.005f,y*.006f,7,.5f)+4*b;
 out+=smooth((y-195)/140)*ridge;
 return a*out;
}
extern "C" void land(V* p,int n,int far){
 #pragma omp parallel for
 for(int i=0;i<n;i++){
    float x=p[i].x,y=p[i].y;
    p[i].z+=relief(x,y)*(1-smooth((y-22)/25))+(far?hill(x,y,p[i].z):0);
 }
}
extern "C" void patches(V*p,float*o,int n){for(int i=0;i<n;i++)o[i]=patch(p[i].x,p[i].y);}
struct Tri{unsigned a,b,c;};
struct Mesh{V* verts;Tri* faces;V* attrib;V* normals;};
Mesh meshes[8];RTCScene scene;RTCDevice device;V *tex;int tw,th;
extern "C" void init(V *texture,int w,int h){
 tex=texture;tw=w;th=h;device=rtcNewDevice("threads=10");scene=rtcNewScene(device);
}
extern "C" void add(V*p,Tri*f,V*attrs,V*ns,int n,int m,int id){
 auto g=rtcNewGeometry(device,RTC_GEOMETRY_TYPE_TRIANGLE);
 rtcSetSharedGeometryBuffer(g,RTC_BUFFER_TYPE_VERTEX,0,RTC_FORMAT_FLOAT3,p,0,12,n);
 rtcSetSharedGeometryBuffer(g,RTC_BUFFER_TYPE_INDEX,0,RTC_FORMAT_UINT3,f,0,12,m);
 rtcCommitGeometry(g);rtcAttachGeometryByID(scene,g,id);rtcReleaseGeometry(g);meshes[id]={p,f,attrs,ns};
}
extern "C" void commit(){rtcCommitScene(scene);}
V sky(V ray){
 float t=smooth(powf(sat(ray.z/.78f),.68));
 return mix({.788,.501,.312},{.344,.199,.123},t)+V{.09,.079,.067}*powf(sat(dot(ray,norm({-.79,.43,.41}))),5);
}
bool blocked(V p,V d,float maxd){
 RTCRay r={p.x,p.y,p.z,.00015f,d.x,d.y,d.z,0,maxd,~0u,0,0};
 RTCIntersectContext ctx;rtcInitIntersectContext(&ctx);
 rtcOccluded1(scene,&ctx,&r);return r.tfar<0;
}
struct Pixel{V color;float depth;V normal;float id;};
V sun=norm({-.81,-.39,.56});
inline V texel(float u,float v){
 int i=clamp(int(u*tw),0,tw-1),j=clamp(int((1-v)*th),0,th-1);
 return tex[j*tw+i];
}
Pixel trace(V eye,V d,unsigned seed,int ao){
 RTCRayHit r={};r.ray={eye.x,eye.y,eye.z,.001f,d.x,d.y,d.z,0,3999,~0u,0,0};r.hit.geomID=RTC_INVALID_GEOMETRY_ID;
 RTCIntersectContext ctx;rtcInitIntersectContext(&ctx);rtcIntersect1(scene,&ctx,&r);
 if(r.hit.geomID==RTC_INVALID_GEOMETRY_ID)return {sky(norm(d)),INFINITY,{0,0,0},0};
 float t=r.ray.tfar;
 V p=eye+d*t;
 int id=r.hit.geomID;
 Mesh m=meshes[id];Tri f=m.faces[r.hit.primID];
 float u=r.hit.u,v=r.hit.v;
 auto interp=[&](V*a){return a[f.a]*(1-u-v)+a[f.b]*u+a[f.c]*v;};
 V ng=norm({r.hit.Ng_x,r.hit.Ng_y,r.hit.Ng_z});
 if(dot(ng,d)>0)ng=ng*(-1);
 V n=m.normals?norm(interp(m.normals)):ng;
 if(dot(n,ng)<0)n=n*(-1);
 float x=p.x,y=p.y,z=p.z;
 float X=x+.48*z,Y=y+.92*z;
 float fine=fb(X*59,Y*59,4,.61);
 float grain=noise(X*405,Y*405);
 float dirt=patch(x,y);
 V albedo;
 if(id==0){
    float s=sat(.55-.42*dirt+.18*noise(3*x,3*y));
    float variation=1+.073*fb(1.3*x,.9*y)+.052*fb(8*x,7*y)+.062*fine+.081*grain;
    float strata=.58*fb(x*.23,y*.31,6,.67)+.5*noise(.04*x,.11*y)+.56*sinf(3.3*z+.28*dirt+.22*x);
    albedo=mix({.258,.118,.067},{.479,.245,.128},s)*variation;
    float cliff=smooth((y-22)/47);
    V far=mix({.175,.082,.055},{.438,.231,.137},sat(.39+.42*strata+.26*n.z));
    albedo=mix(albedo,far*(.96f+.105f*fb(x*.9,y+2*z)),cliff);
    n=norm(n+V{.085f*fine,.075f*fb(X*78+1,Y*69,3),0}*(1-.65f*cliff));
 }else{
    V attr=interp(m.attrib);
    float crust=fb(X*18,Y*17,5,.61);
    float vein=fb(3*X,3*Y+z*9,4);
    if(id==1){
        V col=texel(attr.x,attr.y);
        albedo=V{.046,.030,.023}+col*V{.43,.33,.29};
    }else albedo=attr;
    float dust=sat(.033+.23*sat(n.z)+.07*crust+.085*vein);
    albedo=mix(albedo,{.397,.188,.100},dust);
    albedo=albedo*(1+.11f*crust+.08f*fine+.12f*vein+.12f*grain);
    n=norm(n+V{fine*.13f,crust*.092f,grain*.11f});
 }
 float eps=.00028f+.000029*t;
 V o=p+ng*eps;
 float direct=max(0.f,dot(n,sun));
 if(direct>0 && blocked(o,sun,2600))direct=0;
 float ambient=0;
 for(int a=0;a<ao;a++){
   float l=rn(seed+2*a)*2-1,phi=rn(seed+2*a+1)*6.283185f,s=sqrtf(max(0.f,1-l*l));
   V h=norm(ng+V{s*cosf(phi),s*sinf(phi),l});
   if(!blocked(o,h,.45f+.009f*t))ambient+=1;
 }
 ambient=.26f+.74f*ambient/ao;
 V diffuse=V{.30,.265,.252}*((.68f+.32f*sat(n.z))*ambient);
 V result=albedo*(diffuse+V{1.21,1.125,1.008}*direct);
 float a=1-expf(-max(t-4,0.f)*.00245f);
 result=mix(result,{.64,.392,.258},a);
 return {result,t,n,float(id+1)};
}
extern "C" void render(Pixel*out,int W,int H,int samples,int ao,V*cam){
 #pragma omp parallel for schedule(dynamic,2)
 for(int j=0;j<H;j++)for(int i=0;i<W;i++){
   int k=i+j*W;V sum={};Pixel first={};
   for(int l=0;l<samples;l++){
     unsigned seed=hash2(k*43u+l*139393u);
     float x=i+(l?rn(seed+71):.5f),y=j+(l?rn(seed+79):.5f);
     float sc=1.93137755f/W;
     V ray=cam[3]+cam[1]*((x-.5f*W)*sc)+cam[2]*((.5f*H-y)*sc);
     Pixel hit=trace(cam[0],ray,seed,ao);sum=sum+hit.color;
     if(l==0)first=hit;
   }
   first.color=sum*(1.f/samples);out[k]=first;
 }
}
extern "C" void drop(V*p,int n){
 #pragma omp parallel for
 for(int i=0;i<n;i++){
   RTCRayHit r={};r.ray={p[i].x,p[i].y,500,0,0,0,-1,0,900,1u,0,0};
   r.hit.geomID=RTC_INVALID_GEOMETRY_ID;RTCIntersectContext ctx;rtcInitIntersectContext(&ctx);
   rtcIntersect1(scene,&ctx,&r);
   p[i].z=r.hit.geomID==RTC_INVALID_GEOMETRY_ID?NAN:500-r.ray.tfar;
 }
}
