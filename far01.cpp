#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
using namespace std;
struct Grain { float x,y,z,u,v,w,d,shade; int hit; };
static vector<Grain> g;
static mt19937 rng(43);
static float rand01(){return (rng()>>8)*(1.f/16777216);}
static float smooth(float v){v=clamp(v,0.f,1.f);return v*v*(3-2*v);}
static float wind[640*320];
static int births=0,land=0,outside=0,bounces=0;
static int indexG(float x,float y){return int((x+40)*8)*320+int((y+10)*8);}
static void field(float t,const float *bed,const float *floor){
 float decay=1-smooth((t-10)/9.75),source=1-smooth((t-10)/2.5);
 for(int i=0;i<640;i++){
    float x=(i+.5f)/8-40,a=(34-x-8*t)/5.4f,b=a+32/5.4f;
    float gust=16*expf(-.5f*a*a)+19*expf(-.5f*b*b);
    for(int j=0;j<320;j++){
      float y=(j+.5f)/8-10,r=(y-4)/12;
      wind[i*320+j]=(6.8f+gust*expf(-.5f*r*r))*decay;
    }
 }
 // thinning over full 80 by 40 metre ground, no view inputs
 for(int k=0;k<2000*source;k++){
    float x=-40+80*rand01(),y=-10+40*rand01();
    if(x>=39.99999f||y>=29.99999f)continue;
    int l=indexG(x,y);float u=wind[l];
    if(bed[l]-floor[l]>.0001f||u<=9||rand01()>powf((u-9)/17,1.4f))continue;
    if(y<14.75f||rand01()>=smooth((y-14.75f)/2))continue;
    float d=.00045f+.00105f*rand01();
    g.push_back({x,y,bed[l]+.003f,-u*(.14f+.27f*rand01()),(rand01()-.5f)*2.4f,
      (.085f+.15f*rand01())*u,d,.16f+.54f*rand01(),0});births++;
 }
}
static void evolve(float dt,const float *bed){
 for(size_t k=0;k<g.size();){
    Grain &p=g[k];
    int l=indexG(p.x,p.y);float du=-wind[l]-p.u;
    float drag=.75f*.018f*1.3f/(2900*p.d)*sqrtf(du*du+p.v*p.v+p.w*p.w);
    p.u+=dt*drag*du;p.v-=dt*drag*p.v;p.w-=dt*(3.71f+drag*p.w);
    p.x+=p.u*dt;p.y+=p.v*dt;p.z+=p.w*dt;
    bool dead=p.x<=-40||p.x>=39.99999||p.y<=-10||p.y>=29.99999||p.z>=10;
    if(dead)outside++;
    else {
      float z=bed[indexG(p.x,p.y)]+.5f*p.d;
      if(p.z<=z){
        if(z-p.z>.05f||p.hit>=2||p.w>-.85f){dead=true;land++;}
        else {p.hit++;p.w*=-.36f;p.u*=.64f;p.v*=.64f;p.z=z;bounces++;}
      }
    }
    if(dead){p=g.back();g.pop_back();}else k++;
 }
}
struct Dot {int i;float depth,cover,shade;};
static vector<Dot> dots;
static void observe(const float*depth,float f){
 dots.clear();
 for(auto &p:g){
   float b=p.y+5.3f,c=p.z-1.45f,z=.99992743f*b-.01204732f*c;
   if(z<.08f)continue;
   float scale=f/z,x=320+p.x*scale,y=180-(.01204732f*b+.99992743f*c)*scale;
   // equal-area square footprint, exact subpixel box coverage
   float r=.44311346f*p.d*scale;
   if(x+r<0||x-r>=640||y+r<0||y-r>=360)continue;
   for(int j=max(0,int(y-r));j<=min(359,int(y+r));j++)
    for(int i=max(0,int(x-r));i<=min(639,int(x+r));i++){
       int l=j*640+i;if(z>=depth[l])continue;
       float a=(min(i+1.f,x+r)-max(float(i),x-r))*(min(j+1.f,y+r)-max(float(j),y-r));
       if(a>1e-6f)dots.push_back({l,z,a,p.shade});
    }
 }
}
extern "C" int step(int tick,const float*bed,const float*floor,const float*depth,float focal,Dot*dst,int cap,int*stats){
 if(tick>0){
   if((tick-1)%8==0)field((tick-1)/1920.f,bed,floor);
   evolve(1.f/1920,bed);
 }
 observe(depth,focal);
 if(int(dots.size())>cap)return -1;
 copy(dots.begin(),dots.end(),dst);
 stats[0]=births;stats[1]=g.size();stats[2]=land;stats[3]=outside;stats[4]=bounces;
 return dots.size();
}
