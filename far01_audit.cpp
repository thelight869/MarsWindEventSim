#include "far01.cpp"
#include <cstdio>
int main(){
 static float bed[640*320],floorG[640*320];
 if(fread(bed,4,640*320,stdin)!=640*320 || fread(floorG,4,640*320,stdin)!=640*320)return 2;
 puts("tick,born,live,rest,exit,bounce,min_birth_y,min_flight_y");
 float a=1e6,b=1e6;
 for(int j=0;j<=38400;j++){
 if(j){
 if((j-1)%8==0){
   size_t start=g.size();
   field((j-1)/1920.f,bed,floorG);
   for(size_t i=start;i<g.size();i++)a=min(a,g[i].y);
 }
 evolve(1.f/1920,bed);
 for(auto &p:g)b=min(b,p.y);
 }
 if(j%64==0)printf("%d,%d,%zu,%d,%d,%d,%.9g,%.9g\n",j,births,g.size(),land,outside,bounces,a,b);
 }
}
