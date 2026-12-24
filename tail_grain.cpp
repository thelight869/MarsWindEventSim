#include "grain.cpp"
#include <cstdio>
int main(){
 static float bed[640*320],floorG[640*320];
 if(fread(bed,4,640*320,stdin)!=640*320 || fread(floorG,4,640*320,stdin)!=640*320)return 2;
 puts("tick,bin,live,mean_vx,mean_vz,mean_speed,mean_height,born,rest,out,bounces");
 for(int j=0;j<=38400;j++){
 if(j){
 if((j-1)%8==0)field((j-1)/1920.f,bed,floorG);
 evolve(1.f/1920,bed);
 }
 if(j%64==0){
 int n[3]={};double vx[3]={},vz[3]={},spd[3]={},h[3]={};
 for(auto p:g){
 int k=int(p.d>=.0008f)+int(p.d>=.00115f);
 n[k]++;vx[k]+=p.u;vz[k]+=p.w;spd[k]+=sqrt(p.u*p.u+p.v*p.v+p.w*p.w);
 h[k]+=p.z-bed[indexG(p.x,p.y)];
 }
 for(int k=0;k<3;k++){
 double a=n[k]?1./n[k]:NAN;
 printf("%d,%d,%d,%g,%g,%g,%g,%d,%d,%d,%d\n",j,k,n[k],vx[k]*a,vz[k]*a,spd[k]*a,h[k]*a,births,land,outside,bounces);
 }
 }
 }
}
