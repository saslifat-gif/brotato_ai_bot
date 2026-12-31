// Campaign v1.1 Well-Rounded SMG combat backend. Caller owns one Pool per worker.
// No fast math: movement order, delayed command boundaries and PRNG streams matter.
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
namespace {
constexpr int N=2048, MAX_QUEUE=1024, WIDTH=1370;
constexpr double STEP=1./24, PHYS=1./60;
inline double low(double a,double b){return a<b?a:b;}
inline double high(double a,double b){return a>b?a:b;}
inline double clip(double a,double b,double c){return low(high(a,b),c);}
inline double sq(double x){return x*x;}
// Compensate the squared sum and correct the rounded root. Arena values
// are bounded, so there is no need to scale against exponent overflow.
inline double length(double x,double y){
    double a=x*x,b=y*y;
    if(a<b){double t=x;x=y;y=t;t=a;a=b;b=t;}
    double sum=a+b;
    if(!sum)return 0;
    double r=sqrt(sum);
    double err=(a-sum+b)+fma(x,x,-a)+fma(y,y,-b);
    return r+(fma(-r,r,sum)+err)/(2*r);
}

struct Lane { const float (*frame)[10]; int nf; };

struct Style {double gather,coast,orbit,avoid,sharp,radius;};
static void policy(const Lane& l,const double *dir,float *cost,const Style& s,const float* base){
    auto p=l.frame[0];double x=p[0],y=p[1],w=p[2],h=p[3],speed=p[6];
    double cx=(x-w*.5)/(w*.5),cy=(y-h*.5)/(h*.5),r=length(cx,cy);
    double radius=s.radius==1?.67:s.radius;
    double ox=-cy+(radius-r)*cx*2.6,oy=cx+(radius-r)*cy*2.6;
    double os=length(ox,oy);if(os>.01){ox/=os;oy/=os;}else{ox=1;oy=0;}
    double vx=dir[2*int(p[7])],vy=dir[2*int(p[7])+1];
    double heat[9]={},loot[9]={},worst[9]={};
    double closest=1e20;int count=0;
    for(int i=1;i<l.nf;i++){
        const float *o=l.frame[i];int kind=int(o[0]);
        double rx=o[1]-x,ry=o[2]-y,r2=rx*rx+ry*ry;
        if(kind==4 && s.gather>0){
            if(r2<sq(109)||r2>sq(840))continue;
            double d=sqrt(r2);double weight=1/(1+r2/sq(320));
            for(int j=1;j<9;j++){
                double a=(rx*dir[2*j]+ry*dir[2*j+1])/d;
                loot[j]+=weight*(a+.45*sq(high(0,a)));
            }
        }
        if(kind!=1&&kind!=2)continue;
        if(kind==1){closest=low(closest,r2);if(r2<sq(450))count++;}
        if(s.avoid<=0||r2>sq(650))continue;
        // Relative closest approach, with shorter prediction for turning enemies.
        double horizon=kind==1?.36:.48;
        double rad=o[5]+21;
        for(int j=0;j<9;j++){
            double u=o[3]-speed*dir[2*j],v=o[4]-speed*dir[2*j+1];
            double t=clip(-(rx*u+ry*v)/(1+u*u+v*v),0,horizon);
            double d2=sq(rx+u*t)+sq(ry+v*t);
            if(d2>sq(rad+120))continue;
            double gap=sqrt(d2)-rad;
            double q=clip(1-gap/(kind==2?58:100),0,1.35)*(1-.52*t/horizon);
            double danger=q*q*(kind==2?1.3:1);
            worst[j]=high(worst[j],danger);
            heat[j]+=danger;
        }
    }
    double scale=1;
    for(double v:loot)scale=high(scale,v);
    double gather=s.gather*(count>7?.25:count>3?.6:1.);
    double orbit=s.orbit*(count==0?.32:count<4?.65:1);
    if(p[8]<7)orbit*=.45;
    for(int j=0;j<9;j++){
        double ax=dir[j*2],ay=dir[j*2+1];
        double score=gather*loot[j]/scale+s.coast*(vx*ax+vy*ay)+orbit*(ox*ax+oy*ay);
        double nx=x+speed*ax*.38,ny=y+speed*ay*.38;
        double wall=clip((120-low(low(nx-24,w-24-nx),low(ny-36,h-12-ny)))/150,0,2);
        score-=s.avoid*(1.25*worst[j]+.38*heat[j]+.78*wall);
        if(!j)score-=.5*s.coast;
        cost[j]=float(base[j]-s.sharp*(base[j]-cost[j])-score);
    }
}

struct Route {double radius,weight,risk,inertia,model,reach;};
static int select_move(const Lane &l,const double *dir,int planned,int proposed,const Route &s){
    auto p=l.frame[0];
    const double x=p[0],y=p[1],w=p[2],h=p[3],v=p[6];
    int prev=int(p[7]);
    double vx=dir[2*prev],vy=dir[2*prev+1];
    double cx=(x-w*.5)/(w*.5),cy=(y-h*.5)/(h*.5),r=length(cx,cy);
    double pull=clip((s.radius-r)*2.8,-1.5,1.5);
    double tx=-cy+cx*pull,ty=cx+cy*pull;
    double size=high(.01,length(tx,ty));tx/=size;ty/=size;
    double danger[9]={},sum[9]={},barrier[9]={},val[9]={};
    for(int j=0;j<9;j++){
        double ax=dir[2*j],ay=dir[2*j+1];
        double nx=x+v*(vx*.025+ax*.34),ny=y+v*(vy*.025+ay*.34);
        double gap=low(low(nx-24,w-24-nx),low(ny-36,h-12-ny));
        val[j]=s.weight*(tx*ax+ty*ay)+s.inertia*(vx*ax+vy*ay)
            +s.model*((j==planned)+.35*(j==proposed))-(j==0?1.5:0)
            -5*clip((100-gap)/130,0,2);
    }
    for(int i=1;i<l.nf;i++){
        auto f=l.frame[i];const bool shot=f[0]==2;
        if(!shot&&f[0]!=1)continue;
        double rx=f[1]-x,ry=f[2]-y;
        if(sq(rx)+sq(ry)>sq(850))continue;
        double dx=rx+(f[3]-vx*v)*.025,dy=ry+(f[4]-vy*v)*.025;
        double hit=f[5]+21;
        double horizon=s.reach*(shot?1:.82);
        for(int j=0;j<9;j++){
            double u=f[3]-dir[j*2]*v,z=f[4]-dir[j*2+1]*v;
            double dt=clip(-(dx*u+dy*z)/(1+u*u+z*z),0,horizon);
            double d2=sq(dx+dt*u)+sq(dy+dt*z);
            if(d2>sq(hit+150))continue;
            double d=sqrt(d2)-hit;
            double near=clip((42-d)/42,0,1.55);
            double immed=clip((13-d)/13,0,1.35)*clip((.24-dt)/.16,0,1);
            double factor=(shot?1.15:1)*(.16+.84*sq(1-dt/horizon));
            double risk=(near+immed*3.2)*factor;
            danger[j]=high(danger[j],risk);sum[j]+=risk;
            barrier[j]+=sq(clip((125-d)/125,0,1))*(1-.68*dt/horizon);
        }
    }
    double best=-1e20;int index=planned;
    for(int j=0;j<9;j++){
        double score=val[j]-s.risk*(danger[j]+.15*sum[j]+.28*barrier[j]);
        if(score>best){best=score;index=j;}
    }
    return index;
}

}
API void guide(const float (*frame)[10],int n,const double *dir,float *cost,const Style *style,const float *base){
    policy({frame,n},dir,cost,*style,base);
}
API int route_live(const float (*frame)[10],int n,const double *dir,int b,int a,const Route *route){
    return select_move({frame,n},dir,b,a,*route);
}
