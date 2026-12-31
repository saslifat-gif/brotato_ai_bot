// Offline Ghost Flint material-seeking postplanner. Only visible frame data.
// Compile against the exact same Lane/Pool layout; no simulator updates here.
#include "items.cpp"
#include <stdint.h>

static int collect_route(const Lane& l,const double *dir,int original,double reach,uint64_t *stats){
    stats[0]++;
    const auto *p=l.frame[0];
    const double x=p[0],y=p[1],speed=p[6],hp=p[4]/high(1,p[5]);
    if(hp<.30 || p[4]<=3)return original;
    const double dt=.36,travel=dt*speed;
    double reward[9]={},hazard[9]={},danger[9]={},urgent[9]={};
    int seen=0,pressure=0;
    double radius=clip(reach,55,400);
    for(int i=1;i<l.nf;i++){
        auto o=l.frame[i];
        if(int(o[0])!=4)continue;
        double rx=o[1]-x,ry=o[2]-y,r2=sq(rx)+sq(ry);
        if(r2<=sq(radius*.94)||r2>sq(radius+travel+285))continue;
        // Drops already flying to us need no further detour.
        if(sq(o[3])+sq(o[4])>sq(750))continue;
        const double d=sqrt(r2),w=1/(1+sq((d-radius)/215));
        seen++;
        for(int j=1;j<9;j++){
            double dx=dir[2*j],dy=dir[2*j+1];
            double path=clip(rx*dx+ry*dy,0,travel);
            double gap=length(rx-dx*path,ry-dy*path)-radius;
            double gain=clip((d-radius-high(0,gap))/high(1,travel),0,1);
            reward[j]+=w*(gain+1.45*clip((30-gap)/60,0,1));
        }
    }
    if(!seen)return original;
    stats[1]++;
    int prev=int(p[7]);
    double ux=dir[2*prev],uy=dir[2*prev+1];
    for(int i=1;i<l.nf;i++){
        auto o=l.frame[i];int kind=int(o[0]);
        if(kind!=1&&kind!=2)continue;
        double rx=o[1]-x,ry=o[2]-y,r2=sq(rx)+sq(ry);
        if(r2>sq(730))continue;
        if(r2<sq(450))pressure++;
        double dx=rx+.025*(o[3]-speed*ux),dy=ry+.025*(o[4]-speed*uy);
        for(int j=0;j<9;j++){
            double vx=o[3]-dir[j*2]*speed,vy=o[4]-dir[j*2+1]*speed;
            double t=clip(-(dx*vx+dy*vy)/(1+sq(vx)+sq(vy)),0,kind==2?.45:.34);
            double gap=length(dx+t*vx,dy+t*vy)-o[5]-21;
            double risk=clip((36-gap)/36,0,1.65)*(1-.60*t/.45)*(kind==2?1.35:1.);
            hazard[j]+=risk;
            danger[j]=high(danger[j],risk);
            if(t<.19 && gap<6)urgent[j]+=1;
        }
    }
    if(pressure>=4)stats[2]++;
    double best=0;int action=original;
    // Preserve the original action absent a real pickup improvement. A crowd
    // no longer cuts pickup priority to 25%; it slightly raises the incentive.
    double value=(pressure>=4?1.14:1.)*(p[8]<5?1.2:1.)*clip((hp-.24)/.46,.12,1);
    for(int j=1;j<9;j++){
        if(j==original || urgent[j]>urgent[original])continue;
        double gain=reward[j]-reward[original];
        if(gain<.12)continue;
        double extra=high(0,danger[j]-danger[original]);
        if(extra>(hp>=.68?.65:.26))continue;
        double ax=dir[2*j],ay=dir[2*j+1];
        double nx=x+ax*travel,ny=y+ay*travel;
        double wall=low(low(nx-24,p[2]-24-nx),low(ny-36,p[3]-12-ny));
        double turn=1-ax*dir[2*original]-ay*dir[2*original+1];
        double score=value*low(2.8,gain)-.28-.30*turn
            -1.55*extra-.26*high(0,hazard[j]-hazard[original])
            -1.5*clip((60-wall)/100,0,1.8);
        if(score>best){best=score;action=j;}
    }
    if(action!=original){stats[3]++;if(pressure>=4)stats[4]++;}
    return action;
}
API int collect_moves(Pool *pool,int n,float *cost,const float *draw,float *rec,
                      int *out,const Route *routes,const int *enabled,uint64_t *stats){
    int err=choose(pool,n,cost,draw,rec,out,routes);
    if(err)return err;
    for(int i=0;i<n;i++){
        auto& l=pool->lanes[i];
        if(!enabled[i]||l.status)continue;
        int action=collect_route(l,pool->dirs,out[i],l.p.pickup,stats+5*i);
        out[i]=action;rec[4*i+1]=float(action);
    }
    return 0;
}
