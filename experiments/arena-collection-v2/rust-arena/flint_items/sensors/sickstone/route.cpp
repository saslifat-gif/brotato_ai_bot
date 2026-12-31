// Optional movement selector, after the existing MPC. Score visible geometry
// only. The original combat DLL remains responsible for every simulated tick.
// Compiled in items.cpp after turn.cpp, with the same extended Lane.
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
API int choose(Pool *pool,int n,float *cost,const float *draw,float *rec,int *out,const Route *routes){
    for(int i=0;i<n;i++){
        auto &l=pool->lanes[i];if(l.status)continue;
        float *record=rec+4*i;
        int action=l.decide(pool->cb,cost+9*i,draw+9*i,record);
        if(l.err)return l.err;
        if(routes[i].reach>0)action=select_move(l,pool->dirs,action,int(record[0]),routes[i]);
        out[i]=action;record[1]=float(action);
    }
    return 0;
}
