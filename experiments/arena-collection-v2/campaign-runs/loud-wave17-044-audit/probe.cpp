// Diagnostic only. Compile the same campaign movement, collision and planner code
// in a temporary library, without replacing any installed DLL.
#include "../../offline-loud-smg-campaign11/turn.cpp"

// One pursuer. Fixed, linearly interpolated native player path. No combat,
// separation from other actors, policy, damage RNG, or observations after the hit.
API int chase(const double (*path)[5], int n, const double *enemy, double *out) {
    Lane *l=(Lane*)calloc(1,sizeof(Lane));
    if(!l || n<2){free(l);return -1;}
    auto &a=l->actors[0];
    l->ne=1; l->live[0]=0;
    a.x=enemy[0]; a.y=enemy[1]; a.r=enemy[2]; a.walk=enemy[3];
    a.pursuit=1; a.hp=1; a.stop=a.launch=-1;
    bool overlap=false;
    double best=1e10;
    double u=path[0][3],v=path[0][4];
    for(int i=1;i<n;i++){
        auto from=path[i-1],to=path[i];
        const double dt=to[0]-from[0];
        if(dt<=0 || dt>.15){free(l);return -1;}
        const double vx=(to[1]-from[1])/dt,vy=(to[2]-from[2])/dt;
        for(double t=0;t<dt-1e-10;){
            const double h=low(PHYS,dt-t);
            const double x=from[1]+vx*t,y=from[2]+vy*t;
            // As in Lane::piece, lag the chase target by a physics frame.
            l->move(x-u/60,y-v/60,h);
            const Body &b=l->moves[0];
            overlap |= Lane::swept(a,b,x,y,x+vx*h,y+vy*h,a.r);
            static_cast<Body&>(a)=b;
            u=vx;v=vy;t+=h;
            best=low(best,length(a.x-x-u*h,a.y-y-v*h)-21-a.r);
        }
    }
    out[0]=a.x;out[1]=a.y;out[2]=best;
    free(l);
    return int(overlap);
}

// Feed the arena the SAME packed inputs as the live bridge, not a new scene.
API void inject(Pool *p,const float (*frame)[10],int n,const float *c,float *row){
    Lane &l=p->lanes[0];
    l.nf=n;
    memcpy(l.frame,frame,n*sizeof(l.frame[0]));
    memcpy(l.c,c,sizeof(l.c));
    p->cb.observe(&l.frame[0][0],n,l.c,row,row+1296,row+1360);
}
API int decide_one(Pool *p,double reach,const Style *s,float *cost,const float *base,const float *draw,float *record){
    Lane &l=p->lanes[0];l.p.reach=reach;
    policy(l,p->dirs,cost,*s,base);
    int a=l.decide(p->cb,cost,draw,record);
    return l.err ? -1 : a;
}
