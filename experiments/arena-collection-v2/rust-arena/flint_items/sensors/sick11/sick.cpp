// New steering only. Compile the full pinned Sick simulation in this module;
// no pool or lane is ever passed across DLL boundaries.
#include "../sick/sick.cpp"

// One reactive cost correction. Input is the current public Sensor V2 packet.
// No cloned states, future spawns, internal aggro/target IDs or planner.
static void evade(const float (*f)[10],int n,const double *dirs,float *cost){
    const auto p=f[0];double x=p[0],y=p[1],w=p[2],h=p[3],speed=p[6];
    double summed[9]={},peak[9]={},crowd[9]={};
    for(int i=1;i<n;i++){
        auto o=f[i];int kind=int(o[0]);if(kind<1||kind>3)continue;
        double dx=o[1]-x,dy=o[2]-y,d2=dx*dx+dy*dy;
        bool cue=kind==3,body=kind==1,slash=cue&&o[5]==0;
        if(d2>sq(cue?1000:690))continue;
        double radius=o[5]+21;
        double start=cue?o[7]:0,end=cue?start+o[8]:(body?.34:.44);
        double u=o[3],v=o[4];
        double d=high(1,sqrt(d2));
        // A visible charge cue without movement: be cautious along the
        // approximate radial line. No hidden launch time or heading.
        bool charge=body&&o[8]>0;
        if(charge && u*u+v*v<sq(100)){u=-dx*820/d;v=-dy*820/d;}
        double c=slash?cos(o[6]):1,s=slash?sin(o[6]):0;
        for(int j=0;j<9;j++){
            double vx=speed*dirs[j*2],vy=speed*dirs[j*2+1];
            double ux=u-vx,uy=v-vy;
            double t=clip(-(dx*ux+dy*uy)/(1+ux*ux+uy*uy),start,end);
            double rx=dx+t*ux,ry=dy+t*uy;
            double gx=x+vx*t,gy=y+vy*t;
            rx+=gx-clip(gx,24,w-24);ry+=gy-clip(gy,36,h-12);
            double gap=slash?length(high(0,fabs(c*rx+s*ry)-150),high(0,fabs(c*ry-s*rx+18)-16))-21:
                               length(rx,ry)-radius;
            double margin=body?(o[9]>0?92:64):40;
            double risk=clip(1.-gap/margin,0,1.8);
            double urgency=1./(1+3*t);
            double q=(risk*risk+1.7*clip(1.-gap/18,0,1))*urgency;
            peak[j]=high(peak[j],q);summed[j]+=q;
            if(body&&d<420){
                double dist=length(dx+.19*ux,dy+.19*uy);
                crowd[j]+=clip((200+radius-dist)/190,0,1);
            }
        }
    }
    for(int j=0;j<9;j++){
        double nx=x+.35*speed*dirs[j*2],ny=y+.35*speed*dirs[j*2+1];
        double edge=low(low(nx-24,w-24-nx),low(ny-36,h-12-ny));
        cost[j]+=float(14*peak[j]+4*summed[j]+2.5*crowd[j]+7*clip((95-edge)/140.,0,2));
    }
}
API void steer11(Pool* pool,int n,float *cost,const Style* cfg,const float* rows,const int *use){
    steer(pool,n,cost,cfg,rows);
    for(int i=0;i<n;i++){
        auto &l=pool->lanes[i];
        if(l.status || !use[i])continue;
        pack(l);
        evade(l.frame,l.nf,pool->dirs,cost+9*i);
        l.frame_data(); // Restore original neural input for the choice callback.
    }
}
API int dodge_test(){
    float frame[2][10]={{500,500,1000,1000,50,50,450},{1,660,500,-400,0,24}};
    double dirs[18]={0,0,1,0,-1,0,0,1};
    float cost[9]={};
    evade(frame,2,dirs,cost);
    if(cost[1]<cost[2]+10)return 1;
    frame[1][0]=3;frame[1][3]=0;frame[1][5]=23;frame[1][7]=.34;frame[1][8]=.14;
    memset(cost,0,sizeof cost);evade(frame,2,dirs,cost);
    return cost[1]>cost[3]+5?0:2;
}
