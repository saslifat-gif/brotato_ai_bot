// No changes to the arena or trained callback. This module owns its pools.
#include "../sick11/sick.cpp"

namespace {
struct Intake {int targets,crowded,redirect,exposed;};
struct Drop {double x,y,d,value;};

static void raid(const float (*f)[10],int n,const double* dirs,float *cost,const float* base,
        double attract,double armor,double leech,int guns,double reach,int mode,Intake &log){
    auto p=f[0];double hp=p[4],maxhp=high(p[5],1),speed=p[6],frac=hp/maxhp;
    if(mode==0||frac<=.18||hp<=4||leech<=0)return;
    // The 32 nearest pickups and 64 nearest visible enemies are the
    // same packets used in the hazard overlay. Don't chase magnetized drops.
    Drop pile[32];int num=0,near=0,shootable=0;
    double worstHit=0;bool major=false;
    for(int i=1;i<n;i++){
        auto o=f[i];int type=int(o[0]);
        double x=o[1]-p[0],y=o[2]-p[1],d=length(x,y);
        if(type==1){
            near+=d<420;shootable+=d<reach;
            if(d<520)worstHit=high(worstHit,ceil(o[6]*(1-armor/(15+fabs(armor)))));
            if(o[9]>0&&d<650)major=true;
        }
        if(type!=4||d<high(41,attract+6)||d>1150||num>=32)continue;
        pile[num++]={x,y,d,1./(1+sq(d/510))};
    }
    if(!num)return;
    log.targets++;log.crowded+=near>=4;
    // Baseline retains control when an ordinary contact could kill.
    if(hp<=worstHit+1)return;
    bool sustain=guns>=4&&leech>=.16&&shootable>0;
    double strength=clip((frac-.18)/.34,0,1);
    if(!sustain && near>0)strength*=.58;
    if(mode==2 && (near>0 && (hp<=2*worstHit+2 || major)))strength*=.20;
    double score[9]={},hazard[9]={},severe[9]={},pressure[9]={};
    double scale=.01;
    // Value a sweep through a pile, not just the nearest singleton. A split
    // pile can be approached from either side, without a zero vector at center.
    double range=high(44,attract+16);
    for(int j=1;j<9;j++){
        double ax=dirs[j*2],ay=dirs[j*2+1];
        for(int i=0;i<num;i++){
            auto &q=pile[i];
            double z=q.x*ax+q.y*ay;
            if(z<=0)continue;
            double align=z/q.d;
            double lateral=fabs(q.x*ay-q.y*ax);
            score[j]+=q.value*(.45*align*align+1.6*clip(1.-lateral/(range+.16*q.d),0,1)
                     +.7*clip((range+speed*.45-q.d)/210.,0,1)*align);
        }
        scale=high(scale,score[j]);
    }
    for(int i=1;i<n;i++){
        auto o=f[i];int type=int(o[0]);if(type>3)continue;
        bool body=type==1,cue=type==3,slash=cue&&o[5]==0;
        double dx=o[1]-p[0],dy=o[2]-p[1],d=length(dx,dy);
        if(d>(cue?1100:640))continue;
        bool dash=body&&o[8]>0;
        double u=o[3],v=o[4];
        if(dash&&u*u+v*v<10000){u=-830*dx/high(1,d);v=-830*dy/high(1,d);}
        double begin=cue?o[7]:0,end=cue?o[7]+o[8]:(body?.30:.42);
        double si=slash?sin(o[6]):0,co=slash?cos(o[6]):1;
        for(int j=0;j<9;j++){
            double vx=speed*dirs[j*2],vy=speed*dirs[j*2+1],du=u-vx,dv=v-vy;
            double t=clip(-(dx*du+dy*dv)/(1+du*du+dv*dv),begin,end);
            double rx=dx+u*t-(clip(p[0]+t*vx,24,p[2]-24)-p[0]);
            double ry=dy+v*t-(clip(p[1]+t*vy,36,p[3]-12)-p[1]);
            double gap=slash?length(high(0,fabs(rx*co+ry*si)-150),high(0,fabs(ry*co-rx*si+18)-16))-21:
                             length(rx,ry)-21-o[5];
            double risk=clip((42-gap)/47.,0,1.4)/(1+2*t);
            if(!body||dash||o[9]>0)severe[j]+=risk;
            else{
                hazard[j]=high(hazard[j],risk);
                pressure[j]+=risk;
            }
        }
    }
    double prior[9],best=-1e30;
    for(int j=0;j<9;j++){prior[j]=base[j]-cost[j];best=high(best,prior[j]);}
    int before=0,after=0;
    double final[9];
    for(int j=0;j<9;j++){
        double vx=dirs[2*j],vy=dirs[2*j+1];
        double nx=p[0]+vx*speed*.24,ny=p[1]+vy*speed*.24;
        double edge=low(low(nx-24,p[2]-24-nx),low(ny-36,p[3]-12-ny));
        double coast=vx*dirs[2*int(p[7])]+vy*dirs[2*int(p[7])+1];
        // 'rush' is willing to eat an ordinary hit even in a crowd.
        // Never relax the projectile, elite, warning and dash guards.
        double force=mode==2?25.:41.;
        double contact=mode==2?13.:6.;
        double take=force*score[j]/scale+3*coast-contact*hazard[j]
                    -2.*pressure[j]-10*clip((60-edge)/100,0,2);
        final[j]=prior[j]+strength*(take-.87*(prior[j]-best)-94*severe[j]);
        if(prior[j]>prior[before])before=j;
        if(final[j]>final[after])after=j;
        cost[j]=float(base[j]-final[j]);
    }
    log.redirect+=before!=after;log.exposed+=hazard[after]>.55;
}
}
API void rush(Pool *pool,int n,float *cost,const Style *cfg,const float *rows,const int *use,const int *mode,Intake *log){
    steer11(pool,n,cost,cfg,rows,use);
    for(int i=0;i<n;i++){
        auto &l=pool->lanes[i];
        if(l.status||mode[i]==0)continue;
        pack(l);
        raid(l.frame,l.nf,pool->dirs,cost+9*i,rows+i*WIDTH+1360,l.p.pickup,l.p.armor,l.p.leech,l.ng,l.p.reach,mode[i],log[i]);
        l.frame_data();
    }
}
API void earnings(Pool *pool,int i,int *out){
    auto &l=pool->lanes[i];
    out[0]=l.generated;out[1]=l.income-int(l.cnt.bonus_cash);out[2]=int(l.cnt.materials);
}
API int rush_tests(){
    float f[6][10]={{500,500,1400,1100,36,60,500,0,9,60},{4,840,500},{4,840,510},{4,840,490},{1,690,500,-100,0,20,10}};
    double dirs[18]={0,0,1,0,-1,0,0,1,0,-1};Intake data={};
    float z[9]={},q[9]={};z[2]=-18;
    raid(f,5,dirs,z,q,150,8,.25,6,450,1,data);
    if(z[1]>=z[2]||!data.redirect)return 1;
    f[0][4]=10;memset(z,0,sizeof z);raid(f,5,dirs,z,q,150,8,.25,6,450,1,data);
    if(z[1]!=0)return 2;
    f[0][4]=60;f[5][0]=3;f[5][1]=670;f[5][2]=500;f[5][5]=23;f[5][7]=.34;f[5][8]=.14;
    raid(f,6,dirs,z,q,150,8,.25,6,450,1,data);
    return z[1]>z[3]?0:3;
}
