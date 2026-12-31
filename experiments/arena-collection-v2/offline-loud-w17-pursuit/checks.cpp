// Offline tests, separate from game and policy DLLs.
#include "combat.cpp"
#define CHECK(expr) do{if(!(expr))return __LINE__;}while(0)
API int mechanics(){
    Actor a[5]={};int ids[]={0,1,2,3,4},buffs=0;
    for(auto &e:a){e.walk=330;e.u=330;e.hp=607;}
    w17::spawn(a[0],w17::Buffer,0);
    w17::spawn(a[1],w17::Pursuer,0);
    w17::spawn(a[2],w17::Pursuer,0);
    w17::spawn(a[3],w17::Helmet,0);
    w17::spawn(a[4],w17::Pursuer,0);
    a[2].x=301;a[4].hp=0;
    auto &p=a[1];
    CHECK(p.hp==552 && p.walk==150 && p.damage==28);
    CHECK(w17::sprint(p.effect,.99)==150 && w17::sprint(p.effect,1)==195);
    CHECK(w17::sprint(p.effect,9)==555 && w17::sprint(p.effect,20)==600);
    p.hp=390;
    w17::pulse(a[0],a,ids,5,.34,buffs);CHECK(!buffs);
    w17::pulse(a[0],a,ids,5,.35,buffs);
    CHECK(buffs==1 && p.hp==1379 && p.damage==35 && p.walk==225);
    CHECK(a[2].hp==552 && a[3].hp==252 && a[4].hp==0);
    CHECK(w17::sprint(p.effect,4)==405 && w17::sprint(p.effect,9)==630);
    CHECK(w17::sprint(p.effect,10)==675 && w17::sprint(p.effect,40)==675);
    a[2].x=299;p.hp-=70;
    w17::pulse(a[0],a,ids,5,4.30,buffs);CHECK(buffs==1);
    w17::pulse(a[0],a,ids,5,4.35,buffs);CHECK(buffs==2 && p.hp==1309);
    CHECK(a[2].walk==405 && w17::bufferVelocity(400)<0 &&
          w17::bufferVelocity(520)==0 && w17::bufferVelocity(620)>0);
    Lane *l=(Lane*)calloc(1,sizeof(Lane));CHECK(l);
    l->ne=1;l->actors[0]=p;l->actors[0].r=26;l->actors[0].x=44;
    l->p.hp=73;l->p.armor=9;l->phys=12;
    l->piece(PHYS,0,0,0,0,0,0);
    bool reset=l->nChaseHits==1 && l->nFast==1 && w17::sprint(l->actors[0].effect,l->phys)==225;
    free(l);CHECK(reset);
    return 0;
}

// Fixed player trajectory. Only the first enemy state and prior age are inputs.
// No shots, other bodies, post-contact immune period or future buff knowledge.
API int replay(const double (*path)[5],int n,const double *e,double *out){
    Lane *l=(Lane*)calloc(1,sizeof(Lane));
    if(!l || n<2){free(l);return -1;}
    l->ne=1;
    Actor &a=l->actors[0];
    a.x=e[0];a.y=e[1];a.r=e[2];a.walk=e[3];a.hp=1;a.pursuit=1;a.stop=a.launch=-1;
    if(e[4]>=0)a.effect={w17::Pursuer,e[5]>0,-e[4],0};
    bool overlap=false;
    double u=path[0][3],v=path[0][4];
    for(int i=1;i<n;i++){
        auto from=path[i-1],to=path[i];double dt=to[0]-from[0];
        if(dt<=0 || dt>1.1){free(l);return -1;}
        double vx=(to[1]-from[1])/dt,vy=(to[2]-from[2])/dt;
        for(double t=0;t<dt-1e-10;){
            double h=low(PHYS,dt-t);
            double x=from[1]+vx*t,y=from[2]+vy*t;
            l->move(x-u/60,y-v/60,h);
            overlap|=Lane::swept(a,l->moves[0],x,y,x+vx*h,y+vy*h,a.r);
            static_cast<Body&>(a)=l->moves[0];
            u=vx;v=vy;l->phys+=h;t+=h;
        }
    }
    out[0]=a.x;out[1]=a.y;out[2]=a.walk;
    free(l);
    return int(overlap);
}
