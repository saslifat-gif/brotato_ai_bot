// Isolated Loud v1.1 backend with D5 wave-17 pursuit. Caller owns one Pool per worker.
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
struct Rand {
    uint32_t mt[624],i;
    void init(const uint32_t *p){memcpy(mt,p,sizeof mt);i=p[624];}
    uint32_t draw(){
        if(i>=624){
            for(int j=0;j<624;j++){
                uint32_t t=(mt[j]&0x80000000U)|(mt[(j+1)%624]&0x7fffffffU);
                mt[j]=mt[(j+397)%624]^(t>>1)^((t&1)?0x9908b0dfU:0);
            }
            i=0;
        }
        uint32_t y=mt[i++]; y^=y>>11;y^=(y<<7)&0x9d2c5680U;y^=(y<<15)&0xefc60000U;
        return y^(y>>18);
    }
    double random(){double x=draw()>>5;return (x*67108864.+(draw()>>6))/9007199254740992.;}
};
struct Body {double x,y,u,v;};
struct ChaseState {int role;bool boosted;double since,nextPulse;};
struct Actor:Body{
    ChaseState effect;
    bool reachedFast;
    double hp,r,damage,body,walk,rush,range,launch,stop,ux,uy,next,mass;
    int boss,elite,shoots,pursuit,charge,cool;
};
#include "w17.h"
struct Object:Body{double value,expires;};
struct Hit{double when,damage;int id;};
struct Gun {double damage,reach,period,crit,mult,cd;};
struct Spawn {double t,cx,cy,distance,hp,r,damage,speed,boss,elite,shoots,body,pursuit,walk,rush,range,baby,role;};
struct Params {
    double width,height,duration,wave,horde,speed,hp,maxhp,armor,dodge,leech,regen,pickup,luck,
           cash,bank,xp,level,xp_gain,cap,raw_hp,reach,torture,drain;
};
struct Callback{
    void (*observe)(float*,int,float*,float*,float*,float*);
    void (*pressure)(float*,float*,float*);
    int (*choose)(int,float*,float*);
};
struct Lane {
    Params p;
    Rand damage,drops;
    Body player;
    int ng,ns,spawned,ne,nshot,np,nh,ticks,prev,status,err,bosskills,bosses,kills,income,crates,damageTaken;
    double immune,siphon,regen,elapsed,phys,left;
    int nPursuers,nBuffers,nBuffed,nFast,nChaseHits;
    double fastest;
    Gun guns[6];
    Spawn plan[N];
    Actor actors[N];int live[N];
    Object shots[N],loot[N];Hit pending[MAX_QUEUE];
    Body moves[N];
    float frame[321][10],c[5];int nf;
    int indices[N];double dist[N];
    void heal(double amount){if(!p.torture)p.hp=low(p.hp+amount,p.maxhp);}
    void spawn(int id){
        auto &s=plan[id]; auto &a=actors[id];a={};
        a.x=clip(player.x+s.cx,16,p.width-16); a.y=clip(player.y+s.cy,16,p.height-16);
        if(length(a.x-player.x,a.y-player.y)<350){a.x=p.width-a.x;a.y=p.height-a.y;}
        double dx=player.x-a.x,dy=player.y-a.y,d=length(dx,dy); if(!d)d=1;
        a.u=dx/d*s.speed; a.v=dy/d*s.speed;
        a.hp=s.hp;a.r=s.r;a.damage=s.damage;a.boss=int(s.boss);a.elite=int(s.elite);
        a.body=s.body;a.pursuit=int(s.pursuit);a.charge=s.rush>0;
        a.walk=length(a.u,a.v);a.rush=s.rush;a.range=s.range;
        if(a.charge && (a.walk<.85*s.walk||a.walk>1.15*s.walk))a.walk=s.walk;
        if(s.baby && a.walk>470)a.walk=250;
        a.next=elapsed+.6+s.distance;a.shoots=int(s.shoots);a.stop=a.launch=-1;
        if(p.wave==17 && s.role){
            w17::spawn(a,int(s.role),elapsed);
            nPursuers+=a.effect.role==w17::Pursuer;
            nBuffers+=a.effect.role==w17::Buffer;
        }
        live[ne++]=id;
    }
    void prepare(){
        while(spawned<ns && plan[spawned].t<=elapsed){spawn(spawned);spawned++;}
        for(int j=0;j<ne;j++){
            Actor &a=actors[live[j]];
            if(a.effect.role==w17::Buffer)w17::pulse(a,actors,live,ne,elapsed,nBuffed);
            if(!a.shoots || a.next>elapsed)continue;
            double dx=player.x-a.x,dy=player.y-a.y,d=length(dx,dy);if(!d)d=1;
            dx/=d;dy/=d;
            int major=a.boss||a.elite;a.next=elapsed+(major?1.3:2.2);
            for(int k=-major;k<=major;k++){
                if(nshot==N){err=1;return;}
                double co=k?.9689124217106447:1,si=k*.24740395925452294;
                shots[nshot++]={{a.x,a.y,450*(dx*co-dy*si),450*(dy*co+dx*si)},a.damage,elapsed+4};
            }
        }
        for(int j=0;j<np;j++){
            auto &o=loot[j];double dx=player.x-o.x,dy=player.y-o.y,d=length(dx,dy);
            if(d<=p.pickup){if(!d)d=1;o.u=dx/d*950;o.v=dy/d*950;}
            else o.u=o.v=0;
        }
    }
    void fire(double h){
        int keep=0;
        for(int i=0;i<nh;i++){
            auto hit=pending[i];
            if(hit.when>phys){pending[keep++]=hit;continue;}
            auto &a=actors[hit.id];if(a.hp<=0)continue;
            a.hp-=hit.damage;
            if(phys>=siphon && damage.random()<p.leech){heal(1);siphon=phys+.1;}
            if(a.hp>0)continue;
            kills++;bosskills+=a.boss;
            if(a.elite||a.boss||drops.random()<p.luck)crates++;
            if(drops.random()<high(.35,1-.035*(p.wave-1))){
                int bonus=p.bank>0;p.bank-=bonus;
                loot[np++]={{a.x,a.y,0,0},1.+bonus,0};
            }
        }
        nh=keep;
        double best=1e100;int target=-1;
        for(int i=0;i<ng;i++){
            Gun &g=guns[i];g.cd=high(0,g.cd-h);if(g.cd>0)continue;
            if(target<0)for(int j=0;j<ne;j++){
                auto &a=actors[live[j]];if(a.hp<=0)continue;
                double d=length(player.x-a.x,player.y-a.y);
                if(d<best){best=d;target=live[j];}
            }
            if(best>g.reach)continue;
            if(nh==MAX_QUEUE){err=2;return;}
            double hit=g.damage;if(damage.random()<g.crit)hit*=g.mult;
            pending[nh++]={phys+best/3000,hit,target};g.cd=g.period;
        }
    }
    void touch(double gross){
        if(phys<immune||p.hp<=0)return;
        immune=phys+.45;
        if(damage.random()<p.dodge)return;
        double net=gross*(1-p.armor/(15+fabs(p.armor)));
        double lost=low(p.hp,high(1,floor(net+damage.random())));
        damageTaken+=int(lost);p.hp-=lost;
    }
    void collect(int value){
        if(p.hp<=0)return;
        income+=value;p.cash+=value;p.xp+=value*p.xp_gain;
        while(p.xp>=sq(p.level+4)){
            p.xp-=sq(p.level+4);p.level++;p.raw_hp++;
            p.maxhp=clip(p.raw_hp,1,p.cap);heal(1);
        }
    }
    void move(double x,double y,double h){
        for(int i=0;i<ne;i++){
            Actor &a=actors[live[i]];
            double u=a.u,v=a.v,dx=x-a.x,dy=y-a.y,r=length(dx,dy);
            bool dash=false;
            if(a.effect.role==w17::Pursuer){
                a.walk=w17::sprint(a.effect,phys);
                if(a.walk>600 && !a.reachedFast){nFast++;a.reachedFast=true;}
                fastest=high(fastest,a.walk);
                if(r){u=dx*a.walk/r;v=dy*a.walk/r;}
            }else if(a.effect.role==w17::Buffer){
                const double rate=w17::bufferVelocity(r);
                if(r){u=dx*rate/r;v=dy*rate/r;}
            }else if(a.charge){
                if(a.stop>=0 && phys>=a.stop){a.stop=a.launch=-1;a.cool=1;u=v=0;}
                if(a.stop<0&&!a.cool&&a.range-28<r&&r<=a.range&&dx*u+dy*v>0){
                    a.ux=dx/r;a.uy=dy/r;a.launch=phys+.42;a.stop=a.launch+.74;
                }
                if(a.stop>=0){
                    dash=phys+h>=a.launch;
                    double d=high(0,low(phys+h,a.stop)-high(phys,a.launch));
                    u=a.ux*a.rush*d/h;v=a.uy*a.rush*d/h;
                }else if(r){u=dx*a.walk/r;v=dy*a.walk/r;}
            }else if(r&&(a.pursuit||(a.walk<650&&dx*u+dy*v>.45*r*a.walk))){
                u=dx*a.walk/r;v=dy*a.walk/r;
            }
            double tx=a.x+u*h,ty=a.y+v*h;
            if(dash){tx=clip(tx,0,p.width);ty=clip(ty,0,p.height);}
            a.mass=a.stop>=0?5:1;
            moves[i]={tx,ty,u,v};
        }
        separate(h);
    }
    // Visit cells in the same order as v1.1, including original cell addresses
    // for actors already moved by another pair.
    void separate(double h){
        int heads[512]={},tail[512],link[N],cell[N];
        double amount=low(1,60*h);
        for(int i=0;i<ne;i++){
            auto &a=actors[live[i]]; if(a.hp<=0)continue;
            Body &m=moves[i];
            int cx=int(floor(m.x/50)),cy=int(floor(m.y/50));
            int key=cx*8192+cy;cell[i]=key;
            for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++){
                int q=key+8192*x+y;
                int hash=int((uint32_t(q)*2654435761U)>>23);
                for(int k=heads[hash];k;k=link[k-1]){
                    int j=k-1;if(cell[j]!=q)continue;
                    auto &other=actors[live[j]];auto &b=moves[j];
                    double dx=m.x-b.x,dy=m.y-b.y,r=a.body+other.body,d2=dx*dx+dy*dy;
                    if(d2>=r*r||!d2)continue;
                    double d=pow(d2,.5),push=amount*low(r-d,7)/d;
                    double w=other.mass/(a.mass+other.mass);
                    m.x+=dx*push*w;m.y+=dy*push*w;
                    b.x-=dx*push*(1-w);b.y-=dy*push*(1-w);
                }
            }
            int z=int((uint32_t(key)*2654435761U)>>23);
            link[i]=0;if(heads[z])link[tail[z]]=i+1;else heads[z]=i+1;tail[z]=i;
        }
    }
    static bool swept(const Body &a,const Body &b,double x,double y,double nx,double ny,double r){
        double dx=b.x-a.x-nx+x,dy=b.y-a.y-ny+y;
        double rx=a.x-x,ry=a.y-y;
        if(fabs(rx)>r+fabs(dx)+22||fabs(ry)>r+fabs(dy)+22)return false;
        double norm=dx*dx+dy*dy,t=norm?clip(-(rx*dx+ry*dy)/norm,0,1):0;
        return length(rx+t*dx,ry+t*dy)-21-r<=0;
    }
    void piece(double h,double x,double y,double nx,double ny,double u,double v){
        fire(h);
        move(x-player.u/60,y-player.v/60,h);
        for(int i=0;i<ne;i++){
            auto &a=actors[live[i]];
            if(a.hp>0&&swept(a,moves[i],x,y,nx,ny,a.r)){
                int before=damageTaken;
                touch(a.damage);
                if(a.effect.role==w17::Pursuer){
                    nChaseHits+=damageTaken>before;
                    a.effect.since=phys+h;
                }
            }
            static_cast<Body&>(a)=moves[i];
        }
        for(int group=0;group<2;group++){
            Object *objects=group?loot:shots;int &num=group?np:nshot;
            int kept=0;
            for(int i=0;i<num;i++){
                auto &a=objects[i];
                Body b={a.x+a.u*h,a.y+a.v*h,a.u,a.v};
                if(swept(a,b,x,y,nx,ny,group?16:17)){
                    if(group)collect(int(a.value));else touch(a.value);
                }else objects[kept++]={b,a.value,a.expires};
            }
            num=kept;
        }
        player={nx,ny,u,v};phys+=h;
    }
    void segment(double duration,double u,double v,double &x,double &y){
        double cuts[3]={duration,0,0};int count=1;
        if(u){double t=((u>0?p.width-24:24)-x)/u;if(t>0&&t<duration)cuts[count++]=t;}
        if(v){double t=((v>0?p.height-12:36)-y)/v;if(t>0&&t<duration)cuts[count++]=t;}
        for(int i=1;i<count;i++)for(int j=i;j>0&&cuts[j]<cuts[j-1];j--){
            double tmp=cuts[j];cuts[j]=cuts[j-1];cuts[j-1]=tmp;
        }
        double prior=0;
        for(int i=0;i<count;i++){
            double h=cuts[i]-prior;prior=cuts[i];
            double nx=clip(x+u*h,24,p.width-24),ny=clip(y+v*h,36,p.height-12);
            for(double t=0;t<h-1e-10;){
                double end=low(t+PHYS,h);
                piece(end-t,x+(nx-x)*t/h,y+(ny-y)*t/h,x+(nx-x)*end/h,y+(ny-y)*end/h,u,v);
                if(p.hp<=0||err)return;
                t=end;
            }
            x=nx;y=ny;
        }
    }
    void advance(int action,const double *dirs){
        if(action<0||action>=9||status){err=3;return;}
        prepare();if(err)return;
        double dt=low(STEP,low(left,p.duration-elapsed));
        double lag=low(dt,high(0,dt+STEP-dt-PHYS));
        double speed=high(length(player.u,player.v),p.speed);
        double x=player.x,y=player.y;
        segment(lag,player.u,player.v,x,y);
        if(p.hp>0&&!err)segment(dt-lag,speed*dirs[2*action],speed*dirs[2*action+1],x,y);
        int keep=0;
        for(int j=0;j<ne;j++)if(actors[live[j]].hp>0)live[keep++]=live[j];
        ne=keep;keep=0;
        for(int j=0;j<nshot;j++)if(shots[j].expires>elapsed)shots[keep++]=shots[j];
        nshot=keep;prev=action;elapsed+=dt;left-=dt;ticks++;
        if(p.hp<=0){status=1;return;}
        if(ticks%24==0){
            double lost=low(p.drain,high(0.,p.hp-1));
            p.hp-=lost;damageTaken+=int(lost);
            if(p.torture)p.hp=low(p.maxhp,p.hp+p.torture);
        }
        if(!p.torture && p.regen>0){regen+=STEP*(p.regen+1.25)/11.25;heal(floor(regen));regen-=floor(regen);}
        if(p.wave==20&&bosses&&bosskills>=bosses)status=3;
        else if(elapsed>=p.duration-1e-8||left<=1e-8)status=2;
        if(status)for(int j=0;j<np;j++)p.bank+=loot[j].value;
    }
    Body& body(int group,int i){
        if(group==1)return actors[live[i]];
        return group==2?shots[i]:loot[i];
    }
    void frame_data(){
        nf=1;
        auto &q=player;
        float header[]={float(q.x),float(q.y),float(p.width),float(p.height),float(p.hp),float(p.maxhp),
                        float(p.speed),float(prev),float(p.wave),float(p.duration)};
        memcpy(frame[0],header,sizeof header);
        int majors=0;
        for(int group=1;group<=4;group*=2){
            int num=group==1?ne:(group==2?nshot:np);
            int limit=group==1?120:(group==2?40:96);
            if(num>limit){
                for(int i=0;i<num;i++){
                    auto &o=body(group,i);
                    double d=sq(o.x-q.x)+sq(o.y-q.y);int j=i;
                    while(j>0 && d<dist[j-1]){dist[j]=dist[j-1];indices[j]=indices[j-1];j--;}
                    dist[j]=d;indices[j]=i;
                }
            }
            for(int j=0;j<num&&j<limit;j++){
                int i=num>limit?indices[j]:j;
                auto &o=body(group,i);auto f=frame[nf++];
                f[0]=float(group);f[1]=float(o.x);f[2]=float(o.y);f[3]=float(o.u);f[4]=float(o.v);
                f[5]=group==2?17:16;f[6]=f[7]=f[9]=0;f[8]=.12f;
                if(group==1){
                    auto &a=actors[live[i]];f[5]=a.r?float(a.r):20;f[6]=float(a.damage);
                    if(a.elite||a.boss){majors++;f[9]=float(a.hp);}
                }
            }
        }
        c[0]=float(p.cash);c[1]=float(double(header[9])-left);c[2]=float(p.horde);c[3]=float(majors);c[4]=0;
    }
    void observe(Callback &cb,float *row){
        frame_data();memset(row,0,WIDTH*sizeof(float));
        cb.observe(&frame[0][0],nf,c,row,row+1296,row+1360);
    }
    int decide(Callback &cb,float *cost,const float *draw,float *record){
        // rounded.dll has one mutable MPC world. Restore the matching observation
        // immediately before pressure and planning. Each worker owns its own DLL.
        float x[216]={},nearby[64]={},base[10]={},report[12]={};
        cb.observe(&frame[0][0],nf,c,x,nearby,base);
        float params[]={float(3*clip((double(frame[0][4]/frame[0][5])-.45)/.4,0,1)),
                        float(clip(p.reach*.70,195,350)),.12f,0,0};
        cb.pressure(cost,params,report);
        float probs[9],norm=0,peak=-INFINITY;
        for(int j=0;j<9;j++){probs[j]=base[j]-cost[j];if(probs[j]>peak)peak=probs[j];}
        for(float &a:probs){a=expf(a-peak);norm+=a;}
        if(!isfinite(norm)||norm<=0||base[9]!=0){err=4;return 0;}
        int proposed=0;float best=-1;
        for(int j=0;j<9;j++){
            probs[j]/=norm;
            float v=probs[j]/draw[j];
            if(v>best){proposed=j;best=v;}
        }
        int action=cb.choose(proposed,probs,report);
        record[0]=float(proposed);record[1]=float(action);record[2]=float(damageTaken);record[3]=float(income);
        return action;
    }
};
struct Pool{Callback cb;double dirs[18];int n;Lane *lanes;};
}
API Pool* create(int n,const double *dirs,Callback *cb){
    if(n<1||n>128)return nullptr;
    auto *pool=(Pool*)calloc(1,sizeof(Pool));if(!pool)return nullptr;
    pool->cb=*cb;pool->n=n;memcpy(pool->dirs,dirs,sizeof pool->dirs);
    pool->lanes=(Lane*)calloc(n,sizeof(Lane));if(!pool->lanes){free(pool);return nullptr;}
    return pool;
}
API void destroy(Pool *p){if(p){free(p->lanes);free(p);}}
API int start(Pool *pool,int i,const Params *params,const uint32_t *rng,int ng,const Gun *g,int ns,const Spawn *s){
    if(i<0||i>=pool->n||ns>N||ng<0||ng>6||ns<0)return -1;
    for(int j=0;j<ns;j++){
        double tag=s[j].role;
        if(!(tag>=0 && tag<w17::Count) || tag!=int(tag) || (tag && params->wave!=17))return -1;
    }
    auto &a=pool->lanes[i];memset(&a,0,sizeof a);a.p=*params;
    a.player={a.p.width/2,a.p.height/2,0,0};a.left=a.p.duration;
    a.damage.init(rng);a.drops.init(rng+625);a.ng=ng;a.ns=ns;
    memcpy(a.guns,g,ng*sizeof(Gun));if(ns)memcpy(a.plan,s,ns*sizeof(Spawn));
    for(int j=0;j<ns;j++)a.bosses+=int(s[j].boss);
    return 0;
}
API void observe(Pool *pool,int n,float *rows){
    for(int i=0;i<n;i++){
        auto &a=pool->lanes[i];
        if(!a.status)a.observe(pool->cb,rows+i*WIDTH);
    }
}
API int tick(Pool *pool,int n,float *cost,const float *draw,float *rec,int *status,const int *forced){
    for(int i=0;i<n;i++){
        auto &a=pool->lanes[i];if(a.status)continue;
        int action=forced?forced[i]:a.decide(pool->cb,cost+9*i,draw+9*i,rec+4*i);
        if(!a.err)a.advance(action,pool->dirs);
        if(a.err)return a.err;
        status[i]=a.status;
    }
    return 0;
}
API void result(Pool *pool,int i,double *out){
    auto &a=pool->lanes[i];auto &p=a.p;
    double row[]={double(a.ticks),double(a.status),a.elapsed,a.left,p.hp,p.maxhp,p.cash,p.bank,
        p.level,p.xp,p.raw_hp,double(a.kills),double(a.bosskills),double(a.damageTaken),double(a.income),double(a.crates),
        a.player.x,a.player.y,a.player.u,a.player.v,double(a.ne),double(a.nshot),double(a.np),a.phys};
    memcpy(out,row,sizeof row);
}
// Separate diagnostics, kept out of observation and planning.
API int pursuit_width(){return int(sizeof(Spawn)/sizeof(double));}
API void pursuit_result(Pool *pool,int i,double *out){
    const auto &a=pool->lanes[i];
    double row[]={double(a.nPursuers),double(a.nBuffers),double(a.nBuffed),double(a.nFast),
                  double(a.nChaseHits),a.fastest};
    memcpy(out,row,sizeof row);
}
