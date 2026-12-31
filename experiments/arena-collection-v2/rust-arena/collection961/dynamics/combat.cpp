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
constexpr int N=4096, MAX_QUEUE=1024, WIDTH=1370;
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
#include "volumes.h"
#include "motion.h"
#include "attacks.h"
struct Body {double x,y,u,v;};
struct Actor:Body{
    double hp,r,damage,body,walk,rush,range,launch,stop,ux,uy,next,mass;
    int boss,elite,shoots,charge;
    Motion motion,castRandom;
    double summonAt,castUntil;
    bool pendingShot;
};
struct Object:Body{double value,expires;};
struct Hit{double when,damage;int id; int gun;};
struct Gun {double damage,reach,period,crit,mult,cd,tier,kind,raw;};
struct Spawn {double t,cx,cy,distance,hp,r,damage,speed,boss,elite,shoots,body,pursuit,walk,rush,range,baby;};
struct Params {
    double width,height,duration,wave,horde,speed,hp,maxhp,armor,dodge,leech,regen,pickup,luck,
           cash,bank,xp,level,xp_gain,cap,raw_hp,reach,trait,rd,pct,attack,melee,chance,burst,crit,blood,pierce;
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
    int stacks[12],bonus,banked;int procs,passive,swings;double dealt;int ng,ns,spawned,ne,nshot,np,nh,ticks,prev,status,err,bosskills,bosses,kills,income,crates,damageTaken;
    double immune,siphon,regen,elapsed,phys,left;
    Gun guns[12];
    Thrust thrusts[6];
    uint8_t species[N];
    const Profile &shape(int id) const { return PROFILES[species[id]]; }
    Spawn plan[N];
    Actor actors[N];int live[N];
    Object shots[N],loot[N];Hit pending[MAX_QUEUE];
    double throughScale;
    int beard,beardShots,throughHits,leechHP,drained;
    // Collision centre, fixed heading, distance left and local time within piece().
    struct Stone {double x,y,u,v,left,at; int gun,count,seen[5];};
    Motion bounceRng;
    int longBounces,stoneMisses;
    Stone stones[96]; int nstone,bounces,stoneHits;
    struct Medical {double x,y,next,arrival;};
    Medical turrets[64];int nturrets,medPower,medHP;
    Body moves[N];
    float frame[321][10],c[5];int nf;
    int indices[N];double dist[N];
    #include "buffs.inc"
    #include "ecology.inc"
    void drop(Actor &a){
            kills++;bosskills+=a.boss;if(fx.cyber)cyber_events++;
            const auto &prob=dropinfo[int(&a-actors)];
        if(np<N && (a.elite || a.boss || roll(prob[0]*fx.luck_pct))){
            int type=(a.elite||a.boss)?-3:roll(prob[1]*fx.luck_pct)?-2:-1;
            loot[np++]={{a.x,a.y,0,0},double(type),0};
        }
        const int k=species[int(&a-actors)];
        materials(a,k);
        if(!scripted&&k==M_spawner)birth(M_junkie,a.x,a.y);
        if(beard)corpseShots(a);
    }
    double healed,level_gain,xp_received;int picked;
    void heal(double amount){
        double old=p.hp;
        if(!fx.torture)p.hp=low(p.hp+amount,p.maxhp);
        healed+=high(0,p.hp-old);
    }
    #include "attacks.inc"
    void spawn(int id){
        auto &s=plan[id]; auto &a=actors[id];a={};
        a.x=clip(player.x+s.cx,16,p.width-16); a.y=clip(player.y+s.cy,16,p.height-16);
        if(length(a.x-player.x,a.y-player.y)<350){a.x=p.width-a.x;a.y=p.height-a.y;}
        double dx=player.x-a.x,dy=player.y-a.y,d=length(dx,dy); if(!d)d=1;
        initMotion(id);
        a.u=dx/d*a.walk; a.v=dy/d*a.walk;
        a.hp=s.hp;a.r=shape(id).attack.r;a.damage=s.damage;a.boss=int(s.boss);a.elite=int(s.elite);
        a.body=shape(id).body.r;
        a.castRandom.state=motionStream(motionSeed^0x46719ab3u,int(p.wave),id);
        a.summonAt=elapsed+(species[id]==M_slasher_egg?4.:1.);
        a.next=elapsed+ATTACKS[species[id]].initial/60.;a.shoots=ATTACKS[species[id]].count>0;a.stop=a.launch=-1;
        live[ne++]=id;
    }
    void prepare(){
        while(spawned<ns && plan[spawned].t<=elapsed){
            int i=spawned++;
            if(scripted||ne<ROSTER_LIMIT||plan[i].boss||plan[i].elite)spawn(i);
            else suppressed++;
        }
        if(!scripted)arrivals();
        for(int j=0;j<ne;j++)cast(live[j]);
        for(int j=0;j<np;j++){
            auto &o=loot[j];double dx=player.x-o.x,dy=player.y-o.y,d=length(dx,dy);
            if((p.pickup>0 && rounded(dx+ATTRACT_VOL.x,dy+ATTRACT_VOL.y,0,0,ITEM_VOL,p.pickup)) || o.expires>0){if(!d)d=1;o.u=dx/d*950;o.v=dy/d*950;}
            else o.u=o.v=0;
        }
    }
    #include "weapons.inc"
    void touch(double gross,Actor *source=nullptr){
        if(phys<immune||p.hp<=0)return;
        immune=phys+.45;
        if(damage.random()<low(.6,p.dodge+(prev?0:.01*fx.stationary_dodge))){
            if(fx.heal_on_dodge && roll(50))heal(fx.heal_on_dodge);
            if(source && fx.riposte)deal(*source,high(1,floor(.5+.01*fx.riposte*p.melee*(1+.01*p.pct))),true);
            return;
        }
        if(fx.hit_protection>0){fx.hit_protection--;cnt.protections++;return;}
        hurt++;
        double armor=p.armor+(prev?0:fx.stationary_armor);
        double net=gross*(1-armor/(15+fabs(armor)));
        double lost=low(p.hp,high(1,floor(net+damage.random())));
        damageTaken+=int(lost);p.hp-=lost;if(p.trait==10&&p.hp>0)explode();
    }
    void collect(int value){
        if(p.hp<=0)return;
        picked+=value;xp_received+=value*p.xp_gain;
        if(p.trait==7)lucky();income+=value;p.cash+=value;p.xp+=value*p.xp_gain;
        while(p.xp>=sq(p.level+4)){
            p.xp-=sq(p.level+4);p.level++;p.raw_hp+=p.trait==3?-1:1;
            if(p.trait==3){
                p.rd++;
                const int flat[]={3,4,5,8};const double coefficients[]={.5,.6,.7,.8};
                for(int i=0;i<ng;i++){
                    int tier=int(guns[i].tier);
                    guns[i].damage=high(1,floor(.5+(flat[tier]+int(coefficients[tier]*p.rd))*(1+p.pct/100)));
                }
            }
            p.maxhp=clip(p.raw_hp,1,p.cap);double before=healed;heal(1);level_gain+=healed-before;
        }
    }
    #include "motion.inc"
    // Visit cells in the same order as v1.1, including original cell addresses
    // for actors already moved by another pair.
    void separate(double h){
        int heads[512]={},tail[512],link[N],cell[N];
        double amount=low(1,60*h);
        for(int i=0;i<ne;i++){
            auto &a=actors[live[i]]; if(a.hp<=0)continue;
            Body &m=moves[i];
            const auto &ci=shape(live[i]).body;
            int cx=int(floor((m.x+ci.x)/80)),cy=int(floor((m.y+ci.y)/80));
            int key=cx*8192+cy;cell[i]=key;
            for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++){
                int q=key+8192*x+y;
                int hash=int((uint32_t(q)*2654435761U)>>23);
                for(int k=heads[hash];k;k=link[k-1]){
                    int j=k-1;if(cell[j]!=q)continue;
                    auto &other=actors[live[j]];auto &b=moves[j];
                    const auto &cj=shape(live[j]).body;
                    double dx=m.x+ci.x-b.x-cj.x,dy=m.y+ci.y-b.y-cj.y,r=ci.r+cj.r,d2=dx*dx+dy*dy;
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
    void piece(double h,double x,double y,double nx,double ny,double u,double v){
        fire(h);
        move(x-player.u/60,y-player.v/60,h);
        if(nstone)advanceStones(h);
        if(ng && guns[0].kind==6)advance_flints(h,nx-x,ny-y);
        for(int i=0;i<ne;i++){
            auto &a=actors[live[i]];
            if(a.hp>0&&contact(a.x-x,a.y-y,moves[i].x-a.x-nx+x,moves[i].y-a.y-ny+y,shape(live[i]).attack)){
                touch(a.damage,&a);
                if(species[live[i]]==M_pursuer){
                    a.motion.since=phys+h;resets++;
                    updateSpeed(live[i]);
                    double factor=a.walk/high(1e-9,length(moves[i].u,moves[i].v));
                    moves[i].u*=factor;moves[i].v*=factor;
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
                double dx=b.x-a.x-nx+x,dy=b.y-a.y-ny+y;
                if(group?loot_overlap(a.x-x,a.y-y,dx,dy):contact(a.x-x,a.y-y,dx,dy,SHOT_VOL)){
                    if(group)pickup(int(a.value));else touch(a.value);
                }else objects[kept++]={b,a.value,a.expires};
            }
            num=kept;
        }
        if(nz)hazards(h,x,y,nx,ny);
        player={nx,ny,u,v};phys+=h;if(elephant_events || cyber_events)passive_events();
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
        if(!configured){err=8;return;}
        if(action<0||action>=9||status){err=3;return;}
        prepare();if(err)return;
        double dt=low(STEP,low(left,p.duration-elapsed));
        double lag=low(dt,high(0,dt+STEP-dt-PHYS));
        double speed=p.trait==8?high(140,p.speed-4.5*floor(p.cash/30)):high(length(player.u,player.v),p.speed);
        double x=player.x,y=player.y;
        segment(lag,player.u,player.v,x,y);
        if(p.hp>0&&!err)segment(dt-lag,speed*dirs[2*action],speed*dirs[2*action+1],x,y);
        int keep=0;
        for(int j=0;j<ne;j++)if(actors[live[j]].hp>0)live[keep++]=live[j];
        ne=keep;keep=0;
        for(int j=0;j<nshot;j++)if(shots[j].expires>elapsed &&
            shots[j].x>=-20 && shots[j].y>=-20 && shots[j].x<=p.width+20 && shots[j].y<=p.height+20)
            shots[keep++]=shots[j];
        nshot=keep;prev=action;elapsed+=dt;left-=dt;ticks++;
        if(p.hp<=0){status=1;return;}
        if(ticks%24==0){
            if(fx.drain && p.hp>1){int lost=int(low(p.hp-1,fx.drain));p.hp-=lost;damageTaken+=lost;drained+=lost;}
            if(fx.torture){double h=p.hp;p.hp=low(p.maxhp,p.hp+fx.torture);healed+=p.hp-h;}
            if(p.trait==8&&action==0){int amt=int(low(25,floor(.03*p.cash)));p.cash+=amt;banked+=amt;}
        }
        double regen_stat=p.regen+fx.regen_step*floor(elapsed/5.);
        if(regen_stat>0){regen+=STEP*(regen_stat+1.25)/11.25;
            heal(floor(regen)*(1+(p.hp*2<p.maxhp?fx.potion:0)));regen-=floor(regen);}
        if(p.wave==20&&bosses&&bosskills>=bosses)status=3;
        else if(elapsed>=p.duration-1e-8||left<=1e-8)status=2;
        if(status)for(int j=0;j<np;j++)if(loot[j].value>0)p.bank+=loot[j].value;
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
                if(group==2){f[1]+=SHOT_VOL.x-PLAYER_VOL.x;f[2]+=SHOT_VOL.y-PLAYER_VOL.y;}
                f[5]=group==2?float(SHOT_VOL.r):float(ITEM_VOL.hx);f[6]=f[7]=f[9]=0;f[8]=.12f;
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
        if(p.trait==9||p.trait==8){
            double nearest2=1e10,shot2=1e10;bool ready=false;
            for(int j=0;j<ng;j++)if(guns[j].cd<=.035)ready=true;
            for(int j=1;j<nf;j++){
                auto o=frame[j];double d=sq(o[1]-frame[0][0])+sq(o[2]-frame[0][1]);
                if(o[0]==1)nearest2=low(nearest2,d);
                if(o[0]==2)shot2=low(shot2,d);
            }
            if(p.trait==9&&ready&&nearest2<=sq(p.reach)&&shot2>sq(77)&&(nearest2>sq(66)||immune>phys))action=0;
            if(p.trait==8&&nearest2>sq(310)&&shot2>sq(215)&&p.cash>=34&&p.cash<550&&p.wave<18)action=0;
        }
        record[0]=float(proposed);record[1]=float(action);record[2]=float(kills);record[3]=float(passive);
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
    if(i<0||i>=pool->n||ns>N||ng<0||(ng==0&&params->trait!=10)||ng>12||ns<0)return -1;
    auto &a=pool->lanes[i];memset(&a,0,sizeof a);a.p=*params;
    a.player={a.p.width/2,a.p.height/2,0,0};a.left=a.p.duration;
    a.damage.init(rng);a.drops.init(rng+625);a.ng=ng;a.ns=ns;
    memcpy(a.guns,g,ng*sizeof(Gun));if(ns)memcpy(a.plan,s,ns*sizeof(Spawn));
    for(int j=0;j<ns;j++)a.bosses+=int(s[j].boss);
    return 0;
}
API int set_shapes(Pool *pool,int i,const uint8_t *ids,int n,double pickup_pct){
    if(i<0||i>=pool->n)return 1;
    auto &l=pool->lanes[i];
    if(l.ns!=n||l.ng<0||l.ng>12||l.spawned||l.ticks)return 2;
    for(int j=0;j<l.ng;j++)if(l.guns[j].kind<1||l.guns[j].kind>6||(l.ng>6 && l.guns[j].kind!=5))return 3;
    for(int j=0;j<n;j++){
        if(ids[j]>=TYPES || fabs(l.plan[j].r-PROFILES[ids[j]].attack.r)>.001)return 4;
        l.species[j]=ids[j];
    }
    l.p.pickup=high(0,ATTRACT_VOL.r*(1+pickup_pct*.01));
    return 0;
}
API int set_motion(Pool *pool,int i,uint32_t seed,double enemySpeedPct,double hpPct){
    if(!pool||i<0||i>=pool->n||!isfinite(enemySpeedPct))return 1;
    auto &l=pool->lanes[i];
    if(l.ticks||l.spawned||l.configured)return 2;
    if(!isfinite(hpPct))return 3;
    l.lootRng.state=motionStream(seed^0xaf14788u,int(l.p.wave),0);
    for(int j=0;j<l.ng;j++)l.clockRng[j].state=motionStream(seed^0xf1a471u,int(l.p.wave),j);
    l.startStones(seed);
    l.hpPct=hpPct;
    for(int j=0;j<l.ns;j++)l.refreshStats(j,false);
    l.motionSeed=seed;l.speedScale=high(0,1+.01*enemySpeedPct);l.configured=true;return 0;
}
API int motion_counts(Pool *pool,int i,int *out){
    if(!pool||i<0||i>=pool->n||!out)return 1;
    const auto &l=pool->lanes[i];
    out[0]=l.spawned+l.children-l.suppressed;out[1]=l.casts;out[2]=l.charges;out[3]=l.resets;out[4]=l.bullets;out[5]=l.slashes;out[6]=l.pillars;return 0;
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
        a.player.x,a.player.y,a.player.u,a.player.v,double(a.ne),double(a.nshot),double(a.np),a.phys,double(a.procs),double(a.passive),a.dealt,double(a.swings),double(a.spawned+a.children-a.suppressed),double(a.bonus),double(a.banked)};
    memcpy(out,row,sizeof row);
}
