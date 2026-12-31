static const float *penalty;
static float prob[9],roll,stay_bias;
// Low-cost continuous Bull rollouts. All positions are world units, time in 1/24 s.
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stddef.h>

enum { HZ=24, STANDARD_EN=72, SH=40, MAT=96, OBS=4097, RISK=3912, F=28,
       INPUT=24+12*8+12*5+4*3 };
#ifdef STREAMER
enum { BRUISER_DASH=21, BRUISER_WIND=12, EN=120 };
enum { GUNS=INPUT+3+24+80, RESERVE=GUNS+1+6*4, COINS=RESERVE+2+60*8,
       EXTRA_SHAPES=COINS+28*3, EFFECTS=EXTRA_SHAPES+22*8, TOWERS=EFFECTS+3,
       HORDE=TOWERS+17, ROSTER=HORDE+1, BAG=ROSTER+1, PICKUP=BAG+1,
       STRIDE=PICKUP+2, METRICS=28 };
#else
enum { STRIDE=INPUT, METRICS=11, EN=STANDARD_EN };
#endif
static const float dx[9]={0,0,0,-1,1,-.70710678f,.70710678f,-.70710678f,.70710678f};
static const float dy[9]={0,-1,1,0,0,-.70710678f,-.70710678f,.70710678f,.70710678f};

typedef struct {float x,y,vx,vy,hp,r,damage,speed; int type,timer;
#ifdef STREAMER
    int elite;
    float charge_x,charge_y,slow;
    // Part of the actual victim, including when the compact roster moves it.
    float received;
    int targeting_until,uid;
    float old_x,old_y,push_x,push_y;
#endif
} Enemy;
#ifdef STREAMER
typedef struct {
    int kind,phase,age,dashed,since;
    float maxhp,slow,ax,ay,id0,id1;
} Elite;
typedef struct {float x,y,vx,vy,c,s,delay,duration,r;} Indicator;
typedef struct {float damage,period,remaining,bounces;} Gun;
typedef struct {
    float x,y,vx,vy,remaining,damage;
    int born,bounces,pierces,visited[10],n,turret;
} Bolt;
typedef struct {float x,y,hp;int uid;} Tree;
typedef struct {float x,y; int crate,pulled;} Food;
typedef struct {float dealt,kills,discount;int contact;} AttackSlice;
typedef struct {
    AttackSlice recent[3];
    int probes,closed[3],contact_ticks;
    float exposed_damage,exposed_kills;
} EscapeStats;
typedef struct {
    uint32_t rng,crit_rng;
    int uid,nb,nt,nf,xp_paid,level,crates,fruit,trees,shots,first_hits,impacts,misses,criticals;
    float xp,xp_factor,crit,luck,food_heal,tree_rate,lag_sum,damage_budget;
    float pickup_heal,crit_heal,double_drop,fruit_rate,pierce_scale;
    int fell_tree;
    int birth_slot,last_birth;
    float last_x,last_y,gun_x[6],gun_y[6];
    uint32_t gun_rng;
    int towers,gardens;
    float tower_x[8],tower_y[8],tower_damage;
    int tiers[6],volleys;
    Bolt bolts[64];
    Tree tree[16];
    Food food[64];
} Campaign;
#endif
typedef struct {float x,y,vx,vy,r;} Shot;
typedef struct {float x,y,value;
#ifdef STREAMER
    int kill; // Zero for pre-existing materials in the opening observation.
    int pulled;
#endif
} Coin;
typedef struct {
    float x,y,vx,vy,hp,maxhp,w,h,speed,armor,dodge,regen,blast,spawn,life,accum;
    float start_hp,healed,lost,kills,wallet,hits,radius,lag,damage_scale,enemy_scale;
    int wave,prev,immune,step,n,m,l,arrivals;
    uint32_t spawn_rng,combat_rng,action_rng;
#ifdef STREAMER
    float base_speed,cash,period,reach,cool,steal,next_heal,bounces,dealt;
    uint32_t healing_rng,material_rng;
    uint32_t warning_rng,effect_rng;
    float wx,wy,ux,uy;
    int warning,pending_warning;
    int still,income,edge,shot_hits;
    Elite elites[2];
    Gun gun[6];
    int guns;
    int n_indicators,tracked;
    float previous_x,previous_y;
    int campaign,bank,remaining_bosses,finished,horde,initial_tick;
    float damage_pct,attack_pct;
    float slow_on_hit;
    float attract,pickup_radius;
    uint32_t pickup_rng;
    int pierce;
    int healing_turrets,turret_clock;
    uint32_t turret_rng;
    float turret_x[8],turret_y[8];
    float loss_by_source[11]; // 8 ordinary classes, elite body, projectile, indicator
    float threat_damage,finished_damage;
    int generated,collected,moving_income,exposed_move,exposed_stop,exposure_until,overflow;
    int detailed,soldier;
    EscapeStats escape;
#endif
    Enemy enemies[EN];
    Shot shots[SH];
    Coin coins[MAT];
    float history[128];
#ifdef STREAMER
    Indicator indicators[64];
    Campaign detail;
#endif
} World;

static inline float sq(float x){return x*x;}
static inline float clip(float x,float lo,float hi){return fminf(hi,fmaxf(x,lo));}
static inline float unit(float x){return clip(x,0,1);}
static inline uint32_t mix(uint32_t n){
    n ^= n>>16; n *= 0x7feb352du; n ^= n>>15; n *= 0x846ca68bu; return n^(n>>16);
}
static inline float draw(uint32_t *s){
    *s += 0x9e3779b9u;
    return (mix(*s)>>8)*(1.f/16777216);
}
static inline float distance2(World *w,float x,float y){return sq(x-w->x)+sq(y-w->y);}
static inline float scale(float x,float y,float v){return v/sqrtf(fmaxf(1,sq(x)+sq(y)));}
static inline void aim(Enemy *e,World *w,float speed){
    float x=w->x-e->x,y=w->y-e->y,f=scale(x,y,speed);
    e->vx=x*f; e->vy=y*f;
}

// Classes 0..7 are baby, charger, slasher, spitter, bruiser, horned, chaser, fin.
static const float speeds[]={249,400,268,200,315,300,380,400};
static const float radii[]={16,25,31,22,27,27,16,16};
static const float hp0[]={21,27,280,20,136,213,13,39};
static const float dmg0[]={6,9,11,6,11,13,8,13};
#ifdef STREAMER
#include "streamer_sim.h"
#include "streamer_escape.h"
#ifndef STREAMER_EDGE
#define STREAMER_EDGE 60
#endif
#endif
static inline int capacity(const World *w){
#ifdef STREAMER
    if(crowded_horde(w))return EN;
#endif
    return STANDARD_EN;
}

static int calibrated=0, sightings[6], mismatches=0;
__declspec(dllexport) void calibration_mode(int mode){
    calibrated=mode;mismatches=0;
    for(int i=0;i<6;i++)sightings[i]=0;
}
__declspec(dllexport) int spawn_count(int i){return i>=0 && i<6?sightings[i]:mismatches;}
static inline void spawn(World *w,int initial,int slot){
    uint32_t *rng=&w->spawn_rng;
    float u=draw(rng),x=draw(rng)*w->w,y=draw(rng)*w->h;
    float variability=.92f+.16f*draw(rng), timer=draw(rng);
    int k=w->wave==7?(u<.69f?0:u<.87f?1:u<.91f?2:3):
          w->wave==8?(u<.46f?0:u<.85f?3:u<.96f?4:5):
                      (u<.76f?6:u<.87f?7:u<.98f?1:4);
    // Ranged actors remain in the distant roster longer than pursuers.
    if(initial && w->wave==8 && u<.83f)k=3;
    if(initial && w->wave==7 && u<.25f)k=3;
    if(w->n>=capacity(w))return;
#ifdef STREAMER
    // Draw within the arena, avoiding the old point masses along both walls.
    // A distant replacement lies outside the recorded 520-unit field.
    float d2=distance2(w,x,y);
    float radius=initial?520:340;
    if(d2>sq(760) && !crowded_horde(w)){
        float f=scale(x-w->x,y-w->y,760+.35f*(sqrtf(d2)-760));
        x=w->x+(x-w->x)*f;y=w->y+(y-w->y)*f;
    }else if(d2<sq(radius)){
        float a=x-w->x,b=y-w->y,f=scale(a,b,radius+90);
        if(w->x+a*f<0 || w->x+a*f>w->w)a=-a;
        if(w->y+b*f<0 || w->y+b*f>w->h)b=-b;
        x=w->x+a*f;y=w->y+b*f;
    }
    if(w->detailed){
        Campaign *d=&w->detail;
        // About a third of consecutive, same-class sightings with a short
        // release interval back-project to within 220 units of one another.
        if(d->last_birth && w->step-d->last_birth<=2 && draw(rng)<.33f){
            float near_x=clip(d->last_x+240*draw(rng)-120,20,w->w-20);
            float near_y=clip(d->last_y+240*draw(rng)-120,20,w->h-20);
            if(distance2(w,near_x,near_y)>sq(340)){x=near_x;y=near_y;}
        }
        d->last_birth=w->step;d->last_x=x;d->last_y=y;
    }
#else
    // Fill the unrecorded, more distant roster outside the local group.
    if(distance2(w,x,y)<sq(initial?510:340)){
        x=x<w->x?w->w-25:25;
        if(fabsf(x-w->x)<510)x=w->w-x;
    }
#endif
    Enemy *e=&w->enemies[w->n++];
    *e=(Enemy){x,y,0,0,hp0[k],radii[k],dmg0[k],speeds[k]*variability*w->enemy_scale,k,5+(int)(timer*(k==3?108:58))};
    if(w->wave==8 && (k==0||k==3)){e->hp=k==0?24:21; e->damage=7;}
    if(w->wave==9 && (k==1||k==4)){e->hp=k==1?34:151; e->damage=k==1?11:12;}
#ifdef STREAMER
    streamer_enemy(w,e,u,initial,slot);
    if(w->wave==10){
        int i=e->type==0?(e->r>19?4:0):e->type==6?1:e->type==1?2:e->type==4?3:5;
        const int hp[]={34,16,42,190,70}, dmg[]={10,10,14,15,16};
        if(i<5 && calibrated){e->hp=hp[i];e->damage=dmg[i];}
        sightings[i]++;
        if(i<5 && (e->hp!=hp[i] || e->damage!=dmg[i]))mismatches++;
    }
    if(w->detailed)e->uid=++w->detail.uid;
    if(e->type==3)e->timer=24+(int)(timer*108);
#endif
    aim(e,w,e->speed);
#ifdef STREAMER
    if(e->type==4 || is_junkie(w,e)){
        float angle=6.2831853f*draw(rng);
        e->vx=cosf(angle)*e->speed;e->vy=sinf(angle)*e->speed;
    }
    if(is_fly(w,e)){
        float a=atan2f(e->vy,e->vx)+1.5f*(draw(rng)-.5f);
        e->vx=cosf(a)*e->speed;e->vy=sinf(a)*e->speed;
        e->timer=0;
    }
#endif
    if(!initial)w->arrivals++;
}

#ifdef STREAMER
// One-second first sightings put the first Pursuers near 2 seconds.
// Schedule on the wave clock so a short rollout keeps the same phase.
static inline void wave11_arrivals(World *w){
    int tick=w->initial_tick+w->step;
    if(tick%HZ || tick<2*HZ || tick>=60*HZ || w->spawn<=0)return;
    int t=tick/HZ;
    if(t%5==2)wave11_group(w,PURSUER,2,.5f);
    if(t%10==4)spawn(w,0,PURSUER);
    if(t>=6 && t%3==0)wave11_group(w,CHARGER,2,.75f);
    if(t>=13 && t%10==3)wave11_group(w,FLY,3,.5f);
    if(t>=26 && t%3==2)wave11_group(w,SPITTER,2,.5f);
    if(t==4 || t==10 || t==15 || t==19 || t==22 || t>=24)
        wave11_group(w,BABY,3,.5f);
    // Three older hordes gained about 17 extra enemies by ten seconds,
    // then about four per second. Their precise mix is less certain.
    if(w->horde){
        if(t==2 || t==7)wave11_group(w,CHASER,5,0);
        if(t==3 || t==8)wave11_group(w,BABY,3,.5f);
        if(t>=11){
            wave11_group(w,CHASER,1,.5f);
            wave11_group(w,BABY,2,.5f);
        }
    }
}
#endif

static inline float reflect(float x,float bound,float *v){
    if(x<0){x=-x; *v=-*v;}
    if(x>bound){x=2*bound-x; *v=-*v;}
    return clip(x,0,bound);
}

static void reset(World *w,const float *r,uint32_t id,uint32_t seed,int randomize){
    memset(w,0,offsetof(World,enemies));
    uint32_t rng=mix(id^seed);
    w->action_rng=mix(rng+1); w->combat_rng=mix(rng+2); w->spawn_rng=mix(rng+3);
    w->wave=r[0]; w->w=r[1]; w->h=r[2]; w->x=r[3]; w->y=r[4];
    w->hp=r[5]; w->maxhp=r[6]; w->speed=r[7]; w->armor=r[8]; w->dodge=unit(r[9]*.01f);
    w->regen=r[10]; w->blast=r[11]; w->spawn=r[12]; w->prev=r[17];
    w->immune=(int)r[18]; w->life=r[19]; w->accum=draw(&rng);
    w->radius=220; w->lag=.4f; w->enemy_scale=1; w->damage_scale=w->wave==7?.83f:w->wave==8?.81f:.94f;
    float theta=0;
    if(randomize){
        // Odd multiplier permutes 24 bits. Exactly unique 4096 x 4096 player cells.
        uint32_t cell=(id*0x9e3779b9u+seed)&0xffffffu;
        w->x=24+((cell&4095)+.5f)*((w->w-48)/4096);
        w->y=36+((cell>>12)+.5f)*((w->h-48)/4096);
        theta=6.2831853f*draw(&rng);
        w->hp=1+floorf((w->maxhp-1)*draw(&rng));
        w->prev=(int)(draw(&rng)*9);
        w->spawn*=.86f+.28f*draw(&rng);
        w->radius=195+50*draw(&rng);
        w->lag=.15f+.6f*draw(&rng);
        w->enemy_scale=.92f+.16f*draw(&rng);
        w->damage_scale*=.9f+.2f*draw(&rng);
    }
#ifdef STREAMER
    w->base_speed=w->speed;w->cash=r[20];w->period=r[21];w->reach=r[22];w->cool=r[23];
    w->horde=r[HORDE]>0;
    w->initial_tick=(int)floorf((60-w->life)*HZ);
    w->bank=(int)fmaxf(0,r[BAG]);
    w->attract=unit(r[PICKUP]*.01f);
    // Effective attraction radius fitted to recorded five-second collections.
    w->pickup_radius=156*fmaxf(0,1+r[PICKUP+1]*.01f);
    w->pickup_rng=mix(rng+9);
    w->steal=unit(.01f*r[INPUT]);w->healing_rng=mix(rng+4);
    w->bounces=0;
    w->pending_warning=r[INPUT+2]>0; w->warning_rng=mix(rng+5);
    if(randomize){
        w->cool=w->period*draw(&rng);
        if(draw(&rng)<.3f){
            float add=floorf(350*draw(&rng));
            w->cash+=add;w->base_speed-=4.5f*floorf(add/30);w->blast*=1-floorf(add/15)*.007f;
        }
    }
    w->material_rng=mix(rng+6);
    w->effect_rng=mix(rng+7);
    w->slow_on_hit=clip(.01f*r[EFFECTS],0,.2f);
    w->pierce=(int)clip(r[EFFECTS+1],0,4);
    w->healing_turrets=(int)clip(r[EFFECTS+2],0,8);
    w->turret_rng=mix(rng+8);
    w->turret_clock=1+(int)(draw(&w->turret_rng)*60);
    if(w->healing_turrets){
        int count=(int)clip(r[TOWERS],0,8);
        int start=(int)(draw(&w->turret_rng)*count);
        for(int j=0;j<w->healing_turrets;j++){
            if(j<count){
                const float *p=r+TOWERS+1+2*((start+j)%count);
                w->turret_x[j]=clip(w->x+p[0]*cosf(theta)-p[1]*sinf(theta),0,w->w);
                w->turret_y[j]=clip(w->y+p[0]*sinf(theta)+p[1]*cosf(theta),0,w->h);
            }else{
                w->turret_x[j]=w->w*draw(&w->turret_rng);
                w->turret_y[j]=w->h*draw(&w->turret_rng);
            }
        }
    }
    w->guns=(int)clip(r[GUNS],0,6);
    for(int j=0;j<w->guns;j++){
        const float *g=r+GUNS+1+4*j;
        float period=fmaxf(1,g[1]);
        w->gun[j]=(Gun){g[0],period,randomize?period*draw(&rng):g[2],g[3]>0?g[3]:w->bounces};
    }
    w->damage_scale=1.f;
    w->previous_x=w->x;w->previous_y=w->y;
#endif
    w->start_hp=w->hp;
    w->vx=dx[w->prev]*w->speed; w->vy=dy[w->prev]*w->speed;
    const float *q=r+24;
    int actors=(int)r[13];
#ifdef STREAMER
    actors+=(int)clip(r[RESERVE],0,60);
#endif
    for(int i=0;i<actors;i++,q+=8){
#ifdef STREAMER
        if(i==(int)r[13])q=r+RESERVE+2;
#endif
        int k=(int)q[7];
#ifdef STREAMER
        // The original local encoder represented a fly as a basic alien.
        // Its measured hit and radius disambiguate archived snapshots.
        if((w->wave==11 || w->wave==13) && k==0 && q[5]==14)k=7;
        if((w->wave==14 || w->wave==15) && k==4 && q[5]==20)k=7;
#endif
        Enemy *e=&w->enemies[w->n++];
        float a=randomize?theta+.9f*(draw(&rng)-.5f):0,c=cosf(a),s=sinf(a);
        float z=randomize?.82f+.36f*draw(&rng):1;
        *e=(Enemy){w->x+z*(q[0]*c-q[1]*s),w->y+z*(q[0]*s+q[1]*c),
                   q[2]*c-q[3]*s,q[2]*s+q[3]*c,q[4],q[5],q[6],speeds[k]*w->enemy_scale,k,1+(int)(draw(&rng)*(k==3?108:58))};
        if(randomize){
            e->x=reflect(e->x,w->w,&e->vx); e->y=reflect(e->y,w->h,&e->vy);
        }
        if(sq(e->vx)+sq(e->vy)>sq(620))e->timer=-6;
#ifdef STREAMER
        if(k==2 && w->wave>=11){
            // Snapshot velocity includes recent impact recoil. A new
            // Pursuer starts at 150 and gains about 45 units/s each second.
            e->speed=clip(sqrtf(sq(e->vx)+sq(e->vy)),150,450)*w->enemy_scale;
        }
        if(is_fly(w,e)){
            e->timer=0;
            e->speed=345*w->enemy_scale;
        }
        if(is_junkie(w,e))e->speed=300*w->enemy_scale;
        if(is_tentacle(w,e))e->speed=175*w->enemy_scale;
        if((w->wave==14 || w->wave==15) && k==0 && e->r==34)e->speed=120*w->enemy_scale;
        if(w->wave==19){
            if(k==0 && e->r>21.5f)e->speed=150*w->enemy_scale;
            if(k==0 && e->r>19 && e->r<=20.5f)e->speed=400*w->enemy_scale;
        }
        if((k==4 || k==5) && e->timer<0){
            // Reconstruct the fraction of a committed dash already spent
            // from the projection along its measured heading. Median
            // distance in the observed wind-up was about 470 world units.
            float v=sqrtf(sq(e->vx)+sq(e->vy));
            float along=((w->x-e->x)*e->vx+(w->y-e->y)*e->vy)/v;
            e->timer=-(int)clip(roundf(BRUISER_DASH+(along-470)*HZ/v),1,BRUISER_DASH);
        }
        if((k==4 || k==5 || k==1) && sq(e->vx)+sq(e->vy)<sq(25)){
            e->timer=1+(int)(draw(&rng)*7);
            if(k!=1){
                float dt=(BRUISER_WIND-e->timer)/(float)HZ;
                float x=w->x-e->x-w->vx*dt,y=w->y-e->y-w->vy*dt;
                float f=scale(x,y,1000);
                e->charge_x=x*f;e->charge_y=y*f;
            }
        }
        for(int slot=0;slot<2;slot++){
            const float *b=r+195+slot*12;
            if((int)b[0]!=i+1 || b[1]<1 || b[1]>10)continue;
            e->elite=slot+1;
            w->tracked=1;
            w->elites[slot]=(Elite){b[1],b[3],b[4],b[8],b[9],b[2],b[5],
                                  b[6]*c-b[7]*s,b[6]*s+b[7]*c,b[10],b[11]};
        }
#endif
    }
#ifdef STREAMER
    // Old crowded recordings retained only the nearest twelve offsets.
    // Extend their estimated local density to the rest of the visible
    // roster. With locally uniform area, radius scales with sqrt(rank).
    if(crowded_horde(w) && w->n==12 && r[16]>12){
        float reach=0;
        for(int j=0;j<12;j++)
            reach=fmaxf(reach,distance2(w,w->enemies[j].x,w->enemies[j].y));
        while(w->n<r[16] && w->n<64){
            spawn(w,1,-1);
            Enemy *e=w->enemies+w->n-1;
            float d=distance2(w,e->x,e->y);
            if(reach>0 && d>reach*w->n/12){
                float f=sqrtf(reach*w->n/(12*d));
                e->x=w->x+f*(e->x-w->x);
                e->y=w->y+f*(e->y-w->y);
            }
        }
    }
#endif
    while(w->n<(int)r[16] && w->n<capacity(w))spawn(w,1,-1);
#ifdef STREAMER
    if(crowded_horde(w) && r[ROSTER]>w->n){
        // The bridge reports positions for only the nearest 64. Place
        // unobserved reinforcements beyond that sample's outer radius.
        float outer=sq(520);
        for(int j=0;j<w->n;j++)
            outer=fmaxf(outer,distance2(w,w->enemies[j].x,w->enemies[j].y));
        while(w->n<r[ROSTER] && w->n<EN){
            spawn(w,1,-1);
            Enemy *e=&w->enemies[w->n-1];
            float d=distance2(w,e->x,e->y);
            for(int j=0;d<outer && j<12;j++){
                float x=w->w*draw(&w->spawn_rng),y=w->h*draw(&w->spawn_rng);
                float next=distance2(w,x,y);
                if(next>d){d=next;e->x=x;e->y=y;}
            }
            aim(e,w,e->speed);
        }
    }
#endif
    float c=cosf(theta),s=sinf(theta);
#ifdef STREAMER
    for(int j=0;j<32;j++){
        const float *b=j<10?r+219+j*8:r+EXTRA_SHAPES+(j-10)*8;
        if(b[6]<=0)break;
        float a=b[4]+theta;
        w->indicators[w->n_indicators++]=(Indicator){w->x+b[0]*c-b[1]*s,w->y+b[0]*s+b[1]*c,
            b[2]*c-b[3]*s,b[2]*s+b[3]*c,cosf(a),sinf(a),b[5],b[6],b[7]};
    }
    if(w->n_indicators || w->tracked)w->pending_warning=0;
    for(int slot=0;slot<2;slot++){
        Elite *b=w->elites+slot;
        if(b->kind!=7 && b->kind!=5 && b->kind!=9 && b->kind!=10)continue;
        for(int j=0;j<w->n_indicators;j++){
            Indicator *p=w->indicators+j;
            if(!p->r)continue;
            b->since=(int)(HZ*clip(.55f-p->delay,0,.55f));
            break;
        }
    }
#endif
    q=r+24+12*8;
    for(int i=0;i<(int)r[14];i++,q+=5){
        Shot shot={w->x+c*q[0]-s*q[1],w->y+s*q[0]+c*q[1],c*q[2]-s*q[3],s*q[2]+c*q[3],q[4]};
        if(shot.x>=0&&shot.x<=w->w&&shot.y>=0&&shot.y<=w->h)w->shots[w->m++]=shot;
    }
    q=r+24+12*8+12*5;
    int coins=(int)r[15];
#ifdef STREAMER
    coins+=(int)clip(r[RESERVE+1],0,28);
#endif
    for(int i=0;i<coins;i++,q+=3){
#ifdef STREAMER
        if(i==(int)r[15])q=r+COINS;
#endif
        w->coins[w->l++]=(Coin){clip(w->x+c*q[0]-s*q[1],0,w->w),clip(w->y+s*q[0]+c*q[1],0,w->h),q[2]};
    }
}

static void blast(World *w){
    for(int i=w->n-1;i>=0;i--){
        Enemy *e=&w->enemies[i];
        if(distance2(w,e->x,e->y)>sq(w->radius+e->r))continue;
        e->hp-=w->blast;
        if(e->hp<=0){
            w->kills++;
            if(w->l<MAT)w->coins[w->l++]=(Coin){e->x,e->y,e->type==5?3:e->type==4||e->type==2?2:1};
            *e=w->enemies[--w->n];
        }else{
            aim(e,w,-440); e->timer=-12;
        }
    }
}

#ifdef BULL_ARENA
#include "blast.h"
#endif
static void advance_clock(World *w,int action,const int32_t *commands,int count){
    if(w->hp<=0)return;
#ifdef STREAMER
    if(w->finished)return;
#endif
    w->step++;
    if(w->immune>0)w->immune--;
#ifdef STREAMER
    float oldx=w->x,oldy=w->y;
#endif
    float vx=dx[action]*w->speed,vy=dy[action]*w->speed;
    if(commands){
        for(int j=0;j<count;j++){
            w->x=clip(w->x+dx[commands[j]]*w->speed/60,24,w->w-24);
            w->y=clip(w->y+dy[commands[j]]*w->speed/60,36,w->h-12);
        }
    }else{
        w->x=clip(w->x+((1-w->lag)*vx+w->lag*w->vx)/HZ,24,w->w-24);
        w->y=clip(w->y+((1-w->lag)*vy+w->lag*w->vy)/HZ,36,w->h-12);
    }
    w->prev=action; w->vx=vx; w->vy=vy;
#ifdef STREAMER
    int moving=w->x!=oldx || w->y!=oldy;
    float opening_wallet=w->wallet;
#ifdef BULL_ARENA
    w->radius=w->reach;
    campaign_objects(w);
    w->still=moving?0:w->still+1;
#else
    streamer_step(w,moving);
#endif
    if(w->finished)return;
    w->edge += w->x<STREAMER_EDGE || w->y<STREAMER_EDGE || w->x>w->w-STREAMER_EDGE || w->y>w->h-STREAMER_EDGE;
#endif
    w->accum+=w->regen/HZ;
    if(w->accum>=1){
        w->accum-=1;
        if(w->hp<w->maxhp){w->hp++;w->healed++;}
    }
#ifdef STREAMER
    if(w->detailed){
        int count=(int)clip(w->spawn,0,EN);
        if(w->spawn>count && draw(&w->spawn_rng)<w->spawn-count)count++;
        for(int j=0;j<count && w->n<capacity(w);j++)spawn(w,0,w->detail.birth_slot);
    }else if(w->wave==11)wave11_arrivals(w);
    else if(crowded_horde(w)){
        // A late horde can exceed one arrival per 24 Hz tick.
        float count=clip(w->spawn/HZ,0,EN);
        int n=(int)count;
        n+=draw(&w->spawn_rng)<count-n;
        for(int j=0;j<n && w->n<EN;j++)spawn(w,0,-1);
    }
    else
#endif
    if(draw(&w->spawn_rng)<w->spawn/HZ)spawn(w,0,-1);
    float hit=0;
#ifdef STREAMER
    int source=0;
#endif
    for(int i=0;i<w->n;i++){
        Enemy *e=&w->enemies[i];
        float d=distance2(w,e->x,e->y);
        int k=e->type;
#ifdef STREAMER
        if(w->detailed){e->old_x=e->x;e->old_y=e->y;}
        if(e->elite){
            elite_motion(w,e,&w->elites[e->elite-1]);
        }else if(w->wave==19 && k==0 && e->r>21.5f){
            strengthen_enemy(w,e);
            if((w->step+i)%6==0)aim(e,w,e->speed);
        }else if(is_tentacle(w,e)){
            tentacle_strike(w,e,d);
        }else if(is_junkie(w,e)){
            // Junkies cross the map with little correlation to the
            // player's direction. The other class-7 actors chase.
            if(e->x<20 || e->x>w->w-20)e->vx=copysignf(fabsf(e->vx),w->w*.5f-e->x);
            if(e->y<20 || e->y>w->h-20)e->vy=copysignf(fabsf(e->vy),w->h*.5f-e->y);
        }else if(is_fly(w,e)){
            // Most successive fly sightings share a heading even when
            // Streamer turns. Keep it until a wall or a near stop.
            if(e->timer>0)e->timer--;
            if(e->x<16 || e->x>w->w-16 || e->y<16 || e->y>w->h-16 ||
               sq(e->vx)+sq(e->vy)<sq(25))aim(e,w,e->speed);
        }else
#endif
        if(e->timer<0){
            if(++e->timer==0){e->timer=65; aim(e,w,e->speed);}
        }else if(k==3){
            if(--e->timer<=0 && d<sq(640)){
                if(w->m<SH){
                    float x=w->x-e->x,y=w->y-e->y;
#ifdef STREAMER
                    // A projectile follows the line chosen during wind-up.
                    if(e->charge_x || e->charge_y){
                        x=e->charge_x;y=e->charge_y;
                        e->charge_x=e->charge_y=0;
                    }
#endif
                    float f=scale(x,y,600);
                    w->shots[w->m++]=(Shot){e->x,e->y,x*f,y*f,17};
#ifdef STREAMER
                    e->targeting_until=w->step+HZ;
#endif
                }
                e->timer=114;
            }
#ifdef STREAMER
            if(e->timer<=12 && d<sq(640)){
                if(!e->charge_x && !e->charge_y){
                    e->charge_x=w->x-e->x;e->charge_y=w->y-e->y;
                }
                e->vx=e->vy=0;
            }else
#endif
            if((w->step+i)%4==0)aim(e,w,d>sq(560)?e->speed:d<sq(350)?-e->speed:0);
#ifdef STREAMER
        }else if(k==2 && w->wave==7){
            // Slasher casts a delayed, stationary swipe. It stays around
            // three hundred units from its target instead of body-dashing.
            if((w->step+i)%3==0)aim(e,w,d>sq(330)?e->speed:d<sq(270)?-e->speed:0);
            if(--e->timer<=0 && d<sq(490) && w->n_indicators<indicator_limit(w)){
                float a=6.2831853f*draw(&w->warning_rng);
                float theta=6.2831853f*draw(&w->warning_rng);
                w->indicators[w->n_indicators++]=(Indicator){
                    w->x+55*cosf(a),w->y+55*sinf(a),0,0,cosf(theta),sinf(theta),.50f,.12f,0};
                e->timer=48;
            }
        }else if(k==2 && w->wave>=11){
            e->speed=fminf(450*w->enemy_scale,e->speed+45.f/HZ*w->enemy_scale);
            aim(e,w,e->speed);
#endif
        }else if(k==1||k==2||k==4||k==5){
#ifdef STREAMER
            float cutoff=k==1?340:560;
            int wind=k==1?12:k==2?10:BRUISER_WIND;
            if(e->timer>wind || d>sq(cutoff)){
                if(e->timer>wind)e->timer--;
                if(k==4){
                    // Bruisers often travel across the player's path between
                    // dashes. Retain the measured heading during this leg.
                    if(e->x<25 || e->x>w->w-25)e->vx=copysignf(fabsf(e->vx),w->w*.5f-e->x);
                    if(e->y<25 || e->y>w->h-25)e->vy=copysignf(fabsf(e->vy),w->h*.5f-e->y);
                    if(sq(e->vx)+sq(e->vy)<sq(25))aim(e,w,e->speed);
                }else if((w->step+i)%3==0)aim(e,w,e->speed);
#else
            if(e->timer>7||d>sq(620)){
                if(e->timer>7)e->timer--;
                if((w->step+i)%3==0)aim(e,w,e->speed);
#endif
            }else{
#ifdef STREAMER
                // Lock direction during the telegraph. Re-aiming at release
                // erases any lateral dodge during the wind-up.
                if(e->charge_x==0 && e->charge_y==0){
                    aim(e,w,(k==2?680:k==1?900:1000)-e->slow);
                    e->charge_x=e->vx;e->charge_y=e->vy;
                }
                if(--e->timer<=0){
                    e->vx=e->charge_x;e->vy=e->charge_y;
                    e->charge_x=e->charge_y=0;
                    e->timer=(k==4||k==5)?-BRUISER_DASH:-10;
                }else{e->vx=0;e->vy=0;}
#else
                if(--e->timer<=0){
                    aim(e,w,k==2?680:950);
                    e->timer=-10;
                }else{e->vx=0;e->vy=0;}
#endif
            }
        }else if((w->step+i)%6==0)aim(e,w,e->speed);
        e->x=clip(e->x+e->vx/HZ,0,w->w); e->y=clip(e->y+e->vy/HZ,0,w->h);
        float separation=distance2(w,e->x,e->y);
#ifdef STREAMER
        if(w->detailed)separation=swept_distance(e->old_x-oldx,e->old_y-oldy,e->x-w->x,e->y-w->y);
        // The enemy targets the player. Track near contact even when the
        // immunity timer or a dodge prevents an actual HP loss.
        if(separation<sq(21+e->r+35)){
            w->exposure_until=w->step+HZ/4;
            e->targeting_until=w->step+HZ/2;
        }
#endif
        if(separation<sq(21+e->r) && !hit){
            hit=e->damage;
#ifdef STREAMER
            source=e->elite?8:k;
#endif
        }
    }
#ifdef STREAMER
    // Existing shots entered with the snapshot. Generate subsequent shots
    // at their sources, including the enemies in the distant roster.
    if(w->detailed){
        fly_bolts(w);
        if(w->finished)return;
    }
    // Keep a separate record of hits so the offline reward can swap penalties.
    int projectile_hit=0;
    if((w->n_indicators?indicator_step(w):(!w->tracked && (w->pending_warning||w->warning) && streamer_warning(w))) && !hit){
        hit=w->wave==20?32:w->wave+5; projectile_hit=1;source=10;
    }
    w->previous_x=w->x;w->previous_y=w->y;
#endif
    for(int i=w->m-1;i>=0;i--){
        Shot *b=&w->shots[i]; b->x+=b->vx/HZ; b->y+=b->vy/HZ;
        float separation=distance2(w,b->x,b->y);
#ifdef STREAMER
        if(w->detailed)separation=swept_distance(b->x-b->vx/HZ-oldx,b->y-b->vy/HZ-oldy,b->x-w->x,b->y-w->y);
#endif
        int contact=separation<sq(b->r+21);
#ifdef STREAMER
        if(separation<sq(b->r+21+35))w->exposure_until=w->step+HZ/4;
        if(contact && !hit){hit=w->wave+4;projectile_hit=1;source=9;}
#else
        if(contact && !hit)hit=w->wave==8?9:7;
#endif
        if(contact||b->x<0||b->x>w->w||b->y<0||b->y>w->h)*b=w->shots[--w->m];
    }
#ifdef STREAMER
    if(hit){
        w->exposure_until=w->step+HZ/4;
        w->escape.contact_ticks++;
    }
#endif
    if(hit && !w->immune){
#ifdef STREAMER
        w->immune=10;
#else
        w->immune=6;
#endif
        if(draw(&w->combat_rng)>=w->dodge){
            float loss=hit*w->damage_scale*(1-w->armor/(15+fabsf(w->armor)));
            loss=fmaxf(1,floorf(loss+draw(&w->combat_rng)));
#ifdef STREAMER
            w->loss_by_source[source]+=fminf(w->hp,loss);
#endif
            w->hits++; w->lost+=fminf(w->hp,loss); w->hp=fmaxf(0,w->hp-loss);
#ifdef STREAMER
            w->shot_hits+=projectile_hit;
#ifdef BULL_ARENA
            bull_burst(w);
#endif
#else
            blast(w);
#endif
        }
    }
    float pickup=170;
#ifdef STREAMER
    pickup=w->hp>0?w->pickup_radius:0;
#endif
    for(int i=w->l-1;i>=0;i--){
        Coin *p=&w->coins[i];
#ifdef STREAMER
        if(w->detailed){
            if(w->hp>0 && pull(w,&p->x,&p->y,&p->pulled)){
                if(p->kill)w->collected+=(int)p->value;
                w->wallet+=p->value;
                *p=w->coins[--w->l];
            }
            continue;
        }
#endif
        if(distance2(w,p->x,p->y)<sq(pickup)){
#ifdef STREAMER
            if(p->kill)w->collected+=(int)p->value;
#endif
            w->wallet+=p->value; *p=w->coins[--w->l];
        }
    }
#ifdef STREAMER
    int paid=(int)(w->wallet-opening_wallet);
    if(w->detailed && w->hp>0){
        int picked=w->collected-w->detail.xp_paid;
        gain_xp(w,picked);
        if(w->detail.pickup_heal>0){
            for(int j=0;j<picked && w->hp<w->maxhp;j++){
                if(draw(&w->healing_rng)<w->detail.pickup_heal){w->hp++;w->healed++;}
            }
        }
        w->detail.xp_paid=w->collected;
        pick_food(w);
    }
    if(moving)w->moving_income+=paid;
    if(w->exposure_until>=w->step){
        if(moving)w->exposed_move+=paid;
        else w->exposed_stop+=paid;
    }
#endif
}

static inline void advance(World *w,int action){
#ifdef STREAMER
    if(w->wave>=11 && w->hp>0 && !w->finished){
        if(!w->escape.probes || w->step%ESCAPE_INTERVAL==0)forecast_exits(w);
        float dealt=w->dealt,kills=w->kills;
        int contacts=w->escape.contact_ticks;
        advance_clock(w,action,NULL,0);
        attribute_escape(w,w->dealt-dealt,w->kills-kills,w->escape.contact_ticks!=contacts);
        return;
    }
#endif
    advance_clock(w,action,NULL,0);
}

// Compact observation columns match V4 raw feature indices used by the trained head.
typedef struct {int n,idx[EN];} Reachable;
static inline void compact(World *w,float *f,int *first,int *second,int *bullet,Reachable *near){
    float d1=1e20f,d2=1e20f,db=1e20f,dc=1e20f;
    int i1=-1,i2=-1,ib=-1,ic=-1;
    near->n=0;
    for(int i=0;i<w->n;i++){
        Enemy *e=&w->enemies[i]; float d=distance2(w,e->x,e->y);
#ifdef STREAMER
        // The triangle inequality excludes only paths that cannot reach
        // the combined radius in the bridge's 0.8 s prediction horizon.
        float reach=e->r+36+.8f*(w->speed+sqrtf(sq(e->vx)+sq(e->vy)));
        if(d<=sq(reach))near->idx[near->n++]=i;
#endif
        if(d<d1){d2=d1;i2=i1;d1=d;i1=i;}else if(d<d2){d2=d;i2=i;}
    }
    for(int i=0;i<w->m;i++){
        Shot *b=&w->shots[i]; float d=distance2(w,b->x,b->y);
        if(d<db){db=d;ib=i;}
    }
    for(int i=0;i<w->l;i++){
        Coin *c=&w->coins[i]; float d=distance2(w,c->x,c->y);
        if(d<dc){dc=d;ic=i;}
    }
    *first=i1; *second=i2; *bullet=ib;
    memset(f,0,F*sizeof(float));
    f[0]=2*w->x/w->w-1; f[1]=2*w->y/w->h-1;
    f[2]=w->vx*.001f; f[3]=w->vy*.001f; f[4]=w->hp/w->maxhp; f[5+w->prev]=1;
    for(int k=0;k<2;k++){
        int i=k?i2:i1;
        if(i<0)break;
        Enemy *e=&w->enemies[i]; float *a=f+14+4*k;
        a[0]=(e->x-w->x)/w->w; a[1]=(e->y-w->y)/w->h; a[2]=e->vx*.001f; a[3]=e->vy*.001f;
    }
    if(ib>=0){
        Shot *b=&w->shots[ib];
        f[22]=(b->x-w->x)/w->w; f[23]=(b->y-w->y)/w->h; f[24]=b->vx*.001f; f[25]=b->vy*.001f;
    }
#ifdef STREAMER
    // Use the nearest warning's existing position channels in this compact
    // approximation instead of the second enemy's velocity.
    f[20]=w->warning?(w->wx-w->x)/w->w:0;
    f[21]=w->warning?(w->wy-w->y)/w->h:0;
#endif
    if(ic>=0){
        Coin *p=&w->coins[ic]; f[26]=(p->x-w->x)/w->w; f[27]=(p->y-w->y)/w->h;
    }
}

static inline float danger(float x,float y,float vx,float vy,float r){
    float t=unit(-(x*vx+y*vy)/(fmaxf(1,sq(vx)+sq(vy))*.8f))*.8f;
    float d2=sq(x+t*vx)+sq(y+t*vy);
    return d2<r*r ? 1-sqrtf(d2)/r:0;
}
static inline float wall(World *w,float vx,float vy){
    float x=w->x+vx*.5f,y=w->y+vy*.5f;
    return unit(1-fminf(fminf(x,w->w-x),fminf(y,w->h-y))/80);
}
static inline float enemy_risk(World *w,Enemy *e,float vx,float vy){
    return danger(e->x-w->x,e->y-w->y,e->vx-vx,e->vy-vy,e->r+36)*(.25f+.25f*e->damage/w->maxhp);
}
#ifdef STREAMER
// Inside the 15-unit safety margin, score a held command over a quarter
// second. Only the first tick blends in the previous command. The rest
// assume constant speed. Keep this read-only and consume no random draws.
static inline float close_shot_risk(const World *w,const Shot *b,float vx,float vy){
    const float contact=b->r+21;
    float px=w->x,py=w->y,bx=b->x,by=b->y;
    float closest=sq(contact+15);
    for(int i=0;i<HZ/4;i++){
        float x=bx-px,y=by-py;
        float ux=i?vx:(1-w->lag)*vx+w->lag*w->vx;
        float uy=i?vy:(1-w->lag)*vy+w->lag*w->vy;
        px=clip(px+ux/HZ,24,w->w-24);
        py=clip(py+uy/HZ,36,w->h-12);
        bx+=b->vx/HZ;by+=b->vy/HZ;
        float d2=w->detailed?swept_distance(x,y,bx-px,by-py):sq(bx-px)+sq(by-py);
        // A first-tick impact keeps the existing maximum. Later impacts
        // are less urgent but always cost more than a near miss.
        if(d2<sq(contact))return .25f*(1-i/(float)(HZ/2));
        closest=fminf(closest,d2);
        if(bx<0 || bx>w->w || by<0 || by>w->h)break;
    }
    return .125f*unit((contact+15-sqrtf(closest))/15);
}
#endif

static inline float shot_risk(World *w,Shot *b,float vx,float vy){
#ifdef STREAMER
    // Match the bridge's quarter-second horizons for straight projectiles.
    float x=b->x-w->x,y=b->y-w->y,r=b->r+36;
    if(sq(x)+sq(y)<sq(r))return close_shot_risk(w,b,vx,vy);
    float u=b->vx-vx,v=b->vy-vy;
    float t=unit(-(x*u+y*v)/fmaxf(1,sq(u)+sq(v)));
    float d2=sq(x+t*u)+sq(y+t*v);
    return d2<sq(r)?.25f*(1-sqrtf(d2)/r)*(1-.1375f*ceilf(4*t)):0;
#else
    return danger(b->x-w->x,b->y-w->y,b->vx-vx,b->vy-vy,b->r+32)*.5f;
#endif
}

#ifdef STREAMER
static inline float contact_channel(World *w,Reachable *near,float vx,float vy){
    float contacts=0;
    for(int j=0;j<near->n;j++)contacts+=enemy_risk(w,&w->enemies[near->idx[j]],vx,vy);
    return unit(contacts);
}

// Numerical diagnostic for comparison with the full observation builder.
__declspec(dllexport) void contact_projection(World *worlds,int n,float *out){
    for(int i=0;i<n;i++){
        World *w=worlds+i;
        Reachable near;int i1,i2,ib;float f[F];
        compact(w,f,&i1,&i2,&ib,&near);
        for(int a=0;a<9;a++)out[i*9+a]=w->hp>0?
            contact_channel(w,&near,dx[a]*w->speed,dy[a]*w->speed):0;
    }
}
#endif

// Bias, 28 observation weights, 3 path weights, then 3 optional campaign features.
static inline int sample_action(World *w,const float *weights){
    float f[F],z[9],top=-1e30f;
    Reachable near;
    int i1,i2,ib; compact(w,f,&i1,&i2,&ib,&near);
    for(int a=0;a<9;a++){
#ifdef STREAMER
        const float *p=weights+(w->detailed?35:32)*a;
#else
        const float *p=weights+32*a;
#endif
        float v=p[0];
        for(int i=0;i<F;i++)v+=p[1+i]*f[i];
        float vx=dx[a]*w->speed,vy=dy[a]*w->speed;
#ifdef STREAMER
        if(w->detailed){
            // The saved policy already sees these at observation 5, 6, 7.
            v+=p[32]*unit(1-w->step/(HZ*w->life))+p[33]*w->wave/20.f+
               p[34]*unit((w->cash+w->wallet)/500.f);
        }
        float incoming=0;
        for(int b=0;b<w->m;b++)incoming+=shot_risk(w,&w->shots[b],vx,vy);
        v+=p[29]*unit(incoming);
        v+=p[30]*contact_channel(w,&near,vx,vy);
#else
        if(ib>=0)v+=p[29]*shot_risk(w,&w->shots[ib],vx,vy);
        if(i1>=0)v+=p[30]*enemy_risk(w,&w->enemies[i1],vx,vy);
        if(i2>=0)v+=p[30]*enemy_risk(w,&w->enemies[i2],vx,vy);
#endif
        v+=p[31]*wall(w,vx,vy);
        if(penalty)v-=penalty[a]; if(!a)v+=stay_bias; z[a]=v; top=fmaxf(top,v);
    }
    float sum=0;
    for(int a=0;a<9;a++){sum+=expf(z[a]-top);z[a]=sum;}
    for(int k=0;k<9;k++)prob[k]=(z[k]-(k?z[k-1]:0))/sum;roll=draw(&w->action_rng);float u=sum*roll;
    for(int a=0;a<8;a++)if(z[a]>u)return a;
    return 8;
}

static void measure(World *w,int ticks,float *out){
    float alive=w->hp>0, duration=(float)w->step/ticks;
    float universal=alive+.4f*duration+1.8f*(w->hp-w->start_hp)/w->maxhp;
    float character=(.75f*w->wallet+.25f*w->kills)/(ticks*(w->wave==9?8.f:w->wave==7?4.f:2.5f)/HZ);
    float values[METRICS]={.50f*universal+.40f*character,alive,w->hp,w->lost,w->healed,w->hits,
                           w->kills,w->wallet,w->step/(float)HZ,w->arrivals,w->start_hp};
#ifdef STREAMER
    values[9]=w->income;
    values[5]=w->shot_hits;
    // Streamer recomputes reward at each swap. Expose the boundary
    // fraction in its place and stationary income in place of arrivals.
    values[0]=(float)w->edge/fmaxf(w->step,1);
    // Fraction of the moving single-target damage budget actually delivered.
    // Bounces can exceed one. A death cannot shorten the denominator.
    float shots=fmaxf(1.f,ticks/fmaxf(.001f,w->period));
    float budget=fmaxf(1.f,w->blast*shots);
    if(w->detailed)budget=fmaxf(1.f,w->detail.damage_budget);
    values[11]=w->dealt/budget;
    values[12]=w->threat_damage/budget;
    values[13]=w->finished_damage/budget;
    values[14]=w->generated;
    values[15]=w->collected;
    values[16]=w->moving_income;
    values[17]=w->exposed_move;
    values[18]=w->exposed_stop;
    values[19]=w->bank+w->overflow;
    for(int j=0;j<w->l;j++)values[19]+=w->coins[j].value;
    values[20]=w->hits;
    values[21]=w->escape.contact_ticks;
    values[22]=w->escape.probes;
    for(int j=0;j<3;j++)values[23+j]=w->escape.closed[j];
    values[26]=fminf(w->kills,w->escape.exposed_kills);
    values[27]=fminf(w->dealt,w->escape.exposed_damage)/budget;
#endif
    memcpy(out,values,sizeof(values));
}

// Train on independent continuous starts. Separate RNG streams for spawns, combat and actions.
__declspec(dllexport) void rollout(const float *rows,int n,uint32_t start,int count,uint32_t seed,int ticks,
             const float *weights,double *result,uint32_t *cells){
    World w;
    double sums[METRICS]={0};
    for(int j=0;j<count;j++){
        uint32_t id=start+j;
        reset(&w,rows+STRIDE*(mix(seed+id)%n),id,seed,1);
        uint32_t ix=(uint32_t)((w.x-24)*4096/(w.w-48)),iy=(uint32_t)((w.y-36)*4096/(w.h-48));
        cells[j]=ix+4096*iy;
        while(w.step<ticks && w.hp>0)advance(&w,sample_action(&w,weights));
        float vals[METRICS];measure(&w,ticks,vals);
        for(int k=0;k<METRICS;k++)sums[k]+=vals[k];
    }
    for(int k=0;k<METRICS;k++)result[k]=sums[k]/count;
}

// Batched interface for closed-loop inference and replay of logged inputs.
size_t world_size(void){return sizeof(World);}
size_t row_floats(void){return STRIDE;}
int metric_count(void){return METRICS;}
__declspec(dllexport) void initialize(World *worlds,const float *rows,int n,uint32_t seed,int augment){
    for(int i=0;i<n;i++){
        reset(&worlds[i],rows+i*STRIDE,i,seed,augment);
        memset(worlds[i].history,0,sizeof(worlds[i].history));
    }
}
__declspec(dllexport) void step_batch(World *worlds,int n,const int32_t *actions){
    for(int i=0;i<n;i++){
        World *w=worlds+i;
        float x=w->x,y=w->y,hp=w->hp;
        advance(w,actions[i]);
        memmove(w->history,w->history+16,112*sizeof(float));
        float *f=w->history+112;
        memset(f,0,16*sizeof(float)); f[actions[i]]=1;
        f[9]=(w->x-x)/100; f[10]=(w->y-y)/100;
        f[11]=sqrtf(sq(f[9])+sq(f[10])); f[12]=clip(10*(w->hp-hp)/w->maxhp,-1,1);
    }
}
__declspec(dllexport) void results(World *worlds,int n,int ticks,float *out){
    for(int i=0;i<n;i++)measure(worlds+i,ticks,out+i*METRICS);
}

#ifdef STREAMER
int elite_kinds(void){return (int)(sizeof(elite_speed)/sizeof(elite_speed[0]))-1;}

// Recorded control replay only. Apply every 60 Hz movement command,
// keeping the normal 24 Hz encounter clock and combat randomness.
__declspec(dllexport) void replay_commands(World *worlds,int n,const int32_t *commands,int ticks){
    for(int i=0;i<n;i++){
        const int32_t *a=commands+i*(ticks*60/HZ);
        for(int j=0;j<ticks;j++){
            int start=j*60/HZ,end=(j+1)*60/HZ;
            advance_clock(worlds+i,a[end-1],a+start,end-start);
        }
    }
}

__declspec(dllexport) void damage_sources(const World *worlds,int n,float *out){
    for(int i=0;i<n;i++)memcpy(out+11*i,worlds[i].loss_by_source,11*sizeof(float));
}

// The prior-wave bag is not on the ground. Count only loose material
// value for the conservation check in offline movement replays.
__declspec(dllexport) void loose_materials(const World *worlds,int n,float *out){
    for(int i=0;i<n;i++){
        float value=0;
        for(int j=0;j<worlds[i].l;j++)value+=worlds[i].coins[j].value;
        out[i]=value;
    }
}

__declspec(dllexport) void roster_counts(const World *worlds,int n,float *out){
    for(int i=0;i<n;i++){
        out[2*i]=worlds[i].n;
        out[2*i+1]=worlds[i].arrivals;
    }
}

// These helpers are used exclusively for full-wave evaluations. Short
// snapshots can estimate the opening bag but have no priced checkout history.
__declspec(dllexport) void campaign_start(World *worlds,int n,const float *options){
    for(int i=0;i<n;i++,options+=3){
        World *w=worlds+i;
        w->campaign=1;
        w->bank=(int)fmaxf(0,options[0]);
        w->damage_pct=options[1];
        w->attack_pct=options[2];
    }
}
__declspec(dllexport) void campaign_rate(World *worlds,int n,const float *rates){
    for(int i=0;i<n;i++)worlds[i].spawn=rates[i];
}
__declspec(dllexport) void campaign_encounter(World *worlds,int n,const World *entries){
    for(int i=0;i<n;i++){
        World *w=worlds+i;
        const World *source=entries+i;
        if(w->hp<=0 || w->tracked || !w->campaign)continue;
        for(int j=0;j<source->n && w->n<capacity(w);j++){
            const Enemy *e=source->enemies+j;
            if(!e->elite)continue;
            w->enemies[w->n++]=*e;
            if(w->detailed)w->enemies[w->n-1].uid=++w->detail.uid;
            w->elites[e->elite-1]=source->elites[e->elite-1];
            w->remaining_bosses++;
            w->tracked=1;
        }
    }
}
__declspec(dllexport) void campaign_result(const World *worlds,int n,float *out){
    for(int i=0;i<n;i++,out+=4){
        const World *w=worlds+i;
        out[0]=w->bank+w->overflow;out[1]=w->remaining_bosses;out[2]=0;out[3]=w->finished;
        for(int j=0;j<w->l;j++)out[0]+=w->coins[j].value;
        for(int j=0;j<w->n;j++)if(w->enemies[j].elite)out[2]+=w->enemies[j].hp;
    }
}

// Keep the original snapshot and frozen-route ABIs intact. Each active
// campaign gets 16 attributes plus an expected count and class slot per tick.
__declspec(dllexport) void campaign_train(World *worlds,int n,const World *entries,const float *attributes,
                    const float *arrivals,const float *weights,int ticks,float *out){
    for(int i=0;i<n;i++,attributes+=16,arrivals+=2*ticks,out+=14){
        World *w=worlds+i;
        Campaign *d=&w->detail;
        memset(out,0,14*sizeof(float));
        if(w->hp<=0 || !w->campaign || ticks<=0 || ticks>90*HZ)continue;
        w->detailed=1;
        memset(d,0,sizeof(*d));
        d->rng=mix(w->spawn_rng+13);
        d->crit_rng=mix(w->combat_rng+14);
        d->gun_rng=mix(w->combat_rng+15);
        d->level=(int)attributes[0];d->xp=attributes[1];
        d->xp_factor=fmaxf(0,1+.01f*attributes[2]);
        d->crit=unit(.01f+.01f*attributes[3]);
        d->luck=clip(1+.01f*attributes[4],.1f,4);
        d->food_heal=fmaxf(0,3+attributes[5]);
        d->tree_rate=(2+fmaxf(0,attributes[6]))/60;
        d->towers=(int)clip(attributes[7],0,8);
        d->tower_damage=fmaxf(1,10+.8f*attributes[8]);
        d->gardens=(int)clip(attributes[9],0,8);
        d->fell_tree=attributes[10]>0;
        d->pickup_heal=unit(.01f*attributes[11]);
        d->crit_heal=unit(.01f*attributes[12]);
        d->double_drop=unit(.01f*attributes[13]);
        d->fruit_rate=unit(.008f*d->luck+.01f*attributes[14]);
        d->pierce_scale=clip(1+.01f*attributes[15],.1f,1);
        for(int j=0;j<d->towers;j++){
            d->tower_x[j]=w->w*draw(&w->turret_rng);
            d->tower_y[j]=w->h*draw(&w->turret_rng);
        }
        for(int j=0;j<w->n;j++)w->enemies[j].uid=++d->uid;
        // Moving damage available at wave start. Never reduce this budget
        // for misses, idle weapon time, or a premature end to the wave.
        for(int j=0;j<w->guns;j++){
            Gun *g=w->gun+j;
            // Distinct mounts keep identical guns from sharing an origin
            // and a single target acquisition time.
            float angle=6.2831853f*j/w->guns;
            d->gun_x[j]=50*cosf(angle);
            d->gun_y[j]=50*sinf(angle);
            g->remaining=g->period*(.55f+.35f*draw(&d->gun_rng));
            d->damage_budget+=g->damage*(1+.5f*d->crit)*fmaxf(.1f,1.f+.01f*w->damage_pct)
                *ticks*fmaxf(.1f,1.f+.01f*w->attack_pct)/g->period;
        }
        for(int t=0;t<ticks && w->hp>0 && !w->finished;t++){
            w->spawn=arrivals[2*t];
            int slot=(int)arrivals[2*t+1];
            d->birth_slot=slot>=0 && slot<8 && reinforcements[w->wave][slot].fraction>0?slot:-1;
            if(t==3*HZ/2)campaign_encounter(w,1,entries+i);
            advance(w,sample_action(w,weights));
        }
        out[0]=d->level;out[1]=d->xp;out[2]=d->crates;out[3]=d->fruit;
        out[4]=d->trees;out[5]=d->shots;out[6]=d->first_hits;out[7]=d->impacts;
        out[8]=d->misses;out[9]=d->criticals;out[10]=d->lag_sum;
        out[11]=w->remaining_bosses;out[12]=w->finished;out[13]=w->dealt;
    }
}

// Isolate motion error along a recorded player path. The route never enters
// the training or model selection interfaces. Slot 0 holds the tracked elite.
__declspec(dllexport) void probe_route(World *worlds,int n,const float *xy,int ticks,float *out){
    for(int i=0;i<n;i++){
        World *w=worlds+i;
        w->lag=0;w->guns=0;w->cool=ticks+1;w->spawn=0;w->hp=100000;
        for(int j=0;j<ticks;j++){
            int k=2*(i*ticks+j);
            w->x=xy[k];w->y=xy[k+1];
            advance(w,0);
            out[k]=w->enemies[0].x;out[k+1]=w->enemies[0].y;
        }
    }
}
#endif

// Approximate V4 observations. Exact actor inference is used during the paired test.
static inline void rank_add(int *ids,float *dists,int cap,int id,float d){
    if(d>=dists[cap-1])return;
    int j=cap-1;
    for(;j>0&&dists[j-1]>d;j--){ids[j]=ids[j-1];dists[j]=dists[j-1];}
    ids[j]=id; dists[j]=d;
}
static inline float *grid(float *o,World *w,float x,float y){
    int col=clip(10*x/w->w,0,9),row=clip(6*y/w->h,0,5);
    return o+832+(10*row+col)*10;
}
static inline void track(float *t,World *w,float x,float y,float vx,float vy,float vmax){
    t[0]=(x+.25f*vx)/w->w; t[1]=(y+.25f*vy)/w->h;
    t[2]=vx/vmax;t[3]=vy/vmax;t[4]=sqrtf(sq(vx)+sq(vy))/vmax;
    t[6]=-(x*vx+y*vy)/(vmax*sqrtf(fmaxf(1,sq(x)+sq(y))));
    t[7]=w->step>=2?1:.25f;
}
__declspec(dllexport) void observe(World *worlds,int n,float *out,const float *ident){
    for(int i=0;i<n;i++){
        World *w=worlds+i;
        float *o=out+i*OBS;
        memset(o,0,OBS*sizeof(float));
        if(w->hp<=0)continue;
        o[0]=2*w->x/w->w-1; o[1]=2*w->y/w->h-1;
        o[2]=w->vx*.001f;o[3]=w->vy*.001f;o[4]=w->hp/w->maxhp;
        o[5]=unit((w->life-w->step/(float)HZ)/(15+5*w->wave));o[6]=w->wave/20.f;
        o[7]=w->wallet/500;o[8]=w->n/128.f;o[9]=w->m/128.f;o[10]=w->l/64.f;o[11]=o[15]=1;
#ifdef STREAMER
        float duration=w->wave==20?90.f:fminf(60.f,15+5*w->wave);
        o[5]=unit((w->life-w->step/(float)HZ)/duration);
        o[7]=unit((w->cash+w->wallet)/500.f);
        if(crowded_horde(w))o[8]=fminf(w->n,64)/128.f;
        if(w->n_indicators)indicator_observation(w,o);
        else if(w->warning){
            // The semantic vectorizer starts its first indicator at 732.
            o[733]=(w->wx-w->x)/w->w;o[734]=(w->wy-w->y)/w->h;
            o[737]=273/w->w;o[738]=28/w->h;
            o[739]=fmaxf(0,w->warning-3)/(5.f*HZ);o[741]=w->warning<=3;
        }
#endif
        o[16+w->prev]=1; o[29]=w->speed/1000;o[30]=w->armor/100;
        int idx[20]={0};float dists[20];
        for(int j=0;j<20;j++)dists[j]=1e20f;
        for(int j=0;j<w->n;j++){
            Enemy *e=&w->enemies[j];
            rank_add(idx,dists,20,j,distance2(w,e->x,e->y));
            float *g=grid(o,w,e->x,e->y);
            g[0]+=.0625f;g[1]+=.125f*unit(e->r/300+e->damage/w->maxhp);
            g[2]+=e->vx/8000;g[3]+=e->vy/8000;
            for(int a=0;a<9;a++)o[RISK+9+a]+=enemy_risk(w,e,dx[a]*w->speed,dy[a]*w->speed);
        }
        for(int j=0;j<w->n && j<20;j++){
            Enemy *e=&w->enemies[idx[j]];
            float *r=o+32+8*j,*s=o+384+10*j;
            r[0]=(e->x-w->x)/w->w;r[1]=(e->y-w->y)/w->h;
            r[2]=e->vx/1000;r[3]=e->vy/1000;r[4]=unit(e->hp/hp0[e->type]);r[5]=e->r/300;
            r[7]=e->timer<0 && (sq(e->vx)+sq(e->vy)>sq(620));
            s[0]=ident[e->type*2];s[1]=ident[e->type*2+1];s[2]=2*e->r/w->w;s[3]=2*e->r/w->h;
            s[4]=e->damage/(4*w->maxhp);s[8]=e->type==3?1:-1;
#ifdef STREAMER
            if(e->elite){
                Elite *b=&w->elites[e->elite-1];
                r[4]=unit(e->hp/fmaxf(1,b->maxhp));r[6]=1;r[7]=b->phase!=0;
                s[0]=b->id0;s[1]=b->id1;s[7]=1;
            }
#endif
            if(!j)track(o+4085,w,e->x-w->x,e->y-w->y,e->vx,e->vy,500);
        }
        for(int j=0;j<20;j++)dists[j]=1e20f;
        for(int j=0;j<w->m;j++){
            Shot *b=&w->shots[j];
            rank_add(idx,dists,20,j,distance2(w,b->x,b->y));
            float *g=grid(o,w,b->x,b->y);
            g[4]+=.0625f;g[6]+=b->vx/8000;g[7]+=b->vy/8000;
            for(int a=0;a<9;a++)o[RISK+a]+=shot_risk(w,b,dx[a]*w->speed,dy[a]*w->speed);
            for(int k=0;k<5;k++){
                int x=floorf((b->x-w->x+b->vx*.25f*k+800)/80);
                int y=floorf((b->y-w->y+b->vy*.25f*k+450)/75);
                if(x<0||x>=20||y<0||y>=12)continue;
                float *cell=o+1512+(y*20+x)*10;
                cell[k]+=.25f;
                cell[fabsf(b->vx)>fabsf(b->vy)?(b->vx>0?5:6):(b->vy>0?7:8)]+=.125f;
            }
        }
#ifdef STREAMER
        for(int a=0;a<18;a++)o[RISK+a]=unit(o[RISK+a]);
#endif
        for(int j=0;j<w->m && j<20;j++){
            Shot *b=&w->shots[idx[j]];float *r=o+192+8*j;
            float x=b->x-w->x,y=b->y-w->y;
            r[0]=x/w->w;r[1]=y/w->h;r[2]=b->vx/1000;r[3]=b->vy/1000;r[4]=b->r/300;
            float t=clip(-(x*b->vx+y*b->vy)/fmaxf(1,sq(b->vx)+sq(b->vy)),0,.8f);
            r[5]=t/.8f;r[6]=sqrtf(sq(x+t*b->vx)+sq(y+t*b->vy))/500;
            if(!j)track(o+4077,w,x,y,b->vx,b->vy,1200);
        }
        for(int j=0;j<8;j++)dists[j]=1e20f;
        for(int j=0;j<w->l;j++){
            Coin *p=&w->coins[j];
            rank_add(idx,dists,8,j,distance2(w,p->x,p->y));
            grid(o,w,p->x,p->y)[9]+=p->value/20;
        }
        for(int j=0;j<w->l && j<8;j++){
            Coin *p=&w->coins[idx[j]];float *r=o+352+j*4;
            r[0]=(p->x-w->x)/w->w;r[1]=(p->y-w->y)/w->h;r[2]=.5f;r[3]=sqrtf(sq(r[0])+sq(r[1]));
            o[584+11*j+2]=1;o[584+11*j+7]=p->value/100;
        }
        float risks[3]={0},minimum=2;
        int safest=0;
        for(int a=0;a<9;a++){
            o[RISK+18+a]=wall(w,dx[a]*w->speed,dy[a]*w->speed);
            float v=unit(o[RISK+a]+o[RISK+9+a]+o[RISK+18+a]);
            if(v<minimum){minimum=v;safest=a;}
            for(int j=0;j<3;j++)if(v>risks[j]){float tmp=risks[j];risks[j]=v;v=tmp;}
        }
        float threat=(risks[0]+risks[1]+risks[2])/3;
        o[3939]=w->m/512.f;o[3940]=w->n/512.f;
        memcpy(o+3941,w->history,sizeof(w->history));
        float *macro=o+4069;
        if(threat>=.35f){macro[0]=1;macro[5]=dx[safest];macro[6]=dy[safest];macro[7]=threat;}
        else if(w->l){macro[2]=1;macro[5]=o[352];macro[6]=o[353];macro[7]=.5f;}
        else if(w->n){macro[3]=1;macro[5]=o[32];macro[6]=o[33];macro[7]=.35f;}
        else{macro[4]=1;macro[7]=.2f;}
        o[4093]=w->m/32.f;o[4094]=w->n/64.f;
#ifdef STREAMER
        if(crowded_horde(w))o[4094]=fminf(1,o[4094]);
#endif
        if(w->step>=2){o[4095]=o[4093];o[4096]=o[4094];}
        for(int j=0;j<OBS;j++)o[j]=clip(o[j],-1,1);
    }
}

// Demo inputs and read-only observer for the Streamer continuous campaign.
#include <stdio.h>
static float prior_loss[11];
static int pstep;
static FILE *tracefile;
__declspec(dllexport) int trace_open(int wave){
 char name[64];snprintf(name,sizeof name,"frames/%d.json",wave);
 tracefile=fopen(name,"wb");return tracefile!=NULL;
}
#define printf(...) fprintf(tracefile,__VA_ARGS__)
static void capture(World *w,int a){
    int source=-1,damage=0;
    for(int i=0;i<11;i++){
        if(w->loss_by_source[i]>prior_loss[i]){
            source=i;damage=lroundf(w->loss_by_source[i]-prior_loss[i]);
        }
        prior_loss[i]=w->loss_by_source[i];
    }
    printf("%s{\"x\":%.4f,\"y\":%.4f,\"hp\":%.0f,\"k\":%.0f,\"m\":%.0f,\"a\":%d,\"hit\":%d,\"src\":%d,\"immune\":%d,\"speed\":%.4f,\"p\":[",pstep++?",":"",w->x,w->y,w->hp,w->kills,w->wallet,a,damage,source,w->immune,w->speed);
    if(a>=0)for(int i=0;i<9;i++)printf("%s%.5f",i?",":"",prob[i]);
    printf("],\"roll\":%.9g,\"risk\":[",roll);
    for(int i=0;i<9;i++){
        float risk=0;
        for(int j=0;j<w->m;j++)risk+=shot_risk(w,w->shots+j,dx[i]*w->speed,dy[i]*w->speed);
        printf("%s%.6f",i?",":"",unit(risk));
    }
    printf("],\"e\":[");
    for(int i=0;i<w->n;i++){
        Enemy *e=w->enemies+i;
        Elite *b=e->elite?&w->elites[e->elite-1]:NULL;
        printf("%s[%.4f,%.4f,%.0f,%d,%.0f,%d",i?",":"",e->x,e->y,e->r,b?b->kind:0,e->hp,e->uid);
        if(b)printf(",%.5f,%.5f,%d,%d,%.5f,%.5f,%.3f",e->vx,e->vy,b->phase,b->age,b->ax,b->ay,b->slow);
        printf("]");
    }
    printf("],\"s\":[");
    for(int i=0;i<w->m;i++){
        Shot *v=w->shots+i;
        printf("%s[%.4f,%.4f,%.0f,%.4f,%.4f]",i?",":"",v->x,v->y,v->r,v->vx,v->vy);
    }
    printf("],\"b\":[");
    for(int i=0;i<w->detail.nb;i++){
        Bolt *v=w->detail.bolts+i;
        printf("%s[%.0f,%.0f,%.0f,%.0f]",i?",":"",v->x,v->y,v->vx,v->vy);
    }
    printf("],\"c\":[");
    for(int i=0;i<w->l;i++)printf("%s[%.0f,%.0f]",i?",":"",w->coins[i].x,w->coins[i].y);
    printf("],\"w\":[");
    for(int i=0;i<w->n_indicators;i++){
        Indicator *v=w->indicators+i;
        printf("%s[%.4f,%.4f,%.0f,%.6f,%.5f,%.5f,%.5f,%.5f]",i?",":"",v->x,v->y,v->r,v->delay,atan2f(v->s,v->c),v->vx,v->vy,v->duration);
    }
    printf("],\"extra\":[");
    Campaign *d=&w->detail;
    for(int i=0;i<d->nt;i++)printf("%s[%.0f,%.0f,0]",i?",":"",d->tree[i].x,d->tree[i].y);
    for(int i=0;i<d->nf;i++)printf("%s[%.0f,%.0f,1]",i+d->nt?",":"",d->food[i].x,d->food[i].y);
#ifdef BULL_ARENA
    printf("],\"bursts\":%d,\"targets\":%d,\"blast\":%.0f,\"radius\":%.0f,\"unused\":[",d->volleys,d->shots,w->blast,w->radius);
#endif
    if(w->soldier){
        printf("],\"volleys\":%d,\"pellets\":%d,\"ready\":[",d->volleys,d->shots);
        for(int j=0;j<w->guns;j++)printf("%s%d",j?",":"",w->gun[j].remaining<=1);
    }
    printf("],\"income\":%d,\"still\":%d,\"turrets\":[",w->income,w->still);
    for(int k=0;k<d->towers;k++)printf("%s[%.0f,%.0f]",k?",":"",d->tower_x[k],d->tower_y[k]);
    printf("],\"cap\":%.0f,\"level\":%d}",w->maxhp,w->detail.level);
}
#undef printf
#include <stdlib.h>
typedef struct {World state,entry; int wait_until,stopped,payments; float weights[315],rates[9];} Env;
static Env *env;
static int count;
__declspec(dllexport) int width(void){return STRIDE;}
__declspec(dllexport) void start(int n,int *seeds,float *row,float *enemy,float *options,float *attributes,float *rates){
    free(env);count=n;env=calloc(n,sizeof(Env));if(!env)abort();
    for(int i=0;i<n;i++,row+=STRIDE,enemy+=STRIDE,options+=3,attributes+=16,rates+=9){
        Env *e=env+i;
        World *w=&e->state;
        initialize(w,row,1,seeds[i],0);
        initialize(&e->entry,enemy,1,seeds[i],0);
        campaign_start(w,1,options);
        memcpy(e->rates,rates,9*sizeof(float));
            // Illustrative compact head, with persistence, collision risk and wall avoidance.
    float *weights=e->weights;
    for(int a=0;a<9;a++){
        float *p=weights+a*35;
        p[0]=a?0:-1;p[6+a]=3.95f;
        p[1]=-1.3f*dx[a]-1.25f*dy[a];p[2]=-1.3f*dy[a]+1.25f*dx[a];
        p[15]=-6*dx[a];p[16]=-6*dy[a];p[21]=-14*dx[a];p[22]=-14*dy[a];
        p[27]=3*dx[a];p[28]=3*dy[a];p[29]=-80;p[30]=-48;p[31]=-10;
    }

        int ticks=(int)(w->life*HZ);
        Campaign *d=&w->detail;
                w->detailed=1;
        memset(d,0,sizeof(*d));
        d->rng=mix(w->spawn_rng+13);
        d->crit_rng=mix(w->combat_rng+14);
        d->gun_rng=mix(w->combat_rng+15);
        d->level=(int)attributes[0];d->xp=attributes[1];
        d->xp_factor=fmaxf(0,1+.01f*attributes[2]);
        d->crit=unit(.01f+.01f*attributes[3]);
        d->luck=clip(1+.01f*attributes[4],.1f,4);
        d->food_heal=fmaxf(0,3+attributes[5]);
        d->tree_rate=(2+fmaxf(0,attributes[6]))/60;
        d->towers=(int)clip(attributes[7],0,8);
        d->tower_damage=fmaxf(1,10+.8f*attributes[8]);
        d->gardens=(int)clip(attributes[9],0,8);
        d->fell_tree=attributes[10]>0;
        d->pickup_heal=unit(.01f*attributes[11]);
        d->crit_heal=unit(.01f*attributes[12]);
        d->double_drop=unit(.01f*attributes[13]);
        d->fruit_rate=unit(.008f*d->luck+.01f*attributes[14]);
        d->pierce_scale=clip(1+.01f*attributes[15],.1f,1);
        for(int j=0;j<d->towers;j++){
            d->tower_x[j]=w->w*draw(&w->turret_rng);
            d->tower_y[j]=w->h*draw(&w->turret_rng);
        }
        for(int j=0;j<w->n;j++)w->enemies[j].uid=++d->uid;
        // Moving damage available at wave start. Never reduce this budget
        // for misses, idle weapon time, or a premature end to the wave.
        for(int j=0;j<w->guns;j++){
            Gun *g=w->gun+j;
            // Distinct mounts keep identical guns from sharing an origin
            // and a single target acquisition time.
            float angle=6.2831853f*j/w->guns;
            d->gun_x[j]=50*cosf(angle);
            d->gun_y[j]=50*sinf(angle);
            g->remaining=g->period*(.55f+.35f*draw(&d->gun_rng));
            d->damage_budget+=g->damage*(1+.5f*d->crit)*fmaxf(.1f,1.f+.01f*w->damage_pct)
                *ticks*fmaxf(.1f,1.f+.01f*w->attack_pct)/g->period;
        }

    }
    pstep=0;memset(prior_loss,0,sizeof(prior_loss));
}
// Preserve the Streamer start ABI. The fourth gun slot in Soldier rows
// carries shotgun tier, never a bounce count.
__declspec(dllexport) void start_soldier(int n,int *seeds,float *rows,float *enemy,float *opts,
                   float *attributes,float *rates,int stop_to_fire){
    start(n,seeds,rows,enemy,opts,attributes,rates);
    for(int i=0;i<n;i++,rows+=STRIDE){
        World *w=&env[i].state;
        w->soldier=stop_to_fire?2:1;
        Campaign *d=&w->detail;
        d->damage_budget=0;
        for(int j=0;j<w->guns;j++){
            Gun *g=w->gun+j;
            g->bounces=0;
            int tier=d->tiers[j]=(int)rows[GUNS+4+4*j];
            float rate=fmaxf(.1f,1.5f+.01f*w->attack_pct);
            g->remaining/=rate;
            d->damage_budget+=pellets(tier)*g->damage*(1+.5f*d->crit)
                *fmaxf(.1f,1.5f+.01f*w->damage_pct)*w->life*HZ*rate/g->period;
        }
    }
}
__declspec(dllexport) void soldier_counts(int *out){
    for(int i=0;i<count;i++,out+=2){
        out[0]=env[i].state.detail.volleys;
        out[1]=env[i].state.detail.shots;
    }
}
static int active(World *w){return w->hp>0 && !w->finished && w->step<(int)(w->life*HZ);}
static void prepare(World *w,Env *e){
    w->spawn=e->rates[w->step/(10*HZ)]/HZ;
    w->detail.birth_slot=-1;
    if(w->step==36)campaign_encounter(w,1,&e->entry);
}
__declspec(dllexport) void result(float *r,float *d){
    for(int i=0;i<count;i++,r+=METRICS,d+=8){
        World *w=&env[i].state;
        measure(w,(int)(HZ*w->life),r);
        d[0]=w->detail.level;d[1]=w->detail.xp;d[2]=w->detail.crates;
        d[3]=w->remaining_bosses;d[4]=w->finished;d[5]=w->tracked;
        d[6]=w->maxhp;d[7]=w->step;
    }
}
// Six successive intervals per move. Only use visible objects and current velocities.
// Feature order per interval: attack proximity, shot proximity, body proximity, wall.
static void features(World *w,float *X){
    for(int a=0;a<9;a++){
        float vx=dx[a]*w->speed,vy=dy[a]*w->speed,x=w->x,y=w->y;
        for(int k=0;k<6;k++,X+=4){
            float t=k/(float)HZ,dt=1.f/HZ;
            float nx=clip(x+(k?vx:(1-w->lag)*vx+w->lag*w->vx)*dt,24,w->w-24);
            float ny=clip(y+(k?vy:(1-w->lag)*vy+w->lag*w->vy)*dt,36,w->h-12);
            float warning=0,bullet=0,body=0;
            for(int j=0;j<w->n_indicators;j++){
                Indicator *p=w->indicators+j;
                float s=fmaxf(0,p->delay-t),end=fminf(dt,p->delay+p->duration-t);
                if(s>end)continue;
                float rx=x-p->x-p->vx*t,ry=y-p->y-p->vy*t;
                float ux=(nx-x)*HZ-p->vx,uy=(ny-y)*HZ-p->vy;
                if(p->r>0){
                    float d=sqrtf(swept_distance(rx+s*ux,ry+s*uy-10,rx+end*ux,ry+end*uy-10));
                    warning=fmaxf(warning,unit(.65f+(21+p->r-d)/90));
                }else{
                    for(int h=0;h<4;h++){
                        float sec=s+(end-s)*h/3;
                        if(shape_contact(p,rx+ux*sec,ry+uy*sec,t+sec-p->delay))warning=1;
                    }
                }
            }
            for(int j=0;j<w->m;j++){
                Shot *b=w->shots+j;
                float bx=b->x+t*b->vx,by=b->y+t*b->vy;
                float d=sqrtf(swept_distance(bx-x,by-y,bx+b->vx*dt-nx,by+b->vy*dt-ny));
                bullet=fmaxf(bullet,unit(.65f+(21+b->r-d)/90));
            }
            for(int j=0;j<w->n;j++){
                Enemy *b=w->enemies+j;
                float bx=b->x+t*b->vx,by=b->y+t*b->vy;
                float d=sqrtf(swept_distance(bx-x,by-y,bx+b->vx*dt-nx,by+b->vy*dt-ny));
                body=fmaxf(body,unit(.65f+(21+b->r-d)/90));
            }
            X[0]=warning;X[1]=bullet;X[2]=body;
            X[3]=unit(1-fminf(fminf(nx-24,w->w-24-nx),fminf(ny-36,w->h-12-ny))/100);
            x=nx;y=ny;
        }
    }
}

__declspec(dllexport) void observe_all(float *x,float *y,int horizon){
    for(int i=0;i<count;i++){
        World *w=&env[i].state;
        if(!active(w))continue;
        prepare(w,env+i);
        if(x)features(w,x+i*216);
        // Label alternative actions on copies only. Negative rows are inactive.
        if(y)for(int a=0;a<9;a++){
            World v=*w;
            y[i*9+a]=0;
            for(int j=0;j<horizon && active(&v);j++){
                if(j)prepare(&v,env+i);
                advance(&v,a);
                if(v.escape.contact_ticks!=w->escape.contact_ticks){
                    y[i*9+a]=j+1;
                    break;
                }
            }
        }
    }
}
// Positive values favor standing. Retain contact penalties and sample one action.
static int adaptive;
__declspec(dllexport) void use_stance(int enabled){adaptive=enabled;}
static float stance(World *w,Env *e){
    if(w->soldier)return w->soldier==2?firing_window(w):0;
    if(!adaptive)return 0;
    // Keep emergency dodges in the hands of the existing policy.
    if(penalty && penalty[0]>0.9f)return 0;
    float money=w->cash+w->wallet;
    int left=(int)(w->life*HZ)-w->step;
    if(w->wave==20 || w->remaining_bosses || w->horde || money>=360 ||
       w->hp<.70f*w->maxhp || w->n_indicators || left<HZ-w->still ||
       w->wave>10 || (w->wave>2 && money<34))return -2;
    if(w->step<e->wait_until)return -2;
    // Hysteresis on the clearance needed to start or continue a payment.
    int waiting=w->still>0 || w->prev==0;
    float radius=waiting?135:260;
    for(int j=0;j<w->n;j++){
        Enemy *b=w->enemies+j;
        float x=b->x-w->x,y=b->y-w->y;
        float t=waiting?.36f:.68f;
        if(x*x+y*y<sq(radius+b->r) ||
           swept_distance(x,y,x+t*b->vx,y+t*b->vy)<sq(85+b->r)){
            e->wait_until=w->step+8;return -2;
        }
    }
    for(int j=0;j<w->m;j++){
        Shot *b=w->shots+j;
        float x=b->x-w->x,y=b->y-w->y;
        if(swept_distance(x,y,x+.6f*b->vx,y+.6f*b->vy)<sq(75+b->r)){
            e->wait_until=w->step+8;return -2;
        }
    }
    return 14;
}
__declspec(dllexport) void counters(int *out){
    for(int i=0;i<count;i++,out+=2){
        out[0]=env[i].stopped;
        out[1]=env[i].payments;
    }
}

__declspec(dllexport) void move_all(float *cost,float *metrics,int *actions,int record){
    for(int i=0;i<count;i++,metrics+=10){
        World *w=&env[i].state;
        if(!active(w))continue;
        penalty=cost?cost+i*9:NULL;
        stay_bias=stance(w,env+i);
        int a=sample_action(w,env[i].weights);
        if(actions)actions[i]=a;
        if(record==i+1)capture(w,a);
        float px=w->x,py=w->y;
        int prior=w->income;
        advance(w,a);
        env[i].stopped+=w->x==px && w->y==py;
        env[i].payments+=w->income>prior;
        if(record==i+1 && !active(w))capture(w,-1);
        metrics[0]=w->step;metrics[1]=w->hp;metrics[2]=w->lost;metrics[3]=w->kills;
        metrics[4]=w->loss_by_source[10];metrics[5]=w->loss_by_source[9];metrics[6]=w->loss_by_source[8];
        metrics[7]=w->hp>0;metrics[8]=w->escape.contact_ticks;metrics[9]=w->hits;
    }
}
__declspec(dllexport) void flush_trace(void){if(tracefile)fclose(tracefile);tracefile=NULL;}

#include "streamer_live.h"
__declspec(dllexport) void lab_demo_head(float *weights){

    for(int a=0;a<9;a++){
        float *p=weights+a*35;
        p[0]=a?0:-1;p[6+a]=3.95f;
        p[1]=-1.3f*dx[a]-1.25f*dy[a];p[2]=-1.3f*dy[a]+1.25f*dx[a];
        p[15]=-6*dx[a];p[16]=-6*dy[a];p[21]=-14*dx[a];p[22]=-14*dy[a];
        p[27]=3*dx[a];p[28]=3*dy[a];p[29]=-80;p[30]=-48;p[31]=-10;
    }
}
__declspec(dllexport) void lab_live(const float *frame,int n,const float *weights,float *x,float *z){
        World world={0},*w=&world;
        read_frame(w,frame,n);
        features(w,x);
        float f[F],top=-1e30f;
        Reachable near;
    int i1,i2,ib; compact(w,f,&i1,&i2,&ib,&near);
    for(int a=0;a<9;a++){
#ifdef STREAMER
        const float *p=weights+(w->detailed?35:32)*a;
#else
        const float *p=weights+32*a;
#endif
        float v=p[0];
        for(int i=0;i<F;i++)v+=p[1+i]*f[i];
        float vx=dx[a]*w->speed,vy=dy[a]*w->speed;
#ifdef STREAMER
        if(w->detailed){
            // The saved policy already sees these at observation 5, 6, 7.
            v+=p[32]*unit(1-w->step/(HZ*w->life))+p[33]*w->wave/20.f+
               p[34]*unit((w->cash+w->wallet)/500.f);
        }
        float incoming=0;
        for(int b=0;b<w->m;b++)incoming+=shot_risk(w,&w->shots[b],vx,vy);
        v+=p[29]*unit(incoming);
        v+=p[30]*contact_channel(w,&near,vx,vy);
#else
        if(ib>=0)v+=p[29]*shot_risk(w,&w->shots[ib],vx,vy);
        if(i1>=0)v+=p[30]*enemy_risk(w,&w->enemies[i1],vx,vy);
        if(i2>=0)v+=p[30]*enemy_risk(w,&w->enemies[i2],vx,vy);
#endif
        v+=p[31]*wall(w,vx,vy);
        z[a]=v; top=fmaxf(top,v);
    }
}

__declspec(dllexport) float live_stance(const float *frame,int n,const float *cost,float *c){
    Env e={0};
    World *w=&e.state;
    read_frame(w,frame,n);
    w->cash=c[0];w->step=lroundf(c[1]*HZ);w->horde=c[2];
    w->remaining_bosses=c[3];w->still=c[4];e.wait_until=c[5];
    int prior=adaptive;
    adaptive=1;penalty=cost;
    float bias=stance(w,&e);
    penalty=NULL;adaptive=prior;c[5]=e.wait_until;
    return bias;
}
