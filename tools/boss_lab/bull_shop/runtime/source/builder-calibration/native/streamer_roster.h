// Approximate reinforcement mix from first sightings in the development games.
// The nearest-enemy sample overrepresents tough enemies. Reduce those shares
// for arrivals, keeping the actual HP and velocity of enemies already seen.
typedef struct {int type; float fraction,hp,speed,radius,damage;} SpawnClass;
static const SpawnClass reinforcements[21][8]={
    [1]={{0,1,4,245,16,2}},
    [2]={{0,.50,7,245,16,2},{6,1,3,380,16,3}},
    [3]={{0,.61,10,245,16,3},{6,.85,4,380,16,4},{1,.99,13,400,25,5},{7,1,32,345,14,4}},
    [4]={{0,.65,13,245,16,4},{3,.82,15,200,22,4},{0,.98,28,242,21,6},{7,1,38,345,14,5}},
    [5]={{0,.48,15,245,16,5},{6,.82,7,380,16,6},{1,.94,20,400,25,7},{3,1,17,200,22,5}},
    [6]={{0,.38,18,245,16,5},{6,.71,8,380,16,7},{1,.96,22,400,25,8},{7,1,49,345,14,7}},
    [7]={{0,.64,21,245,16,6},{1,.86,27,400,25,9},{3,.97,20,200,22,6},{2,1,280,268,31,11}},
    [8]={{0,.59,24,245,16,7},{3,.84,21,200,22,7},{4,.96,136,300,27,11},{5,1,213,300,27,13}},
    [9]={{6,.72,13,380,16,8},{7,.85,39,400,16,13},{1,.96,34,400,25,11},{4,1,151,300,27,12}},
    [10]={{0,.51,29,245,16,9},{6,.78,14,380,16,9},{1,.90,36,400,25,12},{4,.96,167,300,27,14},{0,1,62,242,21,14}},
    [11]={{0,.50,32,245,16,10},{7,.61,77,345,14,13},{1,.80,41,400,25,13},{2,.88,350,150,26,18},{3,1,25,200,22,10},{6,1,15,380,16,10}},
    [12]={{0,.37,35,245,16,11},{6,.66,17,380,16,11},{1,.85,43,400,25,15},{2,.88,384,210,26,20},{4,.94,197,300,27,17},{7,1,48,400,16,17}},
    [13]={{0,.47,78,242,21,18},{0,.69,38,245,16,11},{7,.82,88,345,14,15},{3,.93,28,200,22,11},{4,1,213,300,27,18}},
    [14]={{0,.34,84,242,21,20},{0,.70,41,245,16,12},{7,.87,80,300,20,20},{6,.97,20,380,16,12},{4,1,228,300,27,20}},
    [15]={{0,.45,43,245,16,13},{7,.66,85,300,20,21},{0,.85,90,242,21,21},{3,.92,31,200,22,13},{7,1,56,400,16,21}},
    [16]={{0,.34,95,242,21,22},{7,.64,59,400,16,22},{0,.88,46,245,16,14},{0,.94,91,145,22,14},{4,1,259,300,27,22}},
    [17]={{7,.44,62,400,16,24},{2,.52,550,210,26,27},{0,.70,101,242,21,24},{0,.85,49,245,16,15},{7,.95,97,300,20,24},{3,1,538,175,21,24}},
    [18]={{1,.42,136,425,25,27},{0,.72,106,242,21,25},{7,.90,102,300,20,25},{3,.97,35,200,22,16},{0,1,58,145,18,16}},
    [19]={{0,.52,55,245,16,17},{0,.79,112,242,21,27},{7,.84,67,400,16,27},
          {3,.875,644,175,21,27},{0,.89,206,400,20,23},{0,.915,104,150,22,17},
          {5,.96,490,300,27,30},{1,1,143,425,25,29}},
    [20]={{0,.39,118,242,21,28},{0,.97,58,245,16,18},{5,1,505,300,27,32}}
};
// These are slots in reinforcements[11], distinct from observation types.
enum { BABY, FLY, CHARGER, PURSUER, SPITTER, CHASER };
static inline void spawn(World *w,int initial,int slot);
static inline void wave11_group(World *w,int slot,int count,float extra){
    count+=draw(&w->spawn_rng)<extra;
    for(int i=0;i<count;i++)spawn(w,0,slot);
}
static inline void streamer_enemy(World *w,Enemy *e,float u,int initial,int slot){
    if(w->wave<1 || w->wave>20)return;
    const SpawnClass *a=reinforcements[w->wave];
    if(slot>=0)a+=slot;
    else while(u>a->fraction)a++;
    if(initial && w->wave==11){
        // Do not insert late shooters in the unobserved part of old snapshots.
        if((w->life>34 && a->type==3) || (w->life>47 && a->type==7))
            a=reinforcements[11]+BABY;
    }
    if(w->wave==14 && w->horde){
        // First sightings on the complete wave-14 horde. Helmet aliens
        // account for nearly half the late groups. The first observed
        // Bruisers arrive at 42 s, with several more in the final 6 s.
        static const SpawnClass early[]={
            {0,.36,41,245,16,12},{0,.66,84,242,21,20},{6,.78,20,380,16,12},
            {7,.95,80,300,20,20},{0,1,32,120,34,17}};
        static const SpawnClass late[]={
            {0,.235,41,245,16,12},{0,.705,84,242,21,20},{6,.80,20,380,16,12},
            {7,.965,80,300,20,20},{0,1,32,120,34,17}};
        static const SpawnClass bruiser={4,1,228,300,27,18};
        float left=w->life-w->step/(float)HZ;
        a=left>30?early:late;
        while(u>a->fraction)a++;
        if((left<=18 && u<.006f) || (left<=6 && u<.05f))a=&bruiser;
    }
    if(w->wave==15 && w->horde){
        // First sightings in the 09:06 horde. Late groups include many
        // fast fins and helmet aliens. A spawner is a slow contact proxy.
        static const SpawnClass early[]={
            {0,.44,43,250,16,13},{0,.67,90,246,21,21},{6,.83,21,380,16,13},
            {7,.95,85,300,20,21},{0,.98,34,120,34,18},{3,.99,31,200,22,13},
            {3,1,532,175,21,21}};
        static const SpawnClass late[]={
            {0,.27,43,250,16,13},{0,.59,90,246,21,21},{6,.76,21,380,16,13},
            {7,.95,56,400,16,21},{7,.975,85,300,20,21},{3,.99,31,200,22,13},
            {3,1,532,175,21,21}};
        float left=w->life-w->step/(float)HZ;
        a=left>30?early:late;
        while(u>a->fraction)a++;
        if(a->type==3 && left>48)a=early;
    }
    if(w->wave==19){
        // Two recordings show a staggered entry. The late Pursuer
        // replaces part of the baby alien share, preserving total arrivals.
        float left=w->life-w->step/(float)HZ;
        static const SpawnClass pursuer={2,1,619,150,26,32};
        if(left<=35 && u<.022f)a=&pursuer;
        // Impute missing distant slots conservatively in legacy recordings.
        // Newer games explicitly carry these actors, including rare classes.
        if(initial && u>.79f)a=reinforcements[19]+1;
        if((left>45 && a->type==5) || (left>30 && a->type==1) ||
           (left>55 && u>=.52f))a=reinforcements[19];
    }
    // Four wave-16 tracks show horned bruisers only in the last 30 s.
    // About three distinct visible horned IDs per 250 arrivals. Do
    // not impute more when filling a snapshot's missing distant slots.
    // The strengthened variant was seen in only one of those games.
    if(w->wave==16 && (initial || w->life-w->step/(float)HZ>30 || u<.975f) && u>=.94f)
        a=reinforcements[16];
    if(w->wave==16 && !initial && w->life-w->step/(float)HZ<=30 && u>=.9875f){
        static const SpawnClass horned={5,1,414,300,27,26};
        static const SpawnClass strengthened={5,1,1035,300,27,32};
        a=u>=.999f?&strengthened:&horned;
    }
    e->type=a->type;e->speed=a->speed*w->enemy_scale;e->r=a->radius;
    if(w->wave>=11 && e->type==2)e->speed=150*w->enemy_scale;
    e->damage=a->damage;e->hp=a->hp;
    if(e->type!=3 && e->timer>58)e->timer-=54;
}

// Wave 19 uses the existing observation classes. Within class 0 the
// recorded radii distinguish the Buffer (22) and Healer (20.025).
static inline int reinforcement_stats(const Enemy *e,int *base,int *boosted){
    switch(e->type){
        case 0:
            if(e->r>21.5f)return 0;
            if(e->r>20.5f){*base=27;*boosted=33;return 112;}
            if(e->r>19){*base=23;*boosted=29;return 206;}
            *base=17;*boosted=21;return 55;
        case 1:*base=29;*boosted=36;return 143;
        case 2:*base=32;*boosted=40;return 619;
        case 3:*base=27;*boosted=33;return 644;
        case 5:*base=30;*boosted=38;return 490;
        case 7:*base=27;*boosted=33;return 67;
        default:return 0;
    }
}

static inline void strengthen_enemy(World *w,const Enemy *buffer){
    // 16 observed transitions in 52 Buffer-seconds. Sample an eligible
    // target once and preserve its existing injury. No repeated buff.
    if(draw(&w->effect_rng)>=.30f/HZ)return;
    int choices=0,candidate=-1,hp=0,damage=0;
    for(int j=0;j<w->n;j++){
        Enemy *e=w->enemies+j;
        if(e->elite || sq(e->x-buffer->x)+sq(e->y-buffer->y)>sq(650))continue;
        int base,boosted;
        int maximum=reinforcement_stats(e,&base,&boosted);
        if(maximum && e->damage==base && draw(&w->effect_rng)*++choices<1){
            candidate=j;hp=maximum;damage=boosted;
        }
    }
    if(candidate>=0){
        Enemy *e=w->enemies+candidate;
        e->hp+=(3*hp)/2;
        e->damage=damage;
    }
}

static inline void tentacle_strike(World *w,Enemy *e,float d){
    if((w->step%3)==0)aim(e,w,d>sq(270)?e->speed:d<sq(200)?-e->speed:0);
    if(--e->timer>0 || d>sq(760) || w->n_indicators>indicator_limit(w)-2)return;
    e->timer=48;
    // Separation grows from about 220 to 440 units during the 0.5 s
    // warning. At 300 units/s this gives an initial radius of 150.
    float heading=atan2f(w->y-e->y,w->x-e->x);
    for(int side=-1;side<=1;side+=2){
        float a=heading+side*.8f,c=cosf(a),s=sinf(a);
        w->indicators[w->n_indicators++]=(Indicator){
             e->x+150*c,e->y+150*s,300*c,300*s,c,s,.5f,.12f,0};
    }
}
