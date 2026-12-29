// Reward measurement only. Neither the sampler nor the live controller
// receives proposed directions, future contacts, or any of these scores.
enum { ESCAPE_INTERVAL=HZ/2 };

// First collision time for two moving circles in relative coordinates.
// 2 seconds is outside every measured horizon.
static inline float closing_time(float x,float y,float vx,float vy,float radius){
    float c=x*x+y*y-radius*radius;
    if(c<=0)return 0;
    float dot=x*vx+y*vy;
    if(dot>=0)return 2;
    float disc=dot*dot-(vx*vx+vy*vy)*c;
    return disc<0?2:c/(-dot+sqrtf(disc));
}

// Project only visible movement and committed wind-ups. No future spawns,
// actions, random draws or rewards are consulted to determine open exits.
static inline float body_contact(const World *w,const Enemy *e,float vx,float vy){
    float x=e->x-w->x,y=e->y-w->y,r=21+e->r;
    float delay=0,ex=e->vx,ey=e->vy;
    if(e->elite){
        const Elite *b=&w->elites[e->elite-1];
        if(b->phase==1){
            float left=w->life-w->step/(float)HZ;
            float fraction=e->hp/fmaxf(1,b->maxhp);
            int wind=0;
            float boost=0;
            switch(b->kind){
                case 1: if(croc_late(left,e,b)){wind=10;boost=1000;}
                        else{wind=5;boost=600;}break;
                case 2: wind=9;boost=800;break;
                case 3: wind=10;boost=rhino_late(left,fraction)?1000:900;break;
                case 4: wind=19;boost=750;break;
            }
            if(wind){
                delay=fmaxf(0,(wind-b->age)/(float)HZ);
                float f=scale(b->ax,b->ay,elite_speed[b->kind]-b->slow+boost);
                ex=b->ax*f;ey=b->ay*f;
            }
        }
    }else if((e->type==1 || e->type==4 || e->type==5) && e->timer>0 &&
             (e->charge_x || e->charge_y)){
        delay=e->timer/(float)HZ;
        ex=e->charge_x;ey=e->charge_y;
    }
    if(delay>0){
        float early=closing_time(x,y,-vx,-vy,r);
        if(early<=delay)return early;
        x-=vx*delay;y-=vy*delay;
    }
    return delay+closing_time(x,y,ex-vx,ey-vy,r);
}

static inline float warning_contact(const World *w,const Indicator *p,float vx,float vy){
    float start=fmaxf(0,p->delay),end=fminf(1.5f,p->delay+p->duration);
    if(start>end)return 2;
    float x=w->x-p->x,y=w->y-p->y;
    vx-=p->vx;vy-=p->vy;
    if(p->r>0){
        float t=start+closing_time(x+start*vx,y+start*vy-10,vx,vy,21+p->r);
        return t<=end?t:2;
    }
    // Sweeping slashes change length over their brief active interval.
    for(int j=0;j<=6;j++){
        float t=start+(end-start)*j/6;
        if(shape_contact(p,x+t*vx,y+t*vy,t-p->delay))return t;
    }
    return 2;
}

static inline float exit_horizon(const World *w,float vx,float vy){
    float until=2;
    if(vx>0)until=fminf(until,(w->w-24-w->x)/vx);
    if(vx<0)until=fminf(until,(24-w->x)/vx);
    if(vy>0)until=fminf(until,(w->h-12-w->y)/vy);
    if(vy<0)until=fminf(until,(36-w->y)/vy);
    for(int i=0;i<w->m && until>.5f;i++){
        const Shot *b=w->shots+i;
        until=fminf(until,closing_time(b->x-w->x,b->y-w->y,b->vx-vx,b->vy-vy,b->r+21));
    }
    for(int i=0;i<w->n_indicators && until>.5f;i++)
        until=fminf(until,warning_contact(w,w->indicators+i,vx,vy));
    for(int i=0;i<w->n && until>.5f;i++)
        until=fminf(until,body_contact(w,w->enemies+i,vx,vy));
    return until;
}

static inline void forecast_exits(World *w){
    EscapeStats *s=&w->escape;
    int open[3]={0};
    for(int a=1;a<=8;a++){
        float seconds=exit_horizon(w,dx[a]*w->speed,dy[a]*w->speed);
        for(int h=0;h<3;h++)open[h]+=seconds>.5f*(h+1);
    }
    AttackSlice *p=s->recent+(s->probes++%3);
    *p=(AttackSlice){0};
    for(int h=0;h<3;h++){
        s->closed[h]+=open[h]==0;
        // Half the discount depends on projected exits, with partial
        // credit for one clear direction and full credit for two or more.
        p->discount+=(open[h]==0?1.f:open[h]==1?.5f:0.f)/6;
    }
}

static inline void attribute_escape(World *w,float dealt,float kills,int contact){
    EscapeStats *s=&w->escape;
    AttackSlice *current=s->recent+(s->probes-1)%3;
    current->dealt+=dealt;current->kills+=kills;
    s->exposed_damage+=current->discount*dealt;
    s->exposed_kills+=current->discount*kills;
    if(!contact)return;
    // The other half comes from observed contact over the next 12, 24,
    // and 36 steps. A collision in the first interval spoils all three.
    // Charge it once even if overlap continues throughout damage immunity.
    for(int j=0;j<3 && j<s->probes;j++){
        AttackSlice *p=s->recent+(s->probes-1-j)%3;
        if(p->contact)continue;
        float cost=(3-j)/6.f;
        p->contact=1;p->discount+=cost;
        s->exposed_damage+=cost*p->dealt;
        s->exposed_kills+=cost*p->kills;
    }
}
