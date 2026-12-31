// Soldier is selected only for detailed offline campaigns. The timing here
// follows the arena's 24 Hz clock, including the input lag on release.
static inline int pellets(int tier){ return tier==4 ? 6 : 4; }

static inline int shotgun(World *w,int j,float damage){
    Campaign *d=&w->detail;
    int tier=d->tiers[j], n=pellets(tier);
    if(d->nb+n>64)return 0;
    Bolt center={.x=w->x+d->gun_x[j],.y=w->y+d->gun_y[j],
                 .damage=fmaxf(1,roundf(damage)),.born=w->step,
                 .pierces=w->pierce+2+(tier==4)};
    if(!point_bolt(w,&center,w->reach))return 0;
    // A deterministic 20-degree fan. One collision history per pellet.
    for(int k=0;k<n;k++){
        float angle=.349066f*(k/(float)(n-1)-.5f);
        float c=cosf(angle),s=sinf(angle);
        Bolt *b=&d->bolts[d->nb++];
        *b=center;
        b->vx=c*center.vx-s*center.vy;
        b->vy=s*center.vx+c*center.vy;
    }
    d->shots+=n;
    d->volleys++;
    return 1;
}

static inline void soldier_step(World *w,int moving){
    Campaign *d=&w->detail;
    w->still=moving?0:w->still+1;
    for(int j=0;j<w->guns;j++){
        Gun *g=&w->gun[j];
        if(g->remaining>0 && --g->remaining>0)continue;
        // Never bank multiple volleys while running or waiting for a target.
        if(moving || !shotgun(w,j,g->damage*fmaxf(.1f,1.5f+.01f*w->damage_pct))){
            g->remaining=0;
            continue;
        }
        g->remaining+=fmaxf(1,g->period*100/fmaxf(10,150+w->attack_pct)+draw(&d->gun_rng));
    }
}

// Optional stance prior, independent of the hard no-shoot-while-moving rule.
// The movement policy retains its collision penalties and MPC can veto.
static inline float firing_window(World *w){
    Campaign *d=&w->detail;
    for(int j=0;j<w->guns;j++){
        if(w->gun[j].remaining>(w->prev?2:1))continue;
        Bolt aim={.x=w->x+d->gun_x[j],.y=w->y+d->gun_y[j]};
        if(!point_bolt(w,&aim,w->reach))continue;
        // A release can take two ticks to stop. Require clearance for that
        // interval and one extra tick to leave. Longer threats can wait.
        float x=w->x+w->vx*w->lag/HZ,y=w->y+w->vy*w->lag/HZ;
        float dt=(w->prev?3.f:2.f)/HZ;
        for(int k=0;k<w->n;k++){
            Enemy *e=w->enemies+k;
            if(swept_distance(e->x-w->x,e->y-w->y,e->x+e->vx*dt-x,e->y+e->vy*dt-y)<sq(28+e->r))return 0;
        }
        for(int k=0;k<w->m;k++){
            Shot *b=w->shots+k;
            if(swept_distance(b->x-w->x,b->y-w->y,b->x+b->vx*dt-x,b->y+b->vy*dt-y)<sq(29+b->r))return 0;
        }
        for(int k=0;k<w->n_indicators;k++){
            Indicator *b=w->indicators+k;
            if(b->delay<=dt && distance2(w,b->x,b->y)<sq(190+fabsf(b->r)))return 0;
        }
        return 60;
    }
    return 0;
}
