// Optional continuous Streamer training. All state here lives for one wave.
// A level costs (4 + upgrades already earned)^2 XP in the linked captures.
static inline void gain_xp(World *w,float amount){
    Campaign *d=&w->detail;
    d->xp+=fmaxf(0,amount)*d->xp_factor;
    while(d->xp>=sq(4+d->level)){
        d->xp-=sq(4+d->level);
        d->level++;
        w->maxhp++;w->hp++;
    }
}

static inline int pull(World *w,float *x,float *y,int *pulled){
    float r=distance2(w,*x,*y);
    if(!*pulled && r>sq(fmaxf(23,w->pickup_radius)))return 0;
    *pulled=1;
    float advance=fmaxf(900,w->speed+300)/HZ;
    if(r<sq(23+advance))return 1;
    float fraction=advance/sqrtf(r);
    *x+=(w->x-*x)*fraction;
    *y+=(w->y-*y)*fraction;
    return 0;
}

static inline void pick_food(World *w){
    Campaign *d=&w->detail;
    for(int i=d->nf-1;i>=0;i--){
        Food *f=&d->food[i];
        if(!f->crate && !f->pulled && w->hp>=w->maxhp && distance2(w,f->x,f->y)>sq(23))continue;
        if(!pull(w,&f->x,&f->y,&f->pulled))continue;
        if(f->crate)d->crates++;
        else d->fruit++;
        float gain=fminf(w->maxhp-w->hp,d->food_heal);
        w->hp+=gain;w->healed+=gain;
        *f=d->food[--d->nf];
    }
}

static inline int visited(const Bolt *b,int uid){
    for(int j=0;j<b->n;j++)if(b->visited[j]==uid)return 1;
    return 0;
}

static inline int point_bolt(World *w,Bolt *b,float reach){
    Campaign *d=&w->detail;
    float best=sq(reach),x=0,y=0;
    for(int i=0;i<w->n;i++){
        Enemy *e=w->enemies+i;
        float r=sq(e->x-b->x)+sq(e->y-b->y);
        if(r<best && !visited(b,e->uid)){
            best=r;x=e->x-b->x;y=e->y-b->y;
        }
    }
    for(int i=0;i<d->nt;i++){
        Tree *t=d->tree+i;
        float r=sq(t->x-b->x)+sq(t->y-b->y);
        if(r<best && !visited(b,t->uid)){
            best=r;x=t->x-b->x;y=t->y-b->y;
        }
    }
    if(best>=sq(reach))return 0;
    float norm=sqrtf(fmaxf(.00001f,best));
    b->vx=x/norm;b->vy=y/norm;b->remaining=reach;
    return 1;
}

static inline int launch(World *w,float x,float y,float reach,float hit,int bounces,int turret){
    Campaign *d=&w->detail;
    if(d->nb>=64)return 0;
    Bolt *b=d->bolts+d->nb;
    *b=(Bolt){.x=x,.y=y,.damage=fmaxf(1,roundf(hit)),.born=w->step,
              .bounces=bounces,.pierces=turret?0:w->pierce,.turret=turret};
    if(!point_bolt(w,b,reach))return 0;
    // Approximate SMG inaccuracy. No bounce or piercing by default.
    if(!turret){
        float angle=(draw(&d->gun_rng)-.5f)*.20f;
        float u=b->vx,v=b->vy;
        b->vx=u*cosf(angle)-v*sinf(angle);
        b->vy=u*sinf(angle)+v*cosf(angle);
    }
    d->nb++;
    if(!turret)d->shots++;
    return 1;
}

// Earliest circle intersection. Both the projectile and its target move.
// Return 2 for no hit on this segment.
static inline float intercept(float x,float y,float vx,float vy,float r){
    float c=x*x+y*y-r*r;
    if(c<=0)return 0;
    float dot=x*vx+y*vy;
    if(dot>=0)return 2;
    float a=vx*vx+vy*vy,disc=dot*dot-a*c;
    return disc<0?2:c/(-dot+sqrtf(disc));
}

static inline int flight(World *w,Bolt *b){
    Campaign *d=&w->detail;
    // Fitted median for first, lethal Slingshot impacts from the linked match.
    float travel=(b->turret?1600.f:2300.f)/HZ;
    float elapsed=0;
    while(elapsed<1){
        float dist=fminf((1-elapsed)*travel,b->remaining);
        float dx=dist*b->vx,dy=dist*b->vy,fraction=dist/travel;
        float first=2;
        int id=-1,tree=-1;
        for(int i=0;i<w->n;i++){
            Enemy *e=w->enemies+i;
            float vx=e->x-e->old_x,vy=e->y-e->old_y;
            float t=intercept(b->x-e->old_x-elapsed*vx,b->y-e->old_y-elapsed*vy,
                              dx-fraction*vx,dy-fraction*vy,e->r+18);
            if(t<=1 && t<first && !visited(b,e->uid)){first=t;id=i;}
        }
        for(int i=0;i<d->nt;i++){
            Tree *p=d->tree+i;
            float t=intercept(b->x-p->x,b->y-p->y,dx,dy,40);
            if(t<=1 && t<first && !visited(b,p->uid)){first=t;tree=i;}
        }
        float used=fminf(1,first);
        b->x+=dx*used;b->y+=dy*used;
        b->remaining-=used*dist;
        elapsed+=used*fraction;
        if(first>1){
            if(b->remaining>.001f)return 1;
            if(!b->n && !b->turret)d->misses++;
            return 0;
        }
        if(!b->turret && !b->n){
            d->first_hits++;
            d->lag_sum+=(w->step-b->born+elapsed)/HZ;
        }
        int crit=!b->turret && draw(&d->crit_rng)<d->crit;
        float hit=b->damage*(1+.5f*crit);
        d->criticals+=crit;
        if(!b->turret)d->impacts++;
        if(tree>=0){
            Tree *p=d->tree+tree;
            b->visited[b->n]=p->uid;
            p->hp-=hit;
            if(p->hp<=0 || d->fell_tree){
                drop_food(w,p->x,p->y,draw(&d->rng)<.20f*d->luck);
                *p=d->tree[--d->nt];d->trees++;
            }
        }else{
            b->visited[b->n]=w->enemies[id].uid;
            if(crit && hit>=w->enemies[id].hp && w->hp<w->maxhp &&
               d->crit_heal>0 && draw(&w->healing_rng)<d->crit_heal){
                w->hp++;w->healed++;
            }
            Enemy *victim=w->enemies+id;
            // Approximate +15 Soldier and +8 shotgun knockback as one
            // displacement per target per tick. Apply after all pellet tests.
            if(w->soldier && !victim->elite && !b->turret){
                victim->push_x=23*b->vx;
                victim->push_y=23*b->vy;
            }
            fire(w,id,hit,0,b);
        }
        if(++b->n>=10 || w->finished)return 0;
        if(b->bounces>0 && point_bolt(w,b,w->reach)){
            b->bounces--;
        }else if(b->pierces>0 && b->remaining>0){
            b->pierces--;b->damage=fmaxf(1,roundf(d->pierce_scale*b->damage));
        }else return 0;
    }
    return 1;
}

static inline void fly_bolts(World *w){
    Campaign *d=&w->detail;
    // Resolve in launch order. A dead target is absent on later trajectories.
    int keep=0;
    for(int i=0;i<d->nb && !w->finished;i++){
        if(flight(w,d->bolts+i)){
            if(i!=keep)d->bolts[keep]=d->bolts[i];
            keep++;
        }
    }
    d->nb=keep;
    if(w->soldier)for(int i=0;i<w->n;i++){
        Enemy *e=w->enemies+i;
        e->x=clip(e->x+e->push_x,0,w->w);
        e->y=clip(e->y+e->push_y,0,w->h);
        e->push_x=e->push_y=0;
    }
}

static inline void campaign_objects(World *w){
    Campaign *d=&w->detail;
    if(d->nt<16 && draw(&d->rng)<d->tree_rate/HZ){
        d->tree[d->nt++]=(Tree){40+(w->w-80)*draw(&d->rng),40+(w->h-80)*draw(&d->rng),
                                10+2*w->wave,++d->uid};
    }
    if(w->step%HZ==0)
        for(int i=0;i<d->towers;i++)
            launch(w,d->tower_x[i],d->tower_y[i],620,d->tower_damage,0,1);
    if(w->step%(15*HZ)==0)
        for(int i=0;i<d->gardens;i++)
            drop_food(w,w->w*draw(&d->rng),w->h*draw(&d->rng),0);
}
