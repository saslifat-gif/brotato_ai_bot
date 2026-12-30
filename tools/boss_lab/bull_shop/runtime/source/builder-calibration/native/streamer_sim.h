// Closest approach of a moving pair in one decision interval, in relative coordinates.
static inline float swept_distance(float x,float y,float endx,float endy){
    float vx=endx-x,vy=endy-y;
    float t=unit(-(x*vx+y*vy)/fmaxf(.00001f,vx*vx+vy*vy));
    return sq(x+t*vx)+sq(y+t*vy);
}
static inline int indicator_limit(const World *w){return w->detailed?64:32;}

static inline int shape_contact(const Indicator *p,float x,float y,float age){
    if(p->r>0)return sq(x)+sq(y-10)<sq(21+p->r);
    const float center[]={-115.5f,-64.5f,0,72,111.5f};
    const float half[]={30,79,136.5f,88.5f,44};
    const float height[]={17,15,14,12,9.5f};
    float u=clip(age/.03f,0,3.999f);
    int j=(int)u;u-=j;
    float along=x*p->c+y*p->s-(center[j]*(1-u)+center[j+1]*u);
    float across=y*p->c-x*p->s;
    return sq(fmaxf(0,fabsf(along)-(half[j]*(1-u)+half[j+1]*u)))+
           sq(fmaxf(0,fabsf(across)-(height[j]*(1-u)+height[j+1]*u)))<sq(21);
}

// Visible slash centers move even during the lead time. The animated
// hitbox sweeps along the heading for 120 ms once active.
static inline int indicator_step(World *w){
    int hit=0;float nearest=1e30f;
    w->warning=0;
    for(int i=w->n_indicators-1;i>=0;i--){
        Indicator *p=w->indicators+i;
        if(w->detailed && p->delay<=1.f/HZ && p->delay>=-p->duration){
            // Cover both partial ticks, including the last active fraction
            // before expiry. Interpolate the player as well as the attack.
            float start=fmaxf(0,p->delay),end=fminf(1.f/HZ,p->delay+p->duration);
            for(int j=0;j<=3;j++){
                float t=start+(end-start)*j/3;
                float x=w->previous_x+(w->x-w->previous_x)*t*HZ-p->x-p->vx*t;
                float y=w->previous_y+(w->y-w->previous_y)*t*HZ-p->y-p->vy*t;
                hit|=shape_contact(p,x,y,t-p->delay);
            }
        }
        p->x+=p->vx/HZ;p->y+=p->vy/HZ;p->delay-=1.f/HZ;
        if(p->delay < -p->duration){*p=w->indicators[--w->n_indicators];continue;}
        float x=w->x-p->x,y=w->y-p->y,d=x*x+y*y;
        if(d<nearest){
            nearest=d;w->wx=p->x;w->wy=p->y;
            w->warning=3+(int)ceilf(fmaxf(0,p->delay)*HZ);
        }
        if(!w->detailed && p->delay<=0)hit|=shape_contact(p,x,y,-p->delay);
    }
    return hit;
}
static inline void indicator_observation(World *w,float *o){
    int ids[10];float ds[10];int n=0;
    for(int i=0;i<w->n_indicators;i++){
        Indicator *p=w->indicators+i;
        float d=distance2(w,p->x,p->y);
        if(n==10 && d>=ds[9])continue;
        int j=n<10?n++:9;
        while(j && d<ds[j-1]){ds[j]=ds[j-1];ids[j]=ids[j-1];j--;}
        ds[j]=d;ids[j]=i;
    }
    for(int i=0;i<n;i++){
        Indicator *p=w->indicators+ids[i];float *a=o+732+10*i;
        a[1]=clip((p->x-w->x)/w->w,-1,1);a[2]=clip((p->y-w->y)/w->h,-1,1);
        if(!p->r){a[3]=p->c;a[4]=p->s;}
        a[5]=(p->r?2*p->r:273)/w->w;a[6]=(p->r?2*p->r:28)/w->h;
        a[7]=unit(p->delay/5);a[9]=p->delay<=0;
    }
}

// Colossus switched to the moving ring at 49.5 s left on wave 18,
// but some slower fights still had scattered pillars at 35.6 s left.
// Use observed HP for the transition and 35 s as a late fallback.
static inline int colossus_ring(float left,const Enemy *e,const Elite *b){
    return b->kind==7 && (left<=35 || (b->maxhp>0 && e->hp<=.60f*b->maxhp));
}

static inline int croc_late(float left,const Enemy *e,const Elite *b){
    return b->kind==1 && (left<30 || e->hp<.60f*b->maxhp);
}

// The first ring travels outwards. The second pattern places stationary
// pillars around the caster. Only the final phase uses ordinary bullets.
static inline void gargoyle_volley(World *w,Enemy *e,Elite *b,float left){
    if(left>56.2f)return;
    int bullets=left<=13.5f;
    int repeat=bullets?12:20;
    if(b->since<0)b->since=repeat/2;
    if(++b->since<repeat)return;
    b->since=0;
    if(bullets){
        // Only shots within 390 units were logged. Rate and angular
        // distribution are estimates, speed is directly observed.
        for(int j=0;j<4 && w->m<SH;j++){
            float a=6.2831853f*draw(&w->warning_rng);
            w->shots[w->m++]=(Shot){e->x,e->y,350*cosf(a),350*sinf(a),17};
        }
        return;
    }
    int ring=left>29.f;
    for(int j=0;j<(ring?20:25) && w->n_indicators<indicator_limit(w);j++){
        float a=6.2831853f*(ring?j/20.f:draw(&w->warning_rng));
        float c=cosf(a),s=sinf(a);
        float r=ring?150:400*sqrtf(draw(&w->warning_rng));
        float x=e->x+c*r,y=e->y+s*r;
        if(!ring && (x<0 || y<0 || x>w->w || y>w->h))continue;
        float speed=ring?375:0;
        w->indicators[w->n_indicators++]=(Indicator){
            x,y,speed*c,speed*s,c,s,.55f,.14f,23};
    }
}

// Croc and the last Monk phase both leave ten stationary pillars
// around the position just before release.
static inline void pillar_circle(World *w,float delay){
    for(int j=0;j<10 && w->n_indicators<indicator_limit(w);j++){
        float a=j*6.2831853f/10;
        w->indicators[w->n_indicators++]=(Indicator){
            w->previous_x+250*cosf(a),w->previous_y+250*sinf(a),0,0,1,0,delay,.14f,23};
    }
}

static inline void monk_volley(World *w,Elite *b,float left,const Enemy *e){
    // Back-projected 400-unit/s shots cluster at 48.37, 46.68,
    // 45.00 ... 29.90 seconds left. Slow legs bracket the fast one.
    // Anchor each interval to the initial wave clock. A recorded pillar
    // takes precedence over an estimated release at the same tick.
    int ring_tick=w->step+(int)floorf((18.6f-w->life)*HZ);
    if(ring_tick>=0){
        if(b->since<0){
            if(ring_tick%34)return;
        }else if(++b->since<34)return;
        if(w->step==1 && w->n_indicators){b->since=0;return;}
        b->since=0;
        pillar_circle(w,.55f);
        return;
    }
    int tick=w->step+(int)floorf((48.4f-w->life)*HZ);
    if(tick<0 || tick%40 || left<29.5f)return;
    float heading=atan2f(w->previous_y-e->y,w->previous_x-e->x);
    for(int j=0;j<6 && w->m<SH;j++){
        float a=heading+2*draw(&w->effect_rng)-1;
        w->shots[w->m++]=(Shot){e->x,e->y,400*cosf(a),400*sinf(a),17};
    }
}

static inline int rhino_late(float left,float fraction){
    return left<=32 || fraction<.65f;
}

static inline void rhino_volley(World *w,const Enemy *e,const Elite *b,int late){
    // A moving emitter leaves parallel lines of bullets during a dash.
    // The two observed early headings differ by 2 rad, later by 4/3.
    if(b->phase!=2 || b->age%6)return;
    float heading=atan2f(e->vy,e->vx);
    int last=late?3:1;
    for(int j=-last;j<=last && w->m<SH;j+=2){
        float a=heading+j*(late?2.f/3:1.f);
        w->shots[w->m++]=(Shot){e->x,e->y,600*cosf(a),600*sinf(a),17};
    }
}

// Forecast unseen future volleys using observed counts and spacing. Already
// visible shapes, if recorded, are loaded directly instead of resampled.
static inline void elite_volley(World *w,Enemy *e,Elite *b){
    int k=b->kind;
    // Successive logged Invoker activations are multiples of about
    // 1.39 seconds. The heavier volley first appears near 75% health.
    int wide=k==5 && (e->hp<=.75f*b->maxhp || w->life-w->step/(float)HZ<=67.5f);
    float left=w->life-w->step/(float)HZ;
    int ring=colossus_ring(left,e,b);
    if(k==9){monk_volley(w,b,left,e);return;}
    if(k==3){rhino_volley(w,e,b,rhino_late(left,e->hp/fmaxf(1,b->maxhp)));return;}
    int repeat=k==2?39:k==6?33:k==5?33:k==7?(ring?21:32):k==8?48:0;
    if(b->since>=0)b->since++;
    int charge=k==1 && b->phase==2 && b->age==0;
    if(!charge && (!repeat || (b->since<0 ? w->step<repeat/2 : b->since<repeat)))return;
    if(w->step==1 && w->n_indicators)return;
    b->since=0;
    if(charge && croc_late(left,e,b)){
        pillar_circle(w,.52f);
        return;
    }
    int pillars=k==5 || k==7;
    int n=pillars?(ring?18:k==7?32:wide?30:10):charge?2:k==2?6:4;
    float direction=atan2f(w->y-e->y,w->x-e->x);
    for(int j=0;j<n && w->n_indicators<indicator_limit(w);j++){
        float a=direction+(charge?(j-.5f)*1.2f:k==2?(j-2.5f)*.44f:0);
        float c=cosf(a),s=sinf(a),angle=j*6.2831853f/n;
        float radius=charge?0:175;
        if(ring){
            // Eighteen evenly spaced pillars translate as one circle.
            // Its velocity points from Colossus toward the cast location.
            radius=200;
        }else if(pillars){
            angle=draw(&w->warning_rng)*6.2831853f;
            float spread=k==7?550:wide?470:265;
            radius=j?spread*sqrtf(draw(&w->warning_rng)):0;
            if(k==7){
                float heading=6.2831853f*draw(&w->warning_rng);
                c=cosf(heading);s=sinf(heading);
            }
        }
        float x=(charge?e->x:w->x)+radius*cosf(angle);
        float y=(charge?e->y:w->y)+radius*sinf(angle);
        float speed=ring?300:k==7?150:pillars?0:charge?700:k==2?600:k==8?650:0;
        w->indicators[w->n_indicators++]=(Indicator){x,y,speed*c,speed*s,c,s,
            pillars?.55f:.48f,pillars?.14f:.12f,pillars?23:0};
    }
}

static const float elite_speed[]={0,350,250,250,300,200,200,300,250,350,350};
// Approach, wind-up and locked velocity are measured in 24 Hz decision
// intervals. Timers are initialized from prior observations only.
static inline void elite_motion(World *w,Enemy *e,Elite *b){
    float speed=elite_speed[b->kind]-b->slow;
    float left=w->life-w->step/(float)HZ;
    float fraction=e->hp/fmaxf(1,b->maxhp);
    if(b->kind==10){
        // About 30 seconds traversing the map, 15 seconds pursuing the
        // player, then slower motion alternating pursuit and straight legs.
        int chase=left<=29 && (left>13.5f || distance2(w,e->x,e->y)>sq(600));
        speed*=left>29?1.f:left>13.5f?.75f:.6f;
        float norm=sqrtf(sq(e->vx)+sq(e->vy));
        if(chase || norm<25)aim(e,w,speed);
        else{
            e->vx*=speed/norm;e->vy*=speed/norm;
            if(e->x<90 || e->x>w->w-90)e->vx=copysignf(fabsf(e->vx),w->w*.5f-e->x);
            if(e->y<90 || e->y>w->h-90)e->vy=copysignf(fabsf(e->vy),w->h*.5f-e->y);
        }
        b->phase=0;e->timer=0;
        gargoyle_volley(w,e,b,left);
        return;
    }
    int approach=0,wind=0,dash=0;
    float boost=0;
    switch(b->kind){
        case 1:
            if(croc_late(left,e,b)){approach=16;wind=10;dash=12;boost=1000;}
            else{approach=5;wind=5;dash=15;boost=600;}
            break;
        case 2: if(b->dashed || left<=30 || fraction<.6f){
                    approach=32;wind=9;dash=17;boost=800;}
                break;
        case 3:
            if(rhino_late(left,fraction)){approach=23;wind=10;dash=10;boost=1000;}
            else{approach=40;wind=10;dash=24;boost=900;}
            break;
        case 4: approach=47;wind=19;dash=12;boost=750;break;
        case 9:
            speed*=left>48.4f?1.f:left>29.5f?.5f:left>19?1.25f:.5f;
            break;
    }
    if(b->phase==3){b->phase=0;b->age=0;}
    else if(b->phase==2 && ++b->age>=dash){
        b->age=0;b->phase=0;b->dashed=1;
    }else if(b->phase==1 && ++b->age>=wind){
        if(dash){
            b->phase=2;b->age=0;b->dashed=1;
            float f=scale(b->ax,b->ay,speed+boost);
            e->vx=f*b->ax;e->vy=f*b->ay;
        }else{b->phase=0;b->age=0;}
    }else if(b->phase==0 && approach && ++b->age>=approach &&
             distance2(w,e->x,e->y)<sq(b->kind==1 || (b->kind==3 && dash==10)?500:760)){
        b->phase=1;b->age=0;b->ax=w->previous_x-e->x;b->ay=w->previous_y-e->y;
    }
    // Colossus keeps traversing the field through the last 15 s.
    int straight=colossus_ring(left,e,b) || b->kind==9;
    if(straight && b->phase==0 && sq(e->vx)+sq(e->vy)>sq(50)){
        if(b->kind==9){
            float f=scale(e->vx,e->vy,speed);
            e->vx*=f;e->vy*=f;
        }
        if(e->x<48 || e->x>w->w-48)e->vx=copysignf(fabsf(e->vx),w->w*.5f-e->x);
        if(e->y<48 || e->y>w->h-48)e->vy=copysignf(fabsf(e->vy),w->h*.5f-e->y);
    }else if(b->phase==0){
        // The measured heading follows the prior player location. Use the
        // previous velocity for the first fraction of a decision interval.
        float x=w->previous_x-e->x,y=w->previous_y-e->y;
        float f=scale(x,y,speed);
        float memory=sq(e->vx)+sq(e->vy)>sq(550)?0:.30f;
        e->vx=memory*e->vx+(1-memory)*x*f;
        e->vy=memory*e->vy+(1-memory)*y*f;
    }
    if(b->phase==1)e->vx=e->vy=0;
    e->timer=b->phase==2?-1:0;
    elite_volley(w,e,b);
}

// The compact actor shares class 7 between several enemies. The recorded
// radii distinguish flies and junkies from the smaller fin aliens.
static inline int is_fly(const World *w,const Enemy *e){
    return e->type==7 && (w->wave==11 || (w->wave==13 && e->r==14));
}
static inline int is_junkie(const World *w,const Enemy *e){
    return e->type==7 && (w->wave==14 || w->wave==15) && e->r==20;
}
static inline int crowded_horde(const World *w){
    return w->horde && (w->wave==14 || w->wave==15);
}
static inline int is_tentacle(const World *w,const Enemy *e){
    return e->type==3 && (w->wave==19 || ((w->wave==12 || w->wave==13 ||
           w->wave==15) && e->r>20 && e->r<21.5f));
}

// Model a single delayed sweep near its initially observed target. Carry
// only the warning center in the compact actor. No live action is supplied.
static inline int streamer_warning(World *w){
    if(w->warning==0){
        w->pending_warning=0;
        float a=6.2831853f*draw(&w->warning_rng);
        w->ux=cosf(a); w->uy=sinf(a);
        w->wx=clip(w->x+.14f*w->vx+140*(draw(&w->warning_rng)-.5f),0,w->w);
        w->wy=clip(w->y+.14f*w->vy+140*(draw(&w->warning_rng)-.5f),0,w->h);
        w->warning=9;
        return 0;
    }
    if(--w->warning>3 || !w->warning)return 0;
    float x=w->x-w->wx,y=w->y-w->wy;
    float along=x*w->ux+y*w->uy+60*(w->warning-2);
    float across=x*w->uy-y*w->ux;
    float half=w->warning==2?136.5f:81.f;
    return sq(fmaxf(0,fabsf(along)-half))+sq(fmaxf(0,fabsf(across)-14))<sq(21);
}

#include "streamer_roster.h"

static inline int target(World *w,float x,float y,float range,int exclude,int previous){
    float best=sq(range);
    int id=-1;
    for(int i=0;i<w->n;i++){
        Enemy *e=w->enemies+i;
        float d=sq(e->x-x)+sq(e->y-y);
        if(i!=exclude && i!=previous && d<best){best=d;id=i;}
    }
    return id;
}

static inline int pierce_target(World *w,float x,float y,float vx,float vy,int exclude,int previous){
    float norm=scale(vx,vy,1);
    vx*=norm;vy*=norm;
    float nearest=510;
    int target_id=-1;
    for(int i=0;i<w->n;i++){
        if(i==exclude || i==previous)continue;
        Enemy *e=w->enemies+i;
        float ax=e->x-x,ay=e->y-y,dot=ax*vx+ay*vy;
        if(dot>0 && dot<nearest && fabsf(ax*vy-ay*vx)<e->r+10){
            nearest=dot;target_id=i;
        }
    }
    return target_id;
}

static inline void apply_slow(World *w,Enemy *e){
    if(e->elite){
        Elite *b=w->elites+e->elite-1;
        float base=elite_speed[b->kind];
        b->slow=fminf(.2f*base,b->slow+base*w->slow_on_hit);
    }else if(e->type!=2){
        // Preserve a dash's committed direction. Slow the next approach
        // and cap cumulative reduction at the observed 20 percent.
        float base=e->speed+e->slow;
        float change=fmaxf(0,fminf(w->slow_on_hit*base,.2f*base-e->slow));
        if((e->type==4 || is_fly(w,e)) && e->timer>=0){
            float fraction=1-change/fmaxf(e->speed,1);
            e->vx*=fraction;e->vy*=fraction;
        }
        e->slow+=change;e->speed-=change;
    }
}

static inline void drop_food(World *w,float x,float y,int crate){
    Campaign *d=&w->detail;
    if(d->nf<64)d->food[d->nf++]=(Food){x,y,crate,0};
}

static inline void fire(World *w,int id,float hit,float bounces,const Bolt *bolt){
    int jumps=(int)bounces;
    if(bounces>jumps && draw(&w->combat_rng)<bounces-jumps)jumps++;
    int previous=-1;
    float from_x=w->x,from_y=w->y;
    int limit=bolt?0:jumps+w->pierce;
    for(int bounce=0;bounce<=limit && id>=0;bounce++){
        Enemy *e=w->enemies+id;
        float x=e->x,y=e->y;
        // Reward immediate pressure on targets that outlast this horizon.
        // A near-dead enemy only contributes its remaining health.
        float effective=fminf(hit,fmaxf(e->hp,0));
        e->received+=effective;
        w->dealt+=effective;
        // Credit hits on a specific attacker, including a ricochet that
        // reaches a different shooter. Never use the last global source.
        if(e->elite || e->targeting_until>=w->step || e->timer<0 ||
           (e->type==3 && e->timer<=12 && distance2(w,x,y)<sq(640)))
            w->threat_damage+=effective;
        e->hp-=hit;
        // Slingshot hits in dense rosters commonly match a whole weapon
        // hit even after a ricochet. Only the subsequent pierces decay.
        if(bounce>=jumps)hit*=.8f;
        if(e->hp>0 && w->slow_on_hit>0)apply_slow(w,e);
        // One chance per landed weapon hit, including delayed ricochets.
        // Limit healing to one point per 100 ms, rounded to the next arena tick.
        if((!bolt || !bolt->turret) && w->hp<w->maxhp && w->step>=w->next_heal && w->steal>0 && draw(&w->healing_rng)<w->steal){
            float gain=fminf(1,w->maxhp-w->hp);
            w->hp+=gain; w->healed+=gain; w->next_heal=w->step+.1f*HZ;
        }
        if(!e->elite && is_fly(w,e) && !e->timer && w->m<SH){
            // Slow shots are already visible next to wounded living flies.
            // Approximate the gap between their emissions with half a second.
            float a=6.2831853f*draw(&w->effect_rng);
            w->shots[w->m++]=(Shot){x,y,200*cosf(a),200*sinf(a),17};
            e->targeting_until=w->step+HZ;
            e->timer=HZ/2;
        }
        if(e->hp<=0){
            w->kills++;
            w->finished_damage+=e->received;
            if(is_junkie(w,e) && w->m<SH){
                float a=6.2831853f*draw(&w->effect_rng);
                w->shots[w->m++]=(Shot){x,y,500*cosf(a),500*sinf(a),17};
            }
            if(e->elite && w->campaign && --w->remaining_bosses==0 && w->wave==20)
                w->finished=1;
            if(w->detailed){
                if(e->elite)drop_food(w,x,y,1);
                else if(draw(&w->detail.rng)<w->detail.fruit_rate)
                    drop_food(w,x,y,draw(&w->detail.rng)<.04f*w->detail.luck);
            }
            // Streamer gets half the normal drop rate. Each double consumes
            // one carried material. Use independent combat and economy RNGs.
#ifdef BULL_ARENA
            float drop=w->horde?.5f:1.f;
#else
            float drop=(w->horde?.5f:1.f)*(w->soldier?1.f:.5f);
#endif
            if(draw(&w->material_rng)<drop){
                int instant=draw(&w->pickup_rng)<w->attract;
                if(instant || w->l<MAT){
                    int extra=w->bank>0;
                    w->bank-=extra;
                    int value=1+extra;
                    if(w->detailed && w->detail.double_drop>0 && draw(&w->detail.rng)<w->detail.double_drop)
                        value*=2;
                    w->generated+=value;
                    if(instant){
                        w->wallet+=value;
                        w->collected+=value;
                    }else w->coins[w->l++]=(Coin){x,y,value,(int)w->kills};
                }else w->overflow++; // Carry only to the following wave.
            }
            *e=w->enemies[--w->n];
            if(previous==w->n)previous=id;
            id=-1;
        }else if(!w->soldier && !e->elite && e->timer>=0){
            // Approximate the displacement of an ordinary target on impact.
            // Sustained fire also suppresses Pursuer acceleration. The
            // 120 floor approximates the slowest measured pursuit pace.
            if(e->type==2 && w->wave>=11)e->speed=fmaxf(120*w->enemy_scale,e->speed-10);
            float dx=x-w->x,dy=y-w->y,push=scale(dx,dy,bounce?12:22);
            if(bolt){dx=bolt->vx;dy=bolt->vy;push=scale(dx,dy,bolt->n?12:22);}
            e->x=clip(x+dx*push,0,w->w);
            e->y=clip(y+dy*push,0,w->h);
        }
        if(bounce<limit){
            // Prefer a fresh target over repeatedly bouncing between a
            // nearby pair of bosses while a crowd is in reach.
            // Use the recorded attack range as the effective radius for
            // a ricochet. No saved target outside this radius can be reused.
            int next=bounce<jumps?target(w,x,y,w->reach,id,previous):
                                  pierce_target(w,x,y,x-from_x,y-from_y,id,previous);
            if(bounce<jumps && next<0 && previous>=0 && sq(w->enemies[previous].x-x)+sq(w->enemies[previous].y-y)<sq(w->reach))
                next=previous;
            from_x=x;from_y=y;
            previous=id;
            id=next;
        }
    }
}

#include "streamer_flight.h"
#include "soldier.h"

static inline void streamer_step(World *w,int moving){
    if(w->detailed)campaign_objects(w);
    // Estimated from 78 recorded contacts. The actor spent about 2.5 s
    // within 500 world units of the likely healer per recorded contact.
    if(w->healing_turrets && --w->turret_clock==0){
        w->turret_clock=60;
        for(int i=0;i<w->healing_turrets;i++)if(distance2(w,w->turret_x[i],w->turret_y[i])<sq(500)){
            float gain=clip(w->maxhp-w->hp,0,3);
            w->hp+=gain;w->healed+=gain;
        }
    }
    if(w->soldier){
        soldier_step(w,moving);
        return;
    }
    if(moving)w->still=0;
    else if(++w->still==HZ){
        int credit=(int)clip(floorf((w->cash+w->wallet)*.03f),1,25);
        w->wallet+=credit;w->income+=credit;w->still=0;
    }
    float money=w->cash+w->wallet;
    w->speed=fmaxf(140,w->base_speed-4.5f*(floorf(money/30)-floorf(w->cash/30)));
    float hit=w->blast*(moving?1.f:1.f/1.4f)*fmaxf(.1f,1-(floorf(money/15)-floorf(w->cash/15))*.01f);
    float period_scale=moving?1.f:1.4f;
    if(w->campaign){
        // Campaign guns store unmodified damage and period. Add Streamer's
        // moving bonus to the other stats, then apply the wallet penalty.
        float bonus=moving?40:0;
        hit=w->blast*fmaxf(.1f,1+(bonus+w->damage_pct-floorf(money/15))*.01f);
        period_scale=100.f/fmaxf(10,100+bonus+w->attack_pct);
    }
    // A weapon can wait ready while no enemy is in range. Several can
    // fire in the same frame. Old snapshots have just the shared clock.
    for(int j=0;j<(w->guns?w->guns:1);j++){
        Gun *g=w->gun+j;
        float *remaining=w->guns?&g->remaining:&w->cool;
        if(--*remaining>0)continue;
        if(w->detailed){
            Campaign *d=&w->detail;
            float x=w->x+d->gun_x[j],y=w->y+d->gun_y[j];
            if(launch(w,x,y,w->reach+50,hit*g->damage,(int)g->bounces,0))
                *remaining+=fmaxf(1,g->period*period_scale+draw(&d->gun_rng));
            else *remaining=0;
            continue;
        }
        int id=target(w,w->x,w->y,w->reach+75,-1,-1);
        if(id<0){*remaining=0;continue;}
        *remaining+=(w->guns?g->period:w->period)*period_scale;
        fire(w,id,hit*(w->guns?g->damage:1),w->guns?g->bounces:w->bounces,NULL);
        if(w->finished)return;
    }
}
