// Isolated, shared observation encoder for expanded lanes and bridge replay.
// Volume variant: use the exact same geometry for branches and active lanes.
#include "gather.cpp"
static void target_state(const Lane& now, const Lane& start, float *y) {
    const auto& p=now.player;
    double enemy=0,shot=0,density=0;
    for(int j=0;j<now.ne;j++){
        auto &e=now.actors[now.live[j]];
        const auto &c=now.shape(now.live[j]).attack;
        const double gap=length(p.x+PLAYER_VOL.x-e.x-c.x,p.y+PLAYER_VOL.y-e.y-c.y)-c.r-PLAYER_VOL.r;
        enemy=high(enemy,clip(1-gap/300,0,1));
        density+=gap<125;
    }
    for(int j=0;j<now.nshot;j++){
        auto &e=now.shots[j];
        shot=high(shot,clip(1-length(p.x+PLAYER_VOL.x-e.x-SHOT_VOL.x,p.y+PLAYER_VOL.y-e.y-SHOT_VOL.y)/350,0,1));
    }
    y[0]=float((p.x-start.player.x)/600);
    y[1]=float((p.y-start.player.y)/600);
    y[2]=float(clip(low(p.x,now.p.width-p.x)/500,0,1));
    y[3]=float(clip(low(p.y,now.p.height-p.y)/500,0,1));
    y[4]=float(enemy);y[5]=float(shot);
    y[6]=float(low(density/8,1));
    y[7]=float(now.p.hp/high(1,now.p.maxhp));
    y[8]=float(low((now.kills-start.kills)/15.,1));
    y[9]=float(now.status==1);
    y[10]=float(now.damageTaken-start.damageTaken);
    y[11]=float(now.immune>0);
}

// Each action sees the same current state, queued events and RNG streams.
// Never call observe or the actual planner from the counterfactual copies.
API int labels(const Pool *p,int n,int phase,int stride,int *valid,float *out){
    if(!p || n<1 || n>p->n || stride<1 || !out || !valid)return -1;
    Lane *v=(Lane*)malloc(sizeof(Lane));
    if(!v)return -2;
    int err=0;
    for(int i=0;i<n && !err;i++){
        valid[i]=0;
        const auto &s=p->lanes[i];
        if(s.status || s.left<1.-1e-7 || (s.ticks+phase+i)%stride) continue;
        for(int a=0;a<9 && !err;a++){
            memcpy(v,&s,sizeof(Lane));
            for(int t=1;t<=24;t++){
                if(!v->status)v->advance(a,p->dirs);
                if(v->err){err=v->err;break;}
                if(t%6==0)target_state(*v,s,out+((i*9+a)*4+t/6-1)*12);
            }
        }
        valid[i]=1;
    }
    free(v);
    return err;
}

constexpr int GLOBAL=26, ACTION=6, EXTRA=GLOBAL+9*ACTION, FULL=WIDTH+EXTRA;
// Extra frame metadata: enemy [7]=hp [8]=charge [9]=major hp,
// pickup [6]=0 material, 1 fruit, 2 crate, 3 legendary. Attack indicators
// retain the original bridge layout. Never interpret a consumable as currency.
static void describe(float (*f)[10],int count,const double *dir,float *x,float *near,float *s){
    const auto *p=f[0];double px=p[0],py=p[1],speed=p[6];
    near[60]=s[15]/600;near[61]=s[16]/600;
    double best=1e20;
    for(int i=1;i<count;i++){
        const float *o=f[i];int kind=int(o[0]);
        double rx=o[1]-px,ry=o[2]-py,d=length(rx,ry);
        if(kind==1){
            s[17]++;if(o[8])s[18]++;
            if(d<best){best=d;s[19]=o[7];s[20]=o[6];}
        }else if(kind>=4){s[o[6]==0?21:o[6]==1?22:23]++;}
        else if(kind==3)s[24]++;
        if(d>1100||kind==2)continue;
        for(int a=0;a<9;a++){
            float *v=s+GLOBAL+a*ACTION;
            double ax=dir[2*a]*speed,ay=dir[2*a+1]*speed;
            if(kind>=4){
                if((s[14]>0 && rounded(-rx,-ry,0,0,ITEM_VOL,s[14])) || sq(o[3])+sq(o[4])>sq(750))continue;
                double t=clip((rx*ax+ry*ay)/(1+sq(ax)+sq(ay)),0,.42);
                double gap=length(rx-t*ax,ry-t*ay)-s[14];
                double reward=clip((d-s[14]-high(0,gap))/high(1,speed*.42),0,1)/(1+sq(high(0,gap)/110));
                int slot=o[6]==0?3:o[6]==1?4:5;
                v[slot]+=float(reward*(o[6]==3?1.6:1));
                continue;
            }
            if(kind!=1&&kind!=3)continue;
            double u=o[3]-ax,w=o[4]-ay;
            double t=clip(-(rx*u+ry*w)/(1+u*u+w*w),0,.46);
            double gap=length(rx+t*u,ry+t*w)-o[5]-21;
            if(kind==1){
                double danger=clip((75-gap)/75,0,1);
                v[0]=float(high(v[0],danger*o[6]));
                v[1]=float(high(v[1],danger*log1p(high(0,o[7]))));
                if(!o[8])continue;
                // Observable dash trajectory, not the simulator's future target/timing.
                // Stationary windups receive a proximity cue, not a fabricated hit.
                v[2]=float(high(v[2],high(danger,.35*clip(1-d/480,0,1))));
                for(int j=0;j<6;j++){
                    double time=(j+1)*STEP;
                    double dist=length(rx+time*u,ry+time*w)-o[5]-21;
                    auto &channel=x[24*a+j*4];
                    channel=float(high(channel,clip((65-dist)/85,0,1)));
                }
            }
        }
    }
    s[25]=float(high(0,s[13]-s[17]));
    for(int a=0;a<9;a++)for(int j=0;j<6;j++){
        float &h=s[GLOBAL+ACTION*a+2];h=float(high(h,x[24*a+j*4]));
    }
}
API int describe_live(float *f,int n,const double *dir,float *x,float *near,float *s){
    if(n<1||n>321)return -1;
    describe((float (*)[10])f,n,dir,x,near,s);return 0;
}
// Work only with the current roster, never queued spawns or future states.
static void pack(Lane &l){
    l.frame_data();
    const int olde=l.ne<120?l.ne:120, oldb=l.nshot<40?l.nshot:40;
    const int limit=l.ne<64?l.ne:64;
    auto &p=l.player;
    if(l.ne>64){
        for(int i=0;i<l.ne;i++){
            auto &a=l.actors[l.live[i]];double d=sq(a.x-p.x)+sq(a.y-p.y);
            int j=i<64?i:64;
            while(j && d<l.dist[j-1]){
                if(j<64){l.dist[j]=l.dist[j-1];l.indices[j]=l.indices[j-1];}j--;
            }
            if(j<64){l.dist[j]=d;l.indices[j]=i;}
        }
    }
    int majors=0;
    for(int j=0;j<limit;j++){
        auto &a=l.actors[l.live[l.ne>64?l.indices[j]:j]];
        float *o=l.frame[1+j];
        const auto &hit=l.shape(int(&a-l.actors)).attack;
        o[0]=1;o[1]=a.x+hit.x-PLAYER_VOL.x;o[2]=a.y+hit.y-PLAYER_VOL.y;o[3]=a.u;o[4]=a.v;o[5]=a.r?a.r:20;
        o[6]=a.damage;o[7]=a.hp;o[8]=float(a.charge&&a.stop>=0);
        o[9]=(a.elite||a.boss)?float(a.hp):0;majors+=o[9]>0;
    }
    l.c[3]=float(majors);
    memmove(l.frame+1+limit,l.frame+1+olde,oldb*sizeof(l.frame[0]));
    l.nf=1+limit+oldb;
    for(int j=0;j<l.nz && j<64;j++){
        const auto &z=l.zones[j];auto o=l.frame[l.nf++];
        o[0]=3;o[1]=z.x;o[2]=z.y-PLAYER_VOL.y;o[3]=z.u;o[4]=z.v;o[5]=z.circle?23:0;
        o[6]=z.angle;o[7]=high(0,z.on-l.phys);o[8]=z.off-high(l.phys,z.on);o[9]=0;
    }
    for(int i=0;i<l.np;i++){
        auto &a=l.loot[i];double d=sq(a.x-p.x)+sq(a.y-p.y);
        int j=i<32?i:32;
        while(j&&d<l.dist[j-1]){
            if(j<32){l.dist[j]=l.dist[j-1];l.indices[j]=l.indices[j-1];}j--;
        }
        if(j<32){l.dist[j]=d;l.indices[j]=i;}
    }
    for(int i=0;i<l.np&&i<32;i++){
        auto &a=l.loot[l.indices[i]];float *o=l.frame[l.nf++];
        o[0]=4;o[1]=a.x;o[2]=a.y;o[3]=a.u;o[4]=a.v;o[5]=16;
        o[6]=a.value<0?float(-a.value):0;o[0]+=o[6];o[7]=o[8]=o[9]=0;
    }
}
API void observe_plus(Pool *pool,int n,float *obs){
    for(int i=0;i<n;i++){
        auto &l=pool->lanes[i];float *row=obs+i*FULL;
        memset(row,0,sizeof(float)*FULL);if(l.status)continue;
        pack(l);auto &p=l.p;float *s=row+WIDTH;
        pool->cb.observe(l.frame[0],l.nf,l.c,row,row+1296,row+1360);
        s[0]=p.hp/high(1,p.maxhp);s[1]=p.maxhp;s[2]=p.armor;s[3]=p.dodge;
        s[4]=p.leech;s[5]=high(0,l.immune-l.phys);s[6]=l.ng;
        s[9]=l.ng?1e9f:0;
        for(int j=0;j<l.ng;j++){
            auto &g=l.guns[j];s[7]+=float(g.damage/l.ng);s[8]+=float(g.reach/l.ng);
            s[9]=float(low(s[9],g.cd));s[10]+=float(g.cd<=.001)/l.ng;
        }
        s[11]=p.attack+l.bonus;s[12]=p.wave;s[13]=l.ne;s[14]=p.pickup;
        s[15]=l.player.u;s[16]=l.player.v;
        describe(l.frame,l.nf,pool->dirs,row,row+1296,s);
    }
}
API void steer_plus(const Pool *p,int n,float *cost,const Style *cfg,const float *rows){
    for(int i=0;i<n;i++)if(!p->lanes[i].status)
        policy(p->lanes[i],p->dirs,cost+9*i,cfg[i],rows+i*FULL+1360);
}
// Final route compares individual pickup types; do not redirect toward new
// charge hazards, even if a path contains several drops.
static int revise(int planned,const float *s){
    const auto *start=s+GLOBAL+planned*ACTION;
    double best=0;int action=planned;
    for(int a=1;a<9;a++){
        const float *q=s+GLOBAL+a*ACTION;
        if(q[2]>start[2]+.06||q[0]>start[0]+.25)continue;
        double deficit=1-s[0];
        double score=1.8*deficit*(q[4]-start[4])+.85*(q[5]-start[5])
            +1.8*(start[2]-q[2])-.32;
        if(score>best){best=score;action=a;}
    }
    return action;
}
#include "fixtures.inc"
#include "motion_tests.inc"
#include "attack_tests.inc"
#include "cadence_tests.inc"
#include "probe.inc"
API int revise_live(int planned,const float *s){return revise(planned,s);}
API int plan_plus(Pool *pool,int n,float *cost,const float *draw,float *rec,int *out,
 const Route *routes,const float *weights,void(*set)(const float*),uint64_t *stats,uint64_t *audit,const float *obs){
    for(int i=0;i<n;i++){
        auto &l=pool->lanes[i];if(l.status)continue;
        set(weights+6*i);float *r=rec+4*i;
        int planned=l.decide(pool->cb,cost+9*i,draw+9*i,r);
        if(l.err)return l.err;
        audit[2*i]++;audit[2*i+1]+=planned!=int(r[0]);
        if(routes[i].reach>0)planned=select_move(l,pool->dirs,planned,int(r[0]),routes[i]);
        const float *s=obs+i*FULL+WIDTH;
        int action=collect_route(l,pool->dirs,planned,l.p.pickup,stats+5*i);
        if(s[GLOBAL+ACTION*action+2]>s[GLOBAL+ACTION*planned+2]+.06)action=planned;
        out[i]=revise(action,s);r[1]=float(out[i]);
    }
    return 0;
}
