// Isolated label generator. The same DLL creates, steps and copies these pools.
#include "../offline-roster-builds-v1/combat.cpp"

static void describe(const Lane& now, const Lane& start, float *y) {
    const auto& p=now.player;
    double enemy=0,shot=0,density=0;
    for(int j=0;j<now.ne;j++){
        auto &e=now.actors[now.live[j]];
        const double gap=length(p.x-e.x,p.y-e.y)-e.r-21;
        enemy=high(enemy,clip(1-gap/300,0,1));
        density+=gap<125;
    }
    for(int j=0;j<now.nshot;j++){
        auto &e=now.shots[j];
        shot=high(shot,clip(1-length(p.x-e.x,p.y-e.y)/350,0,1));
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
API int branches(const Pool *p,int n,int phase,int stride,int *valid,float *out){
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
                if(t%6==0)describe(*v,s,out+((i*9+a)*4+t/6-1)*12);
            }
        }
        valid[i]=1;
    }
    free(v);
    return err;
}
