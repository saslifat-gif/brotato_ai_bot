#include "../../mpc/plan.c"
static float elite_hp(World *w){
    float h=0;
    for(int i=0;i<w->n;i++)if(w->enemies[i].elite)h+=w->enemies[i].hp;
    return h;
}
static int crowd(World *w,float r){
    int n=0;
    for(int i=0;i<w->n;i++)n+=distance2(w,w->enemies[i].x,w->enemies[i].y)<sq(r);
    return n;
}
static void read_bull(World *w,float *x){
    float nearest[6]={1e9f,1e9f,1e9f,1e9f,1e9f,1e9f};
    for(int j=0;j<w->n;j++){
        Enemy *e=w->enemies+j;
        float d=distance2(w,e->x,e->y);
        if(d>=nearest[5])continue;
        int k=5;
        while(k>0&&d<nearest[k-1]){
            nearest[k]=nearest[k-1];
            memcpy(x+k*6,x+(k-1)*6,6*sizeof(float));k--;
        }
        nearest[k]=d;
        float *p=x+k*6;
        p[0]=(e->x-w->x)/500;p[1]=(e->y-w->y)/500;
        p[2]=unit(e->hp/(2*w->blast));p[3]=unit(e->damage/35);
        p[4]=unit(e->r/64);p[5]=e->elite!=0;
    }
    x[36]=w->blast/350;x[37]=w->hp/w->maxhp;x[38]=unit(w->immune/10.f);
    x[39]=w->regen/10;x[40]=unit(crowd(w,w->radius)/15.f);
    x[41]=w->armor/40;x[42]=w->vx/600;x[43]=w->vy/600;
    x[44]=w->wave/20.f;x[45]=w->radius/500;
    x[46]=w->remaining_bosses>0;x[47]=unit(w->n_indicators/6.f);
}
// Training targets for nine constant-action trajectories, observed every 250 ms.
static void label(World *w,Env *e,float *out){
    float hp=elite_hp(w);
    for(int a=0;a<9;a++){
        World v=*w;
        for(int j=0;j<24;j++){
            if(active(&v)){
                if(j)prepare(&v,e);
                advance(&v,a);
            }
            if(j%6!=5)continue;
            float *r=out+a*32+(j/6)*8;
            r[0]=unit((v.detail.volleys-w->detail.volleys)/3.f);
            r[1]=unit((v.kills-w->kills)/12.f);
            r[2]=unit((v.dealt-w->dealt)/1500.f);
            r[3]=unit((hp-elite_hp(&v))/1000.f);
            r[4]=unit((v.lost-w->lost)/30.f);
            r[5]=v.escape.contact_ticks>w->escape.contact_ticks;
            r[6]=unit(crowd(&v,220)/10.f);
            r[7]=v.hp<=0;
        }
    }
}
__declspec(dllexport) void attack_data(float *x,float *out){
    for(int i=0;i<count;i++){
        World *w=&env[i].state;
        if(!active(w))continue;
        read_bull(w,x+48*i);
        if(out && w->step+24<=w->life*HZ)label(w,env+i,out+i*9*32);
    }
}
// Compare the defensive MPC move with safe trajectories. Execute one tick.
static const float *forecast;
static float audit[6];
__declspec(dllexport) void attack_forecast(const float *f){forecast=f;}
__declspec(dllexport) void attack_trace(float *out){memcpy(out,audit,sizeof audit);}
// Shared opening: approach a nearby enemy during safe recovery windows.
static int opening_action(World *w,int base){
    if(w->hp<.75f*w->maxhp||w->immune>2||w->n_indicators)return base;
    Enemy *e=NULL;
    float nearest=1e9f;
    for(int j=0;j<w->n;j++){
        Enemy *b=w->enemies+j;
        float d=distance2(w,b->x,b->y);
        if(d<nearest){nearest=d;e=b;}
    }
    if(!e||e->damage*15/(15+w->armor)>w->hp*.35f)return base;
    float best=0;int a=base;
    for(int i=1;i<9;i++){
        float v=dx[i]*(e->x-w->x)+dy[i]*(e->y-w->y);
        if(v>best){best=v;a=i;}
    }
    return a;
}
static int trade(World *w,int base,int first,int i,int proposed);
static int combat(World *w,int proposed,int first,int i){
    if(first)memset(audit,0,sizeof audit);
    if(w->wave<=10)return opening_action(w,proposed);
    int base=plan(w,proposed,first);
    if(!forecast)return base;
    return trade(w,base,first,i,proposed);
}
#define move_mpc move_attack
#define plan(w,a,first) combat(w,a,first,i)
#include "../../mpc/step.inc"
#undef plan
#undef move_mpc
// Estimate a paid contact, avoiding shots and telegraphs. Compare the projected
// cluster with the number of targets likely to survive the first explosion.
static float value(const float *p,float caution){
    const float *v=p+24;
    return 4*v[1]+1.2f*v[2]+3*v[3]-caution*(4*v[4]+1.6f*v[6]+12*v[7]);
}
static int trade(World *w,int base,int first,int i,int proposed){
    if(w->immune>1||w->hp<.74f*w->maxhp||!w->n||w->n_indicators||
       w->step+24>w->life*HZ)return base;
    float caution=1+2*unit(1-w->hp/w->maxhp);
    const float *f=forecast+9*32*i;
    float prior=value(f+32*base,caution);
    int chosen=base;float best=.18f,record[9],audit_data[6];
    for(int a=0;a<9;a++){
        if(a==base)continue;
        float vx=dx[a]*w->speed,vy=dy[a]*w->speed;
        float t=.40f;
        Enemy *body=NULL;
        for(int j=0;j<w->n;j++){
            Enemy *e=w->enemies+j;
            float eta=closing_time(e->x-w->x,e->y-w->y,e->vx-vx,e->vy-vy,21+e->r);
            if(eta<t){body=e;t=eta;}
        }
        if(!body||body->elite)continue;
        float loss=ceilf(body->damage*15/(15+w->armor));
        if(w->hp-loss<.57f*w->maxhp || w->hp<3*loss)continue;
        float x=w->x+t*vx,y=w->y+t*vy;
        if(x<65||y<65||x>w->w-65||y>w->h-65)continue;
        int unsafe=0;
        for(int j=0;j<w->m;j++){
            Shot *b=w->shots+j;
            if(closing_time(b->x-w->x,b->y-w->y,b->vx-vx,b->vy-vy,26+b->r)<t+.05f){unsafe=1;break;}
        }
        if(unsafe)continue;
        int kills=0,strong=0,elite=0;
        for(int j=0;j<w->n;j++){
            Enemy *e=w->enemies+j;
            float d=sq(e->x+t*e->vx-x)+sq(e->y+t*e->vy-y);
            if(d>sq(w->radius+e->r))continue;
            if(e->elite)elite++;
            if(e->hp<=w->blast)kills++;
            else if(d<sq(130+e->r))strong++;
        }
        if(kills<2&&!elite)continue;
        const float *p=f+32*a;
        float score=.45f*fminf(kills,9)+1.05f*elite-.65f*strong-.7f*t
            -caution*.35f*loss/fmaxf(w->regen,1)+.85f*(value(p,caution)-prior);
        if(score>best){
            best=score;chosen=a;
            float r[]={last_plan[0],a,a,prior,score,.5f*(w->x+x),.5f*(w->y+y),x,y};
            float z[]={base+1,kills,loss,p[25]*12,score,p[28]*30};
            memcpy(record,r,sizeof record);memcpy(audit_data,z,sizeof audit_data);
        }
    }
    if(chosen!=base){
        if(first){memcpy(last_plan,record,sizeof record);memcpy(audit,audit_data,sizeof audit_data);}
        changed+=(chosen!=proposed)-(base!=proposed);
    }
    return chosen;
}
