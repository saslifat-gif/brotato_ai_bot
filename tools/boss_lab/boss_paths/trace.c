// Demo inputs and read-only observer for the Streamer continuous campaign.
#include <stdio.h>
static float prior_loss[11];
static int pstep;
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
    printf("],\"income\":%d,\"still\":%d,\"turrets\":[",w->income,w->still);
    for(int k=0;k<d->towers;k++)printf("%s[%.0f,%.0f]",k?",":"",d->tower_x[k],d->tower_y[k]);
    printf("],\"cap\":%.0f,\"level\":%d}",w->maxhp,w->detail.level);
}
static void run(int wave,int seed,const float *rates){
    World w={0},entry={0};
    pstep=0;memset(prior_loss,0,sizeof(prior_loss));
    float row[STRIDE]={wave,2048,1536,1024,768,90,90,490,13,15,0.8,1};
    int sec=wave==20?90:60;
    row[19]=sec;row[20]=85;row[21]=1;row[22]=375;row[192]=4;row[193]=2;
    row[GUNS]=6;row[HORDE]=wave==15;
    for(int i=0;i<6;i++){
        float *g=row+GUNS+1+i*4;
        g[0]=wave==15?19:23;g[1]=20;g[2]=15;g[3]=i<3?2:3;
    }
    initialize(&w,row,1,seed,0);
    float options[]={0,22,32};campaign_start(&w,1,options);
    row[13]=row[16]=wave==15?0:wave==18?1:2;
    for(int i=0;i<row[13];i++){
        int kind=wave==18?7:9+i;
        float x=i?-610:650,y=i?370:-415,v=elite_speed[kind]/hypotf(x,y);
        float enemy[]={x,y,-x*v,-y*v,12000,kind==7?48:40,wave*2+1,0};
        float elite[]={i+1,kind,enemy[4],0,0,0,-x,-y,0,-1,0,0};
        memcpy(row+24+i*8,enemy,sizeof(enemy));memcpy(row+195+i*12,elite,sizeof(elite));
    }
    initialize(&entry,row,1,seed,0);
    float attr[16]={15,0,0,10},arrivals[2*HZ*90],out[14];
    for(int i=0;i<sec*HZ;i++){arrivals[2*i]=rates[i/(10*HZ)]/HZ;arrivals[2*i+1]=-1;}
    // Illustrative compact head, with persistence, collision risk and wall avoidance.
    float weights[9*35]={0};
    for(int a=0;a<9;a++){
        float *p=weights+a*35;
        p[0]=a?0:-1;p[6+a]=3.95f;
        p[1]=-1.3f*dx[a]-1.25f*dy[a];p[2]=-1.3f*dy[a]+1.25f*dx[a];
        p[15]=-6*dx[a];p[16]=-6*dy[a];p[21]=-14*dx[a];p[22]=-14*dy[a];
        p[27]=3*dx[a];p[28]=3*dy[a];p[29]=-80;p[30]=-48;p[31]=-10;
    }
    printf("{\"wave\":%d,\"seed\":%d,\"frames\":[",wave,seed);
    campaign_train(&w,1,&entry,attr,arrivals,weights,sec*HZ,out);
    printf("]}");
}
int main(void){
    printf("[");run(20,183,(float[]){1.5,4.5,5.1,3.7,5.2,5.2,5.2,5.2,5.2});
    printf(",");run(15,153,(float[]){6.3,11,15.3,23.5,36,36});
    printf(",");run(18,181,(float[]){3.2,5,5.4,8.1,8.9,8.9});printf("]");
}
