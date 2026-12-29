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
        printf("%s[%.0f,%.0f,%.0f,%d,%.0f,%d]",i?",":"",e->x,e->y,e->r,e->elite?w->elites[e->elite-1].kind:0,e->hp,e->uid);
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
        printf("%s[%.0f,%.0f,%.0f,%.3f,%.3f]",i?",":"",v->x,v->y,v->r,v->delay,atan2f(v->s,v->c));
    }
    printf("],\"extra\":[");
    Campaign *d=&w->detail;
    for(int i=0;i<d->nt;i++)printf("%s[%.0f,%.0f,0]",i?",":"",d->tree[i].x,d->tree[i].y);
    for(int i=0;i<d->nf;i++)printf("%s[%.0f,%.0f,1]",i+d->nt?",":"",d->food[i].x,d->food[i].y);
    printf("]}");
}
