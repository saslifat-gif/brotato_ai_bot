#include <stdlib.h>
typedef struct {World state,entry; int wait_until,stopped,payments; float weights[315],rates[9];} Env;
static Env *env;
static int count;
int width(void){return STRIDE;}
void start(int n,int *seeds,float *row,float *enemy,float *options,float *attributes,float *rates){
    free(env);count=n;env=calloc(n,sizeof(Env));if(!env)abort();
    for(int i=0;i<n;i++,row+=STRIDE,enemy+=STRIDE,options+=3,attributes+=16,rates+=9){
        Env *e=env+i;
        World *w=&e->state;
        initialize(w,row,1,seeds[i],0);
        initialize(&e->entry,enemy,1,seeds[i],0);
        campaign_start(w,1,options);
        memcpy(e->rates,rates,9*sizeof(float));
        /*demo*/
        int ticks=(int)(w->life*HZ);
        Campaign *d=&w->detail;
        /*init*/
    }
    pstep=0;memset(prior_loss,0,sizeof(prior_loss));
}
static int active(World *w){return w->hp>0 && !w->finished && w->step<(int)(w->life*HZ);}
static void prepare(World *w,Env *e){
    w->spawn=e->rates[w->step/(10*HZ)]/HZ;
    w->detail.birth_slot=-1;
    if(w->step==36)campaign_encounter(w,1,&e->entry);
}
void result(float *r,float *d){
    for(int i=0;i<count;i++,r+=METRICS,d+=8){
        World *w=&env[i].state;
        measure(w,(int)(HZ*w->life),r);
        d[0]=w->detail.level;d[1]=w->detail.xp;d[2]=w->detail.crates;
        d[3]=w->remaining_bosses;d[4]=w->finished;d[5]=w->tracked;
        d[6]=w->maxhp;d[7]=w->step;
    }
}
// Six successive intervals per move. Only use visible objects and current velocities.
// Feature order per interval: attack proximity, shot proximity, body proximity, wall.
static void features(World *w,float *X){
    for(int a=0;a<9;a++){
        float vx=dx[a]*w->speed,vy=dy[a]*w->speed,x=w->x,y=w->y;
        for(int k=0;k<6;k++,X+=4){
            float t=k/(float)HZ,dt=1.f/HZ;
            float nx=clip(x+(k?vx:(1-w->lag)*vx+w->lag*w->vx)*dt,24,w->w-24);
            float ny=clip(y+(k?vy:(1-w->lag)*vy+w->lag*w->vy)*dt,36,w->h-12);
            float warning=0,bullet=0,body=0;
            for(int j=0;j<w->n_indicators;j++){
                Indicator *p=w->indicators+j;
                float s=fmaxf(0,p->delay-t),end=fminf(dt,p->delay+p->duration-t);
                if(s>end)continue;
                float rx=x-p->x-p->vx*t,ry=y-p->y-p->vy*t;
                float ux=(nx-x)*HZ-p->vx,uy=(ny-y)*HZ-p->vy;
                if(p->r>0){
                    float d=sqrtf(swept_distance(rx+s*ux,ry+s*uy-10,rx+end*ux,ry+end*uy-10));
                    warning=fmaxf(warning,unit(.65f+(21+p->r-d)/90));
                }else{
                    for(int h=0;h<4;h++){
                        float sec=s+(end-s)*h/3;
                        if(shape_contact(p,rx+ux*sec,ry+uy*sec,t+sec-p->delay))warning=1;
                    }
                }
            }
            for(int j=0;j<w->m;j++){
                Shot *b=w->shots+j;
                float bx=b->x+t*b->vx,by=b->y+t*b->vy;
                float d=sqrtf(swept_distance(bx-x,by-y,bx+b->vx*dt-nx,by+b->vy*dt-ny));
                bullet=fmaxf(bullet,unit(.65f+(21+b->r-d)/90));
            }
            for(int j=0;j<w->n;j++){
                Enemy *b=w->enemies+j;
                float bx=b->x+t*b->vx,by=b->y+t*b->vy;
                float d=sqrtf(swept_distance(bx-x,by-y,bx+b->vx*dt-nx,by+b->vy*dt-ny));
                body=fmaxf(body,unit(.65f+(21+b->r-d)/90));
            }
            X[0]=warning;X[1]=bullet;X[2]=body;
            X[3]=unit(1-fminf(fminf(nx-24,w->w-24-nx),fminf(ny-36,w->h-12-ny))/100);
            x=nx;y=ny;
        }
    }
}

void observe_all(float *x,float *y,int horizon){
    for(int i=0;i<count;i++){
        World *w=&env[i].state;
        if(!active(w))continue;
        prepare(w,env+i);
        if(x)features(w,x+i*216);
    }
}
// Positive values favor standing. Retain contact penalties and sample one action.
static int adaptive;
void use_stance(int enabled){adaptive=enabled;}
static float stance(World *w,Env *e){
    if(!adaptive)return 0;
    // Keep emergency dodges in the hands of the existing policy.
    if(penalty && penalty[0]>0.9f)return 0;
    float money=w->cash+w->wallet;
    int left=(int)(w->life*HZ)-w->step;
    if(w->wave==20 || w->remaining_bosses || w->horde || money>=360 ||
       w->hp<.70f*w->maxhp || w->n_indicators || left<HZ-w->still ||
       w->wave>10 || (w->wave>2 && money<34))return -2;
    if(w->step<e->wait_until)return -2;
    // Hysteresis on the clearance needed to start or continue a payment.
    int waiting=w->still>0 || w->prev==0;
    float radius=waiting?135:260;
    for(int j=0;j<w->n;j++){
        Enemy *b=w->enemies+j;
        float x=b->x-w->x,y=b->y-w->y;
        float t=waiting?.36f:.68f;
        if(x*x+y*y<sq(radius+b->r) ||
           swept_distance(x,y,x+t*b->vx,y+t*b->vy)<sq(85+b->r)){
            e->wait_until=w->step+8;return -2;
        }
    }
    for(int j=0;j<w->m;j++){
        Shot *b=w->shots+j;
        float x=b->x-w->x,y=b->y-w->y;
        if(swept_distance(x,y,x+.6f*b->vx,y+.6f*b->vy)<sq(75+b->r)){
            e->wait_until=w->step+8;return -2;
        }
    }
    return 14;
}
void counters(int *out){
    for(int i=0;i<count;i++,out+=2){
        out[0]=env[i].stopped;
        out[1]=env[i].payments;
    }
}

void move_all(float *cost,float *metrics,int *actions,int record){
    for(int i=0;i<count;i++,metrics+=10){
        World *w=&env[i].state;
        if(!active(w))continue;
        penalty=cost?cost+i*9:NULL;
        stay_bias=stance(w,env+i);
        int a=sample_action(w,env[i].weights);
        if(actions)actions[i]=a;
        if(record==i+1)capture(w,a);
        float px=w->x,py=w->y;
        int prior=w->income;
        advance(w,a);
        env[i].stopped+=w->x==px && w->y==py;
        env[i].payments+=w->income>prior;
        if(record==i+1 && !active(w))capture(w,-1);
        metrics[0]=w->step;metrics[1]=w->hp;metrics[2]=w->lost;metrics[3]=w->kills;
        metrics[4]=w->loss_by_source[10];metrics[5]=w->loss_by_source[9];metrics[6]=w->loss_by_source[8];
        metrics[7]=w->hp>0;metrics[8]=w->escape.contact_ticks;metrics[9]=w->hits;
    }
}
void flush_trace(void){fflush(stdout);}
