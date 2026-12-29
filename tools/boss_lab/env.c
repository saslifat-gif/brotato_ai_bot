#include <stdlib.h>
typedef struct {World state,entry; float weights[315];} Env;
static Env *env;
static int count;
static const float rates[2][9]={{3.2,5,5.4,8.1,8.9,8.9},{1.5,4.5,5.1,3.7,5.2,5.2,5.2,5.2,5.2}};
static void setup(Env *e,int wave,int seed){
    World w={0},entry={0};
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
    float attr[16]={15,0,0,10};
    // Illustrative compact head, with persistence, collision risk and wall avoidance.
    float *weights=e->weights;
    for(int a=0;a<9;a++){
        float *p=weights+a*35;
        p[0]=a?0:-1;p[6+a]=3.95f;
        p[1]=-1.3f*dx[a]-1.25f*dy[a];p[2]=-1.3f*dy[a]+1.25f*dx[a];
        p[15]=-6*dx[a];p[16]=-6*dy[a];p[21]=-14*dx[a];p[22]=-14*dy[a];
        p[27]=3*dx[a];p[28]=3*dy[a];p[29]=-80;p[30]=-48;p[31]=-10;
    }
    e->entry=entry;e->state=w;
    {
        World *w=&e->state;
        int ticks=sec*HZ;
        float *attributes=attr;
        Campaign *d=&w->detail;
        /*init*/
    }
}
void start(int wave,int seed,int n){
    free(env);count=n;env=calloc(n,sizeof(Env));if(!env)abort();
    for(int i=0;i<n;i++)setup(env+i,wave,seed+i);
    pstep=0;memset(prior_loss,0,sizeof(prior_loss));
}
static int active(World *w){return w->hp>0 && !w->finished && w->step<(w->wave==18?60:90)*HZ;}
static void prepare(World *w,World *entry){
    w->spawn=rates[w->wave==20][w->step/(10*HZ)]/HZ;
    w->detail.birth_slot=-1;
    if(w->step==36)campaign_encounter(w,1,entry);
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
// Branch from a copy for labels only. No counterfactual is passed to the actor.
static void label(Env *e,float *y,int steps){
    for(int a=0;a<9;a++){
        World v=e->state;
        int prior=v.escape.contact_ticks;
        y[a]=0;
        for(int j=0;j<steps && active(&v);j++){
            if(j)prepare(&v,&e->entry);
            advance(&v,a);
            if(v.escape.contact_ticks!=prior){y[a]=j+1;break;}
        }
    }
}
void observe_all(float *x,float *y,int horizon){
    for(int i=0;i<count;i++){
        World *w=&env[i].state;
        if(!active(w))continue;
        prepare(w,&env[i].entry);
        if(x)features(w,x+i*216);
        if(y)label(env+i,y+9*i,horizon);
    }
}
void move_all(float *cost,float *metrics,int *actions,int record){
    for(int i=0;i<count;i++,metrics+=10){
        World *w=&env[i].state;
        if(!active(w))continue;
        penalty=cost?cost+i*9:NULL;
        int a=sample_action(w,env[i].weights);
        if(actions)actions[i]=a;
        if(record && !i)capture(w,a);
        advance(w,a);
        if(record && !i && !active(w))capture(w,-1);
        metrics[0]=w->step;metrics[1]=w->hp;metrics[2]=w->lost;metrics[3]=w->kills;
        metrics[4]=w->loss_by_source[10];metrics[5]=w->loss_by_source[9];metrics[6]=w->loss_by_source[8];
        metrics[7]=w->hp>0;metrics[8]=w->escape.contact_ticks;metrics[9]=w->hits;
    }
}
void flush_trace(void){fflush(stdout);}
