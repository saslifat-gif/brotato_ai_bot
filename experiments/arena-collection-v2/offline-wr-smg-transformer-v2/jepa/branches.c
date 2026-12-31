// Only training uses branch_futures. Observation summaries never advance the environment.
#include "sim.c"
static void nearby(World *w,float *z){
    for(int i=0;i<64;i++)z[i]=0;
    const float ts[4]={0,.25f,.60f,1};
    for(int shot=0;shot<2;shot++){
        for(int i=0;i<(shot?w->m:w->n);i++){
            Enemy *e=&w->enemies[i];Shot *b=&w->shots[shot?i:0];
            float x=(shot?b->x:e->x)-w->x,y=(shot?b->y:e->y)-w->y;
            float vx=shot?b->vx:e->vx,vy=shot?b->vy:e->vy;
            for(int j=0;j<(shot?3:4);j++){
                float a=x+ts[j]*vx,d=y+ts[j]*vy;
                if(a*a+d*d>810000)continue;
                int k=(fabsf(a)<.414214f*fabsf(d))?(d>0?2:1):
                    (fabsf(d)<.414214f*fabsf(a))?(a>0?4:3):((d>0?7:5)+(a>0));
                int h=(shot*4+j)*8+k-1;
                z[h]=fmaxf(z[h],unit(1-sqrtf(a*a+d*d)/900.f));
            }
        }
    }
    z[56]=unit((w->x-24)/600);z[57]=unit((w->w-24-w->x)/600);
    z[58]=unit((w->y-36)/600);z[59]=unit((w->h-12-w->y)/600);
    z[60]=w->vx/600;z[61]=w->vy/600;z[62]=w->speed/600;z[63]=w->hp/fmaxf(1,w->maxhp);
}
__declspec(dllexport) void local_summary(float *z){
    for(int i=0;i<count;i++)nearby(&env[i].state,z+64*i);
}
__declspec(dllexport) void frame_summary(const float *frame,int n,float *out){
    World w={0};read_frame(&w,frame,n);nearby(&w,out);
}
__declspec(dllexport) void branch_futures(float *out){
    for(int i=0;i<count;i++){
        World *w=&env[i].state;
        if(!active(w)||w->step+24>w->life*HZ)continue;
        for(int a=0;a<9;a++){
            World v=*w;
            float sx=w->x,sy=w->y;
            for(int j=0;j<24;j++){
                if(active(&v)){
                    if(j)prepare(&v,env+i);
                    advance(&v,a);
                }
                if(j%6!=5)continue;
                float *r=out+(i*9+a)*64+(j/6)*16;
                r[0]=unit((v.x-24)/400); r[1]=unit((v.w-24-v.x)/400);
                r[2]=unit((v.y-36)/400); r[3]=unit((v.h-12-v.y)/400);
                r[4]=(v.x-w->x)/600; r[5]=(v.y-w->y)/600;
                r[6]=unit(hypotf(v.x-sx,v.y-sy)/fmaxf(w->speed*.25f,1));
                sx=v.x;sy=v.y;
                r[7]=unit((v.lost-w->lost)/20);
                r[8]=unit((v.escape.contact_ticks-w->escape.contact_ticks)*.3f);
                r[9]=v.hp<=0;
                float close=0,shot=0;
                for(int k=0;k<v.n;k++){
                    Enemy *e=&v.enemies[k];float x=e->x-v.x,y=e->y-v.y;
                    float q=unit(1-(sqrtf(x*x+y*y)-e->r-21)/300.f);
                    close=fmaxf(close,q);
                    int l=fabsf(x)>fabsf(y)?(x>0?1:0):(y>0?3:2);
                    r[12+l]=fmaxf(r[12+l],q);
                }
                for(int k=0;k<v.m;k++){
                    Shot *b=&v.shots[k];
                    shot=fmaxf(shot,unit(1-(hypotf(b->x-v.x,b->y-v.y)-b->r-21)/300.f));
                }
                r[10]=close;r[11]=shot;
            }
        }
    }
}
