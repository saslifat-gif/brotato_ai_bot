#include "branches.c"
static void base_logits(World *w,const float *weights,float *out){

    float f[F],z[9],top=-1e30f;
    Reachable near;
    int i1,i2,ib; compact(w,f,&i1,&i2,&ib,&near);
    for(int a=0;a<9;a++){
#ifdef STREAMER
        const float *p=weights+(w->detailed?35:32)*a;
#else
        const float *p=weights+32*a;
#endif
        float v=p[0];
        for(int i=0;i<F;i++)v+=p[1+i]*f[i];
        float vx=dx[a]*w->speed,vy=dy[a]*w->speed;
#ifdef STREAMER
        if(w->detailed){
            // The saved policy already sees these at observation 5, 6, 7.
            v+=p[32]*unit(1-w->step/(HZ*w->life))+p[33]*w->wave/20.f+
               p[34]*unit((w->cash+w->wallet)/500.f);
        }
        float incoming=0;
        for(int b=0;b<w->m;b++)incoming+=shot_risk(w,&w->shots[b],vx,vy);
        v+=p[29]*unit(incoming);
        v+=p[30]*contact_channel(w,&near,vx,vy);
#else
        if(ib>=0)v+=p[29]*shot_risk(w,&w->shots[ib],vx,vy);
        if(i1>=0)v+=p[30]*enemy_risk(w,&w->enemies[i1],vx,vy);
        if(i2>=0)v+=p[30]*enemy_risk(w,&w->enemies[i2],vx,vy);
#endif
        v+=p[31]*wall(w,vx,vy);
         z[a]=v; top=fmaxf(top,v);
    }

    memcpy(out,z,sizeof(z));
}
__declspec(dllexport) void inspect_base(float *out){
 for(int i=0;i<count;i++,out+=10){
  if(!active(&env[i].state))continue;
  Env duplicate=env[i];
  base_logits(&duplicate.state,duplicate.weights,out);
  const float *prior=penalty;penalty=NULL;
  out[9]=stance(&duplicate.state,&duplicate);
  penalty=prior;
 }
}
