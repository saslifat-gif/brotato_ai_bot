#include "../refine/probe.c"
// Score actions by predicted firing distance. No simulation steps or RNG are used.
__declspec(dllexport) void apply_range(float *cost,float *params,float *stats){
 for(int i=0;i<count;i++,cost+=9,params+=5,stats+=6){
  World *w=&env[i].state;
  stats[0]=stats[1]=w->tracked?0:30712;
  stats[2]=w->dealt; stats[3]=stats[4]=0; stats[5]=w->hp;
  float delta[9]={0},weight=0;
  for(int j=0;j<w->n;j++){
    Enemy *e=w->enemies+j;
    if(!e->elite)continue;
    int idx=w->elites[e->elite-1].kind-4;
    if(idx<0||idx>1)continue;
    stats[idx]=e->hp;
    float x=e->x-w->x,y=e->y-w->y;
    stats[3+idx]=sqrtf(x*x+y*y);
    if(!params[0])continue;
    float lead=params[2],step=lead*w->speed;
    x+=lead*e->vx;y+=lead*e->vy;
    float range=params[1];
    float d=sqrtf(x*x+y*y);
    float mass=(idx?1+params[3]:1-params[3])*(1+params[4]*(1-e->hp/30712.f));
    weight+=mass;
    for(int a=1;a<9;a++){
      float f=sqrtf(sq(x-dx[a]*step)+sq(y-dy[a]*step));
      delta[a]+=mass*(fabsf(f-range)-fabsf(d-range))/step;
    }
  }
  if(weight && active(w))for(int a=1;a<9;a++)cost[a]+=params[0]*delta[a]/weight;
 }
}
