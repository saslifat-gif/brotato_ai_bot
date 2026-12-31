#include "../boss/boss.c"
// mode 1: original HP-aware policy; 2: include all elites; 3: include ordinary enemies
__declspec(dllexport) void adjust(float *cost,float *params,int mode,float *report){
 if (env[0].state.wave==20) {
  apply_range(cost,params,report);
  for(int i=0;i<count;i++)report[6*i+2]=env[i].state.remaining_bosses>0 && active(&env[i].state);
  return;
 }
 for(int i=0;i<count;i++,cost+=9,params+=5,report+=6){
  World *w=&env[i].state;
  report[2]=0;
  if(mode<2||!active(w)) continue;
  Enemy *e=NULL;
  float nearest=1e30f;
  for(int j=0;j<w->n;j++){
   Enemy *b=w->enemies+j;
   if(b->elite){ e=b; break; }
   float d=sq(b->x-w->x)+sq(b->y-w->y);
   if(mode==3 && d<nearest){nearest=d;e=b;}
  }
  if(!e)continue;
  report[2]=1;
  float lead=params[2],step=lead*w->speed;
  float x=e->x-w->x+lead*e->vx,y=e->y-w->y+lead*e->vy;
  float range=params[1], d=sqrtf(x*x+y*y);
  // The mass of a single target cancels during normalization.
  for(int a=1;a<9;a++){
   float f=sqrtf(sq(x-dx[a]*step)+sq(y-dy[a]*step));
   cost[a]+=params[0]*((fabsf(f-range)-fabsf(d-range))/step);
  }
 }
}
__declspec(dllexport) void player_health(float *out){
 for(int i=0;i<count;i++)out[i]=env[i].state.hp;
}
