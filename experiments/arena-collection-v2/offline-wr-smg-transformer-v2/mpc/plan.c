#include "../allwaves/extend.c"
// Receding horizon. Only current movement, geometry and active warnings.
// The sampled Transformer stack proposes a move. Simulate 6 + 12 ticks and
// execute one tick. A margin avoids replacing an already reasonable proposal.
typedef struct {float x,y,vx,vy,r,weight;} Obstacle;
typedef struct {float x,y,vx,vy;} Pose;
typedef struct {Obstacle list[EN+SH];int n;} Scene;
static int enabled=1,from_tick=0;
static long decisions,changed,searches;
static float last_plan[9];
__declspec(dllexport) void config(int on,int start){enabled=on;from_tick=start;decisions=changed=searches=0;}
__declspec(dllexport) void diagnostics(float *x){
 x[0]=decisions;x[1]=searches;x[2]=changed;memcpy(x+3,last_plan,sizeof last_plan);
}
static float phase_cost(const World *w,const Scene *s,Pose *p,int a,int k0,int end){
 float total=0;
 for(int k=k0;k<end;k+=3){
  float vx=w->speed*dx[a],vy=w->speed*dy[a];
  float x=p->x,y=p->y;
  float nx=clip(x+(vx*3+w->lag*(p->vx-vx))/HZ,24,w->w-24);
  float ny=clip(y+(vy*3+w->lag*(p->vy-vy))/HZ,36,w->h-12);
  float t=k/(float)HZ,dt=3.f/HZ,weight=1-.034f*k;
  float worst=0,sum=0;
  for(int i=0;i<s->n;i++){
   const Obstacle *o=&s->list[i];
   float u=o->x+t*o->vx,v=o->y+t*o->vy;
   float rx=u-x,ry=v-y;
   if(fabsf(rx)>o->r+125+fabsf(dt*o->vx)||fabsf(ry)>o->r+125+fabsf(dt*o->vy))continue;
   float d=swept_distance(rx,ry,u+dt*o->vx-nx,v+dt*o->vy-ny);
   if(d>sq(o->r+52))continue;
   float gap=sqrtf(fmaxf(0,d))-o->r;
   float risk=o->weight*(unit((52-gap)/52)*.52f+unit((12-gap)/12)*1.4f+unit(-gap/12)*2.0f);
   worst=fmaxf(worst,risk);sum+=risk;
  }
  for(int i=0;i<w->n_indicators;i++){
   const Indicator *b=w->indicators+i;
   float low=fmaxf(0,b->delay-t),high=fminf(dt,b->delay+b->duration-t);
   if(low>high)continue;
   for(int j=0;j<5;j++){
    float h=low+(high-low)*j*.25f;
    float ux=x+(nx-x)*h/dt-b->x-b->vx*(t+h),uy=y+(ny-y)*h/dt-b->y-b->vy*(t+h);
    if(b->r>0?sq(ux)+sq(uy-10)<sq(b->r+26):shape_contact(b,ux,uy,t+h-b->delay)){
     worst=fmaxf(worst,5); break;
    }
   }
  }
  float ax=unit(1-fminf(nx-24,w->w-24-nx)/80),ay=unit(1-fminf(ny-36,w->h-12-ny)/80);
  float stuck=(a && sq(nx-x)+sq(ny-y)<9)?1:0;
  float boundary=.07f*(ax+ay)+4.f*unit(1-fminf(nx-24,w->w-24-nx)/175)*unit(1-fminf(ny-36,w->h-12-ny)/175)+.75f*stuck;
  total+=weight*(worst+.12f*sum+boundary);
  *p=(Pose){nx,ny,vx,vy};
 }
 return total;
}
static int plan(World *w,int proposed,int first){
 if(!enabled||w->step<from_tick)return proposed;
 decisions++;
 if(first){last_plan[0]=proposed;last_plan[1]=proposed;last_plan[2]=-1;for(int j=3;j<9;j++)last_plan[j]=0;}
 Scene s;s.n=0;
 float maxmove=.75f*w->speed+60;
 for(int group=0;group<2;group++)for(int j=0;j<(group?w->m:w->n);j++){
  Enemy *e=w->enemies+(group?0:j);Shot *b=w->shots+(group?j:0);
  float x=group?b->x:e->x,y=group?b->y:e->y,vx=group?b->vx:e->vx,vy=group?b->vy:e->vy;
  float r=21+(group?b->r:e->r),rx=x-w->x,ry=y-w->y;
  if(swept_distance(rx,ry,rx+.75f*vx,ry+.75f*vy)>sq(maxmove+r))continue;
  s.list[s.n++]=(Obstacle){x,y,vx,vy,r,group?1.45f:(e->elite?1.25f:1)};
 }
 if(!s.n&&!w->n_indicators)return proposed;
 Pose start={w->x,w->y,w->vx,w->vy},p=start;
 float direct=phase_cost(w,&s,&p,proposed,0,6);
 Pose q=p;
 float continuation=phase_cost(w,&s,&q,proposed,6,18);
 if(direct+continuation<1.4f)return proposed;
 searches++;
 float best=1e8f,keep=1e8f;
 int action=proposed,follow=proposed;
 Pose mid=start,finish=start;
 for(int i=-1;i<9;i++){
  if(i==proposed)continue;
  int a=i<0?proposed:i;
  Pose m=start;
  float firstcost=phase_cost(w,&s,&m,a,0,6);
  float prior=a==proposed?0:.55f+fminf(2.4f,-.18f*logf(fmaxf(prob[a],1e-7f)));
  if(firstcost+prior>=best)continue;
  for(int j=-1;j<9;j++){
   if(j==a)continue;
   int b=j<0?a:j;
   Pose f=m;
   float value=firstcost+prior+phase_cost(w,&s,&f,b,6,18)+.10f*(a!=b);
   if(a==proposed)keep=fminf(keep,value);
   if(value<best){best=value;action=a;follow=b;mid=m;finish=f;}
  }
  if(keep<=.55f)return proposed;
 }
 if(first){
  float record[]={proposed,action,follow,keep,best,mid.x,mid.y,finish.x,finish.y};
  memcpy(last_plan,record,sizeof record);
 }
 changed+=action!=proposed;
 return action;
}
#include "step.inc"
