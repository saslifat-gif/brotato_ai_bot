#include "../allwaves/extend.c"
// Receding horizon. Only current movement, geometry and active warnings.
// The sampled Transformer stack proposes a move. Simulate 6 + 12 ticks and
// execute one tick. A margin avoids replacing an already reasonable proposal.
typedef struct {float x,y,vx,vy,r,weight,damage,health,charge;} Obstacle;
typedef struct {float x,y,vx,vy,closest[3];} Pose;
typedef struct {Obstacle list[EN+SH];int n;} Scene;
static float costs[6]={1.4f,.55f,.18f,.12f,1.f,.10f};

// Per-worker DLL. Python binds one contiguous block for the synchronous
// plan_plus call. Its existing 6-float callback selects the matching sensor row.
// No frame or configuration is retained across worker calls.
static const float *anchor,*rows,*extra,*frame_now;
static int lanes,nframe,bound,err;
static long long sensor_calls;
static float side[80],tune[4];
typedef struct {float x,y,w;} Goal;
static Goal goals[3];
static float danger_scale,armor_scale,life,readiness;
__declspec(dllexport) void bind_rows(const float *c,const float *f,const float *q,int n){
 anchor=c;rows=f;extra=q;lanes=n;bound=err=0;
}
__declspec(dllexport) int release_rows(void){
 anchor=rows=extra=frame_now=NULL;bound=0;lanes=0;return err;
}
__declspec(dllexport) long long enriched_calls(void){return sensor_calls;}
__declspec(dllexport) void set_costs(const float *v){
 memcpy(costs,v,sizeof(costs));bound=0;
 if(!anchor)return;
 ptrdiff_t offset=v-anchor;
 if(offset<0||offset>=lanes*6||offset%6){err=1;return;}
 int i=(int)(offset/6);
 memcpy(side,rows+1450*i+1370,sizeof(side));
 memcpy(tune,extra+4*i,sizeof(tune));bound=1;
}
static void prepare_context(World *w){
 float hp=unit(side[0]),deficit=1-hp;
 life=fmaxf(1,hp*side[1]);
 armor_scale=side[2]>=0?1/(1+.06f*side[2]):2-1/(1-.06f*side[2]);
 float defense=armor_scale*(1-clip(side[3],0,.60f));
 float sustain=unit(side[4]*3)*unit(side[6]/6)*(.25f+.75f*unit(side[10]));
 danger_scale=clip(1+tune[0]*(.85f*deficit+.42f*(defense-1)-.16f*sustain+.1f*unit(side[25]/20)),.58f,3.f);
 readiness=unit(.7f*side[10]+.3f*unit(side[6]/6));
 float best[3]={0};
 memset(goals,0,sizeof(goals));
 for(int i=1;i<nframe;i++){
  const float *o=frame_now+10*i;
  if(o[0]<4||o[0]>7||sq(o[3])+sq(o[4])>sq(750))continue;
  int k=o[0]==4?0:o[0]==5?1:2;
  float d=sqrtf(sq(o[1]-w->x)+sq(o[2]-w->y))-side[14];
  if(d<=0||d>.75f*w->speed)continue;
  float priority=(k==0?.34f:k==1?2.5f*deficit:(o[0]==7?2.4f:1.1f))*(1-.48f*d/(.75f*w->speed));
  if(priority>best[k]){goals[k]=(Goal){o[1],o[2],priority*tune[3]};best[k]=priority;}
 }
}
static float contact_factor(const Obstacle *o,float t,float dt){
 // Discount only the immune portion of this phase. Do not assume a dodge,
 // a heal, or a predicted kill actually happened.
 float exposed=unit((t+dt-side[5])/dt);
 float risk=danger_scale*(.10f+.90f*exposed);
 if(o->damage>0)risk*=1+.56f*unit(o->damage*armor_scale/life);
 if(o->charge)risk*=1+tune[1];
 if(o->health>0 && !o->charge && side[6]>0 && side[8]>o->r && side[9]<=t+.5f*dt){
  float finish=unit(side[7]/o->health);
  float ready=side[9]<=.001f?readiness:.32f;
  risk*=1-fminf(.45f,tune[2]*ready*finish*unit(side[8]/180));
 }
 return risk;
}
static float missed_pickups(Pose *p,float x,float y,float nx,float ny,int k){
 float missed=0;
 for(int j=0;j<3;j++){
  const Goal *g=goals+j;if(g->w<=0)continue;
  float d2=swept_distance(g->x-x,g->y-y,g->x-nx,g->y-ny);
  p->closest[j]=fminf(p->closest[j],d2);
  // One bounded opportunity cost per type, once at the horizon. A nonnegative
  // terminal term keeps the original partial-cost pruning valid.
  if(k==15)missed+=g->w*unit((sqrtf(fmaxf(0,p->closest[j]))-side[14])/110);
 }
 return missed;
}
static int enabled=1,from_tick=0;
static long decisions,changed,searches;
static float last_plan[9];
void config(int on,int start){enabled=on;from_tick=start;decisions=changed=searches=0;}
void diagnostics(float *x){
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
   if(bound)risk*=contact_factor(o,t,dt);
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
     worst=fmaxf(worst,bound?5*danger_scale*(.1f+.9f*unit((t+dt-side[5])/dt)):5); break;
    }
   }
  }
  float ax=unit(1-fminf(nx-24,w->w-24-nx)/80),ay=unit(1-fminf(ny-36,w->h-12-ny)/80);
  float stuck=(a && sq(nx-x)+sq(ny-y)<9)?1:0;
  float boundary=.07f*(ax+ay)+4.f*unit(1-fminf(nx-24,w->w-24-nx)/175)*unit(1-fminf(ny-36,w->h-12-ny)/175)+.75f*stuck;
  total+=weight*(worst+costs[3]*sum+costs[4]*boundary);
  if(bound)total+=missed_pickups(p,x,y,nx,ny,k);
  p->x=nx;p->y=ny;p->vx=vx;p->vy=vy;
 }
 return total;
}
static int plan(World *w,int proposed,int first){
 if(!enabled||w->step<from_tick)return proposed;
 decisions++;
 if(bound){sensor_calls++;prepare_context(w);}
 if(first){last_plan[0]=proposed;last_plan[1]=proposed;last_plan[2]=-1;for(int j=3;j<9;j++)last_plan[j]=0;}
 Scene s;s.n=0;
 float maxmove=.75f*w->speed+60;
 for(int group=0;group<2;group++)for(int j=0;j<(group?w->m:w->n);j++){
  Enemy *e=w->enemies+(group?0:j);Shot *b=w->shots+(group?j:0);
  float x=group?b->x:e->x,y=group?b->y:e->y,vx=group?b->vx:e->vx,vy=group?b->vy:e->vy;
  float r=21+(group?b->r:e->r),rx=x-w->x,ry=y-w->y;
  if(swept_distance(rx,ry,rx+.75f*vx,ry+.75f*vy)>sq(maxmove+r))continue;
  const float *o=bound&&!group?frame_now+10*(1+j):NULL;
 if(o&&(j+1>=nframe||o[0]!=1)){err=2;return proposed;}
 s.list[s.n++]=(Obstacle){x,y,vx,vy,r,group?1.45f:(e->elite?1.25f:1),o?o[6]:0,o?o[7]:0,o?o[8]:0};
 }
 if(!s.n&&!w->n_indicators&&(!bound||(!goals[1].w&&!goals[2].w)))return proposed;
 Pose start={w->x,w->y,bound?side[15]:w->vx,bound?side[16]:w->vy,{1e12f,1e12f,1e12f}},p=start;
 float direct=phase_cost(w,&s,&p,proposed,0,6);
 Pose q=p;
 float continuation=phase_cost(w,&s,&q,proposed,6,18);
 if(direct+continuation<costs[0])return proposed;
 searches++;
 float best=1e8f,keep=1e8f;
 int action=proposed,follow=proposed;
 Pose mid=start,finish=start;
 for(int i=-1;i<9;i++){
  if(i==proposed)continue;
  int a=i<0?proposed:i;
  Pose m=start;
  float firstcost=phase_cost(w,&s,&m,a,0,6);
  float prior=a==proposed?0:costs[1]+fminf(2.4f,-costs[2]*logf(fmaxf(prob[a],1e-7f)));
  if(firstcost+prior>=best)continue;
  for(int j=-1;j<9;j++){
   if(j==a)continue;
   int b=j<0?a:j;
   Pose f=m;
   float value=firstcost+prior+phase_cost(w,&s,&f,b,6,18)+costs[5]*(a!=b);
   if(a==proposed)keep=fminf(keep,value);
   if(value<best){best=value;action=a;follow=b;mid=m;finish=f;}
  }
  if(keep<=costs[1])return proposed;
 }
 if(first){
  float record[]={proposed,action,follow,keep,best,mid.x,mid.y,finish.x,finish.y};
  memcpy(last_plan,record,sizeof record);
 }
 changed+=action!=proposed;
 return action;
}
#include "step.inc"

static Env one;
__declspec(dllexport) void observe_live(float *frame,int n,float *c,float *x,float *near,float *base){
 frame_now=frame;nframe=n;
 env=&one;count=1;memset(&one,0,sizeof(one));lab_demo_head(one.weights);
 World *w=&one.state;read_frame(w,frame,n);
 w->cash=c[0];w->step=(int)(c[1]*HZ);w->horde=c[2];w->remaining_bosses=c[3];w->still=c[4];adaptive=0;
 for(int i=1,j=0;i<n&&j<w->n;i++)if(frame[i*10]==1){
 float *r=frame+10*i;
 if(r[9]>0){int k=(w->wave==20 && j>0);w->enemies[j].elite=k+1;w->elites[k].kind=4+k;w->enemies[j].hp=fminf(30712,r[9]);}
 j++;}
 features(w,x);local_summary(near);inspect_base(base);base[9]=0;
}
__declspec(dllexport) void pressure(float *p,float *params,float *report){adjust(p,params,3,report);}
__declspec(dllexport) int choose_live(int a,float *p,float *report){memcpy(prob,p,sizeof(prob));int b=plan(&one.state,a,1);diagnostics(report);return b;}

// Offline diagnostic: identical proposed direction and fixed path, no neural inference.
__declspec(dllexport) float path_score(int action){
 if(!bound||action<0||action>8)return -1;
 World *w=&one.state;
 prepare_context(w);Scene s;s.n=0;
 for(int i=1;i<nframe;i++){
  const float *o=frame_now+10*i;
  if(o[0]!=1&&o[0]!=2)continue;
  if(s.n>=EN+SH)return -2;
  s.list[s.n++]=(Obstacle){o[1],o[2],o[3],o[4],21+o[5],o[0]==2?1.45f:1,o[0]==1?o[6]:0,o[0]==1?o[7]:0,o[0]==1?o[8]:0};
 }
 Pose pose={w->x,w->y,side[15],side[16],{1e12f,1e12f,1e12f}};
 return phase_cost(w,&s,&pose,action,0,18);
}
