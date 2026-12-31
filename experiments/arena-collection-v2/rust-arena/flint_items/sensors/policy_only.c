// No MPC code is included. Only observation packing and the melee range prior.
#include "allwaves/extend.c"
static Env one;
__declspec(dllexport) void observe_live(float *frame,int n,float *c,float *x,float *near,float *base){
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

static long long executed;
__declspec(dllexport) int choose_live(int proposed,float *p,float *report){
    ++executed;
    return proposed;
}
__declspec(dllexport) long long policy_calls(void){return executed;}
// Sensor v2's dispatcher takes an unconditional configuration callback.
__declspec(dllexport) void ignore_costs(const float *unused){}
