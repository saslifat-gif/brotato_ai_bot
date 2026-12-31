#include "mpc/plan.c"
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
__declspec(dllexport) int choose_live(int a,float *p,float *report){memcpy(prob,p,sizeof(prob));int b=plan(&one.state,a,1);diagnostics(report);return b;}
