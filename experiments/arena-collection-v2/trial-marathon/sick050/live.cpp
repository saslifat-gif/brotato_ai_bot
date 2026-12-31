// Frame-only interface; compile the exact offline collector and pressure guards.
#include "../../rust-arena/flint_items/sensors/sickrush/rush.cpp"
static Lane view;
API int apply_live(const float* raw,int n,const float* frame,int count,const double* dirs,float* cost,const float* base,
                   const double *stats,Intake* out){
    if(n<1||n>321||count<1||count>321||!out)return 1;
    view.nf=n;view.p.trait=1;
    memcpy(view.frame,raw,n*10*sizeof(float));
    int wave=int(frame[8]);
    Style cfg=(wave>=11 && wave<20)?Style{1.1,3.4,15.,5.,1.,.72}:wave==20?Style{1.8,2.2,8.,4.,1.,.65}:
              wave==9?Style{1,4,25,5,1.25,.62}:wave<=7?Style{10,1.6,0,.6,1,1}:Style{5.5,2.4,5.2,2.1,1,1};
    policy(view,dirs,cost,cfg,base);
    const auto f=reinterpret_cast<const float (*)[10]>(frame);
    if(wave>=11)evade(f,count,dirs,cost);
    if(wave<11)raid(f,count,dirs,cost,base,stats[0],stats[1],stats[2],int(stats[3]),stats[4],1,*out);
    return 0;
}
