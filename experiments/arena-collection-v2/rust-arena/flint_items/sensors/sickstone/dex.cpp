#include "rush.cpp"
API int setup_dex(Pool *p,int i,int n,int eng,const double *xy){
    auto &l=p->lanes[i];
    if(l.ticks||n<0||n>64||l.p.trait!=1||l.ng<1||l.ng>6)return 1;
    l.nturrets=n;l.medPower=int(high(1,3+int(.05*eng)));
    for(int j=0;j<n;j++)l.turrets[j]={xy[j*2],xy[j*2+1],2,0};
    for(int j=0;j<l.ng;j++)if(l.guns[j].kind!=4 || l.guns[j].tier<0 || l.guns[j].tier>3)return 2;
    return 0;
}
API void dex_counts(Pool *p,int i,int *out){
    auto &l=p->lanes[i];
    out[0]=l.stoneHits;out[1]=l.bounces;out[2]=l.medHP;
}
API void stone_counts(Pool *p,int i,int *out){
    auto &l=p->lanes[i];
    out[0]=l.swings;out[1]=l.longBounces;out[2]=l.stoneMisses;
}
#include "stone_tests.inc"
