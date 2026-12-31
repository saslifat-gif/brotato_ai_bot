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
API int dex_tests(){
    Lane *s=(Lane*)calloc(1,sizeof(Lane));if(!s)return 1;
    for(int t=0;t<4;t++){
        memset(s,0,sizeof(Lane));auto &l=*s;
        l.p.trait=1;l.ng=1;l.ne=6;l.p.leech=1;l.p.hp=3;l.p.maxhp=22;l.p.width=l.p.height=2000;
        l.guns[0]={10,300,1,0,2,0,double(t),4,10};
        for(int i=0;i<6;i++){
            l.live[i]=i;l.actors[i].x=100+220*i;l.actors[i].hp=60;
        }
        l.fireSMG(.001);
        if(l.nstone!=1||l.stoneHits)return 2;
        for(int i=1;i<85;i++){l.phys=i*.01;l.fireSMG(.01);}
        if(l.stoneHits!=2+t||l.bounces!=1+t||l.leechHP!=2+t||l.nstone)return 3+t;
        for(int i=0;i<6;i++)if(l.actors[i].hp!=(i<2+t?50:60))return 7;
        l.nturrets=1;l.medPower=3;l.turrets[0]={450,0,2,0};l.phys=2;l.medical();
        if(l.turrets[0].arrival||l.medHP)return 8;
        l.player.x=300;l.medical();l.phys=2.1;l.medical();l.phys=3.9;l.medical();
        if(l.medHP!=3)return 9;
        l.guns[0].cd=0;l.fireSMG(.01);
        if(!l.nstone)return 10;
        l.actors[l.stones[0].id].hp=0;l.phys=4.2;l.fireSMG(.01);
        if(l.nstone || l.stoneHits!=2+t)return 11;
    }
    free(s);return 0;
}
