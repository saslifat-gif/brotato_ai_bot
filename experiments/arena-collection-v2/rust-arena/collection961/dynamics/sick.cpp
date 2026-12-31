#include "sensors.cpp"
API int setup_sick(Pool *p,int i,int beard,int pierce,double pct){
    if(!p||i<0||i>=p->n||pierce<0||pierce>4||beard<0)return 1;
    Lane& l=p->lanes[i];
    if(l.p.trait!=1||l.ticks||!l.configured||l.fx.drain<1)return 2;
    l.p.pierce=pierce;l.throughScale=clip(.5+.01*pct,0,1);l.beard=beard;
    return 0;
}
API void sick_counts(Pool *p,int i,int* a){
    auto &l=p->lanes[i];
    a[0]=l.beardShots;a[1]=l.throughHits;a[2]=l.leechHP;a[3]=l.drained;
}
API int sick_tests(){
    Lane *s=(Lane*)calloc(1,sizeof(Lane));if(!s)return 9;
    auto &l=*s;
    l.p.trait=1;l.ng=1;l.ne=3;l.p.pierce=1;l.throughScale=.30;
    l.guns[0]={10,400,.1,0,1.5,0,0,1,10};
    l.p.hp=8;l.p.maxhp=22;l.p.leech=1;
    for(int i=0;i<3;i++){
        int j=2-i;l.live[i]=j;l.actors[j].hp=20;l.actors[j].x=(j+1)*90;
    }
    l.fireSMG(.01);if(l.nh!=2||l.actors[0].hp!=20)return 1;
    l.phys=.08;l.fireSMG(.01);
    if(l.actors[0].hp!=10||l.actors[1].hp!=17||l.actors[2].hp!=20||l.leechHP!=1)return 2;
    l.beard=1;l.p.rd=5;l.p.wave=1;l.lootRng.state=21;
    l.deal(l.actors[0],11);l.phys=.14;l.fireSMG(.01);
    if(l.beardShots!=1||l.actors[1].hp!=11||l.leechHP!=1)return 3;
    free(s);return 0;
}
