API int set_scenario(Pool *p,int i,int scripted){
    if(!p||i<0||i>=p->n||p->lanes[i].ticks)return 1;
    p->lanes[i].scripted=scripted;return 0;
}
API int cadence_counts(Pool *p,int i,int *out){
    if(!p||i<0||i>=p->n)return 1;
    auto &l=p->lanes[i];out[0]=l.generated;out[1]=l.children;out[2]=l.hatched;out[3]=l.suppressed;
    return 0;
}
static int checkTempo(Lane &l){
    initMock(l);
    auto &s=mob(l,M_spitter,600,1000);
    l.cast(0);if(l.nshot||!s.pendingShot||s.next!=.8)return 1;
    l.elapsed=.79;l.cast(0);if(l.nshot)return 2;
    l.elapsed=.80;l.cast(0);if(l.nshot!=1||s.pendingShot||s.next<2.63)return 3;
    l.elapsed=s.next;l.cast(0);l.elapsed+=1;s.hp=0;l.cast(0);if(l.nshot!=1)return 4;
    initMock(l);
    l.p.bank=2;l.lootRng.state=742;
    l.materials(l.actors[0],M_pursuer);
    if(l.generated!=5||l.np!=3||l.p.bank!=0||l.loot[2].value!=1)return 5;
    initMock(l);
    mob(l,M_slasher_egg,330,220);mob(l,M_chaser,200,440);
    l.elapsed=4;l.arrivals();if(l.hatched!=1||l.live[1]!=1||l.ne!=2||l.species[0]!=M_slasher||l.kills)return 6;
    l.ns=2;l.birth(M_junkie,330,500);l.arrivals();
    if(l.children!=1||l.ne!=3||l.species[2]!=M_junkie||l.actors[2].x!=330)return 7;
    initMock(l);
    mob(l,M_baby_alien,1100,1015);auto &g=l.guns[0];
    l.ng=1;g.kind=6;g.tier=0;g.reach=170;l.clockRng[0].state=1;
    l.begin_flint(0,1);if(g.cd<1.08||g.cd>1.42)return 8;
    l.begin_flint(0,6);if(g.cd<.2||g.cd>.31)return 9;
    if(life(M_monk,14,false,10)!=14016||life(M_gargoyle,18,false,10)!=19637)return 10;
    for(int i=1;i<=20;i++){
        bool special=i==11||i==12||i==14||i==15;
        if(special?!(HORDE_GOLD[i]>0 && HORDE_GOLD[i]<1):HORDE_GOLD[i]!=1)return 11;
    }
    return 0;
}
API int cadence_tests(){
    auto *l=(Lane*)calloc(1,sizeof(Lane));if(!l)return -1;
    int result=checkTempo(*l);free(l);return result;
}
