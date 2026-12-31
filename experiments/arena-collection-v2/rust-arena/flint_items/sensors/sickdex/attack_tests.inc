API int values(int k,int w,int boosted,double pct,int *v){
    if(k<0||k>=TYPES||w<1||w>20)return -1;
    v[0]=int(life(k,w,boosted,pct));v[1]=int(power(k,w,boosted,false));return 0;
}
static void release(Lane &l){
    l.cast(0);
    l.elapsed=l.actors[0].next;l.cast(0);
}
static int examples(Lane &l){
    initMock(l);l.p.wave=8;mob(l,M_spitter,600,1000);release(l);
    if(l.nshot!=1||l.shots[0].u!=600||l.shots[0].value!=9||l.actors[0].next<1.8)return 1;
    initMock(l);l.p.wave=17;mob(l,M_junkie,700,1000);release(l);
    if(l.nshot!=1||l.shots[0].u!=500||l.shots[0].value!=24)return 2;
    initMock(l);l.p.wave=17;mob(l,M_buffer,500,1000);auto &t=mob(l,M_pursuer,600,1000);
    l.phys=.26;l.pulse(0);if(t.hp!=1379||t.damage!=35)return 3;
    initMock(l);l.p.wave=7;mob(l,M_slasher,650,1000);l.elapsed=.51;release(l);
    if(l.nz!=1||l.zones[0].dmg!=10)return 4;
    auto &z=l.zones[0];z.x=1000;z.y=970;z.angle=0;
    l.hazards(.01,1000,1000,1000,1000);if(l.p.hp!=100)return 5;
    l.phys=.545;l.hazards(.01,1000,1000,1000,1000);if(l.p.hp!=90)return 6;
    initMock(l);l.p.wave=20;mob(l,M_invoker,600,1000);l.elapsed=2;release(l);
    if(l.nz!=10||l.pillars!=10||l.zones[0].on!=.54)return 7;
    l.phys=.55;l.hazards(.01,1000,1000,1000,1000);if(l.p.hp!=68)return 8;
    initMock(l);l.p.wave=17;mob(l,M_colossus,600,1000);l.elapsed=2;release(l);
    if(l.pillars!=50)return 9;
    initMock(l);l.p.wave=11;mob(l,M_mom,600,1000);l.elapsed=2;release(l);
    if(l.slashes!=4)return 10;
    initMock(l);l.p.wave=20;mob(l,M_predator,600,1000);l.elapsed=2;l.actors[0].hp=40;release(l);
    if(l.bullets!=16)return 11;
    initMock(l);l.p.wave=13;mob(l,M_tentacle,600,1000);release(l);
    if(l.slashes!=2)return 12;
    return 0;
}
API int attack_tests(){
    auto *l=(Lane*)calloc(1,sizeof(Lane));if(!l)return -1;
    int result=examples(*l);free(l);return result;
}
