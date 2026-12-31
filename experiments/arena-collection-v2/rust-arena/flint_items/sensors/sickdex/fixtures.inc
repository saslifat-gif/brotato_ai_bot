// Synthetic cases only: entry points never participate in campaign state.
API int corner_probe(double x,double y,double dx,double dy,double ux,double uy,double r){
    return blade(x,y,dx,dy,ux,uy,r);
}
API int volume_tests(int charger,int bruiser,int baby){
    if(!contact(0,26.019,0,0,SHOT_VOL)||contact(0,26.04,0,0,SHOT_VOL))return 1;
    if(!contact(-80,-12,160,0,SHOT_VOL)||contact(-80,27,160,0,SHOT_VOL))return 2;
    if(!loot_overlap(48,-24,0,0)||loot_overlap(48.01,-24,0,0))return 3;
    if(!loot_overlap(0,-72,0,0)||loot_overlap(0,24.1,0,0))return 4;
    if(loot_overlap(47,23,0,0)||!loot_overlap(-150,-24,300,0))return 5;
    if(!contact(-1,43,0,0,PROFILES[charger].attack)||contact(-1,43.01,0,0,PROFILES[charger].attack))return 6;
    if(!contact(1,46,0,0,PROFILES[bruiser].attack)||contact(1,46.1,0,0,PROFILES[bruiser].attack))return 7;
    if(!blade(0,64,0,0,1,0,PROFILES[charger].hurt.r)||blade(0,64.1,0,0,1,0,PROFILES[charger].hurt.r))return 8;
    if(!blade(0,100,0,0,0,1,32)||blade(0,100,0,0,1,0,32))return 9;
    if(blade(103,47,0,0,1,0,32)||!blade(145,40,-90,0,1,0,32))return 10;
    if(!rounded(166,0,0,0,ITEM_VOL,150)||rounded(166.1,0,0,0,ITEM_VOL,150))return 11;
    Lane *ptr=(Lane*)calloc(1,sizeof(Lane));if(!ptr)return 99;
    auto &l=*ptr;l.ng=1;l.ne=1;l.live[0]=0;l.species[0]=baby;l.p.hp=20;l.p.maxhp=20;
    auto &a=l.actors[0];a.x=180;a.y=15;a.hp=100;a.launch=-1;l.moves[0]=a;
    auto &g=l.guns[0];g.kind=6;g.damage=6;g.reach=170;g.period=1;
    l.fire(.01);
    if(l.swings!=1||a.hp!=100)return 12;
    for(int i=0;i<20;i++)l.advance_flints(.01,0,0);
    if(a.hp!=94)return 13;
    l.begin_flint(0,1);
    for(int i=0;i<20;i++)l.advance_flints(.01,0,0);
    if(a.hp!=88)return 14;
    free(ptr);return 0;
}
