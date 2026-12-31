static void reset_stones(Lane &l,int n,int tier=0){
    memset(&l,0,sizeof l);
    l.p.trait=1;l.ng=1;l.ne=n;l.p.leech=1;l.p.hp=3;l.p.maxhp=22;l.p.width=l.p.height=3000;
    l.p.wave=1;l.player={100,394,0,0};l.guns[0]={10,300,1,0,2,0,double(tier),4,10};
    l.bounceRng.state=1781591;
    for(int i=0;i<n;i++){
        l.live[i]=i;auto &a=l.actors[i];a.x=310+390*i;a.y=409;a.hp=60;a.launch=-1;
        l.moves[i]=a;
    }
}
static int fixtures(Lane &l){
    for(int t=0;t<4;t++){
        reset_stones(l,2+t,t);
        l.fireSMG(.001);if(l.nstone!=1||l.stoneHits)return 10;
        for(int k=0;k<250 && l.nstone;k++){l.advanceStones(PHYS);l.phys+=PHYS;}
        if(l.stoneHits!=2+t||l.bounces!=1+t||l.nstone||!l.longBounces)return 11+t;
        if(l.cnt.knockbacks!=1 || l.moves[0].x<=310 || l.leechHP!=2+t)return 15;
        for(int i=0;i<2+t;i++)if(l.actors[i].hp!=50)return 16;
    }
    reset_stones(l,2);l.fireSMG(.01);
    // Dead aim target, live interceptor, first travel budget not yet spent.
    l.actors[0].hp=0;l.actors[1].x=l.moves[1].x=414;
    l.advanceStones(.15);
    if(l.actors[1].hp!=50||l.nstone)return 20;
    reset_stones(l,2);l.fireSMG(.01);
    l.actors[0].hp=0;l.advanceStones(.16);
    if(l.nstone||l.stoneHits||l.stoneMisses!=1)return 21;
    reset_stones(l,1);l.fireSMG(.01);
    l.moves[0].y+=420;l.advanceStones(.15);
    if(l.stoneHits||l.nstone)return 22;
    reset_stones(l,2);l.fireSMG(.01);
    l.actors[1].x=l.moves[1].x=260;l.advanceStones(.036);
    if(l.actors[1].hp!=50||l.actors[0].hp!=60||l.leechHP!=1)return 23;
    l.advanceStones(.025);
    if(l.stoneHits!=2||l.leechHP!=1)return 24;
    reset_stones(l,2);l.fx.knockback=-12;l.fireSMG(.01);l.advanceStones(.4);
    if(l.cnt.knockbacks||l.fx.knockback!=-12||l.stoneHits!=2)return 25;
    reset_stones(l,2);l.fireSMG(.01);l.advanceStones(.08);
    if(l.stoneHits!=1||!l.nstone)return 26;
    l.actors[1].hp=0;l.ne=3;l.live[2]=2;l.actors[2].hp=80;
    l.actors[2].x=1110;l.actors[2].y=409;l.moves[2]=l.actors[2];
    l.advanceStones(.6);if(l.actors[2].hp!=70||l.nstone)return 27;
    // Both local and distant targets are selected, using the independent stream.
    reset_stones(l,3);
    l.actors[1].x=l.moves[1].x=480;l.actors[2].y=l.moves[2].y=1100;
    Lane::Stone q={};q.x=310;q.y=400;q.seen[0]=0;q.count=1;
    for(int k=0;k<1000;k++)if(!l.redirect(q,.01))return 30;
    if(l.longBounces<430||l.longBounces>570)return 31;
    // Collinear and grazing geometry, moving crossing between endpoints.
    if(fabs(Lane::entry(-100,30,100,0,30,2)-1)>1e-10 ||
       Lane::entry(-100,31,100,0,30,2)>=0 ||
       Lane::entry(-100,0,0,0,30,2)>=0 ||
       Lane::entry(-100,100,200,-200,5,1)<0)return 32;
    reset_stones(l,1);l.guns[0].cd=55./60;l.startStones(111);
    for(int i=0;i<54;i++)l.fireSMG(PHYS);
    if(l.nstone||l.swings)return 33;
    l.fireSMG(PHYS+1e-10);if(l.nstone!=1||l.swings!=1)return 34;
    reset_stones(l,1);l.ng=6;
    for(int i=0;i<6;i++){l.guns[i]=l.guns[0];l.guns[i].cd=55./60;l.clockRng[i].state=motionStream(201,1,i);}
    l.startStones(201);
    for(int i=0;i<6;i++)if(l.guns[i].cd>55./60||l.guns[i].cd<(55.-5*i)/60.)return 35;
    l.nturrets=1;l.medPower=3;l.turrets[0]={550,394,2,0};l.phys=2;l.medical();
    if(l.turrets[0].arrival||l.medHP)return 36;
    l.player.x=300;l.medical();l.phys=2.1;l.medical();l.phys=3.9;l.medical();
    if(l.medHP!=3)return 37;
    return 0;
}
API int dex_tests(){
    Lane *s=(Lane*)calloc(1,sizeof(Lane));if(!s)return 1;
    int result=fixtures(*s);free(s);return result;
}
