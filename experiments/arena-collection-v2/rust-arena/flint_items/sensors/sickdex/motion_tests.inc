// Test-only isolated single-lane fixtures. No calls to training or game code.
API double speed_sample(int role,uint32_t seed,int slot,double age,int boosted){
    if(role<0||role>=TYPES)return -1;
    Motion m={};m.state=motionStream(seed,1,slot);
    m.base=SPECS[role].speed+m.jitter(SPECS[role].randomization);
    m.boosted=boosted;
    return actualSpeed(role,m,age,1.);
}
static void initMock(Lane &l){
    memset(&l,0,sizeof l);l.p.wave=1;l.configured=true;l.motionSeed=89310001;l.speedScale=1;
    l.player={1000,1000,0,0};l.p.width=2200;l.p.height=2000;
    l.p.hp=l.p.maxhp=100;l.p.duration=l.left=60;
}
static Actor &mob(Lane &l,int kind,double x,double y){
    int id=l.spawned++;
    l.species[id]=kind;l.plan[id].hp=100;l.plan[id].damage=4;
    l.spawn(id);auto &a=l.actors[id];a.x=x;a.y=y;return a;
}
static int checkMotion(Lane &l){
    initMock(l);
    auto &egg=mob(l,M_slasher_egg,800,800);
    l.move(1000,1000,PHYS);
    if(egg.walk||l.moves[0].x!=egg.x||l.moves[0].y!=egg.y)return 1;
    initMock(l);
    auto &p=mob(l,M_pursuer,1200,1000);
    for(int i=0;i<=11;i++){
        l.phys=i+.001;l.move(1000,1000,PHYS);
        if(fabs(l.moves[0].u+low(600,150+45*i))>1e-6)return 2;
    }
    p.x=1020;l.piece(PHYS,1000,1000,1000,1000,0,0);
    if(l.resets!=1||p.walk!=150||fabs(p.motion.since-l.phys)>1e-7)return 3;
    initMock(l);
    auto &buffer=mob(l,M_buffer,400,1000);
    auto &first=mob(l,M_pursuer,500,1000);
    auto &other=mob(l,M_chaser,610,1000);
    auto &far=mob(l,M_pursuer,780,1000);
    l.phys=.24;l.move(1000,1000,PHYS);if(l.casts)return 4;
    l.phys=.25;l.move(1000,1000,PHYS);
    if(l.casts!=1||!first.motion.boosted||other.motion.boosted||first.walk!=225)return 5;
    l.phys=4.24;l.move(1000,1000,PHYS);if(l.casts!=1)return 6;
    l.phys=4.25;l.move(1000,1000,PHYS);
    if(l.casts!=2||other.walk!=570||far.motion.boosted||first.walk!=405)return 7;
    l.phys=11;l.move(1000,1000,PHYS);if(l.casts!=2||first.walk!=675||far.walk!=600)return 8;
    l.fx.remove_speed=5;l.fx.slow_cap=20;
    for(int i=0;i<6;i++)l.secondary(first,false);
    l.speedScale=.92;l.move(1000,1000,PHYS);
    if(fabs(first.walk-675*.8*.92)>1e-6)return 9;
    initMock(l);
    mob(l,M_spitter,900,1000);l.move(1000,1000,PHYS);
    if(l.moves[0].u!=-200)return 10;
    l.actors[0].x=300;l.move(1000,1000,PHYS);
    if(l.moves[0].u!=200)return 11;
    int kinds[]={M_charger,M_horned_charger,M_bruiser,M_horned_bruiser};
    double rates[]={900,925,1000,1000};
    for(int j=0;j<4;j++){
        initMock(l);
        auto &a=mob(l,kinds[j],790,1000);
        l.move(1000,1000,PHYS);
        if(l.charges!=1||l.moves[0].u!=0||fabs(a.launch-.4)>1e-7||fabs(a.stop-1.15)>1e-7)return 12;
        l.phys=.395;l.move(1000,1300,.01);
        if(fabs(l.moves[0].u-.5*rates[j])>1e-6||l.moves[0].v)return 13;
        l.phys=.51;l.move(1000,1300,PHYS);
        if(fabs(l.moves[0].u-rates[j])>1e-6||l.moves[0].v)return 14;
        l.phys=1.15;l.move(1000,1000,PHYS);if(a.stop>=0||l.charges!=1)return 15;
        l.phys=a.motion.ready+.001;l.move(1000,1000,PHYS);
        if(l.charges!=2)return 16;
    }
    initMock(l);
    auto &br=mob(l,M_bruiser,100,100);
    l.move(1000,1000,PHYS);
    if(!br.motion.haveTarget||fabs(hypot(l.moves[0].u,l.moves[0].v)-300)>.00001)return 17;
    initMock(l);
    auto &e=mob(l,M_baby_alien,500,500);
    if(e.walk!=speed_sample(M_baby_alien,l.motionSeed,0,0,0))return 18;
    return 0;
}
API int motion_tests(){
    auto *lane=(Lane*)calloc(1,sizeof(Lane));if(!lane)return -1;
    int result=checkMotion(*lane);free(lane);return result;
}
// Two-point motion diagnostic: interpolated observed player positions as input,
// enemy state from the first packet only, no wave rewards or combat inference.
API int replay_mob(const double *row,double *out,int legacy){
    auto *ptr=(Lane*)calloc(1,sizeof(Lane));if(!ptr)return -1;
    auto &l=*ptr;initMock(l);
    auto &e=mob(l,M_pursuer,row[0],row[1]);
    e.motion.since=-row[2];e.motion.boosted=row[3]!=0;
    double duration=row[8];
    for(double t=0;t<duration-1e-9;){
        double h=low(PHYS,duration-t),f=t/duration;
        double x=row[4]+f*(row[6]-row[4]),y=row[5]+f*(row[7]-row[5]);
        l.phys=t;
        if(legacy){
            double a=x-e.x,b=y-e.y,r=high(1e-8,hypot(a,b));
            l.moves[0]={e.x+h*330*a/r,e.y+h*330*b/r,330*a/r,330*b/r};
        }else l.move(x,y,h);
        auto &m=l.moves[0];
        if(contact(e.x-x,e.y-y,m.x-e.x-h*(row[6]-row[4])/duration,m.y-e.y-h*(row[7]-row[5])/duration,l.shape(0).attack))
            e.motion.since=t+h;
        static_cast<Body&>(e)=m;t+=h;
    }
    out[0]=e.x;out[1]=e.y;free(ptr);return 0;
}
