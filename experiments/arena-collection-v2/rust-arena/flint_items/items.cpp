#include "turn.cpp"
#include "route.cpp"
// Pure mechanics unit fixtures. No fixture state can enter a campaign pool.
API int tests(){
    auto p=(Lane*)calloc(1,sizeof(Lane));if(!p)return 100;
    auto& l=*p;
    l.p.hp=4;l.p.maxhp=30;l.p.cap=300;l.p.raw_hp=30;l.p.xp_gain=1;
    l.fx.heal_when_pickup_gold=100;l.fx.chance_double_gold=100;
    l.pickup(2);
    if(l.p.hp!=5||l.p.cash!=4||l.p.xp!=2||l.cnt.doubles!=1)return 1;
    l.fx.consumable_heal=2;l.fx.fruit_heal=3;l.pickup(-1);
    if(l.p.hp!=10||l.crates||l.cnt.fruits!=1)return 2;
    l.fx.crate_heal=3;l.fx.item_box_gold=15;l.pickup(-2);
    if(l.p.hp!=15||l.crates!=1||l.p.cash!=19)return 3;
    l.fx.legendary_heal=100;l.pickup(-3);
    if(l.p.hp!=30||l.crates!=2||l.cnt.legendary!=1)return 4;
    l.ne=2;l.live[0]=0;l.live[1]=1;
    auto& a=l.actors[0];a.hp=l.actors[1].hp=l.plan[0].hp=100;
    l.fx.community=1;if(l.crowd()!=2)return 5;
    l.fx.giant_crit_damage=10;l.fx.crit_major=1;
    Gun g={};g.mult=2;
    if(l.hit_power(a,10,true,g)!=30||l.hit_power(a,10,false,g)!=10)return 6;
    a.elite=1;if(l.hit_power(a,10,true,g)!=21)return 7;
    a.elite=0;a.launch=-1;l.fx.knockback=5;a.x=100;a.y=100;l.p.width=l.p.height=600;
    l.secondary(a,false);if(a.x<=100)return 8;
    a.hp=0;l.fx.gold_on_crit_kill=100;l.fx.heal_on_crit_kill=100;l.p.hp=24;
    l.secondary(a,true);
    if(l.p.cash!=35||l.p.hp!=25||l.crowd()!=1)return 9;
    l.fx.hit_protection=1;l.touch(10);if(l.p.hp!=25||l.fx.hit_protection)return 10;
    free(p);return 0;
}
API int configure(Pool* p,int i,const double* fx,int nf,const double* rates,int ns){
    if(!p || i<0 || i>=p->n || nf*sizeof(double)!=sizeof(Lane::Buffs))return -1;
    Lane &l=p->lanes[i];
    if(ns!=l.ns)return -2;
    memcpy(&l.fx,fx,sizeof(l.fx));
    memcpy(l.dropinfo,rates,sizeof(double)*2*ns);
    return 0;
}
API int counters(Pool* p,int i,double *v,int n){
    if(!p || i<0 || i>=p->n || n*sizeof(double)!=sizeof(Lane::Counts))return -1;
    memcpy(v,&p->lanes[i].cnt,sizeof(Lane::Counts));return 0;
}
