struct AttackSpec{
    double hp,hpStep,damage,damageStep,velocity,power,powerStep,initial,period,jitter,nearD,farD,count,spread,scatter;
};
#include "attack_specs.inc"
#include "tempo.inc"
static_assert(sizeof(ATTACKS)/sizeof(AttackSpec)==TYPES,"roster order");
inline double roundedD5(double x){return high(1,floor(.50000001+x));}
inline double scaleD5(int k,int wave,bool hp){
    if(k==M_mom)return 1.05;
    if(hp&&(k==M_predator||k==M_invoker))return 1.05;
    return 1.4;
}
static double life(int k,int w,bool boost,double pct){
    auto &s=ATTACKS[k];
    return roundedD5(floor(s.hp+s.hpStep*(w-1))*scaleD5(k,w,true)*(boost?2.5:1.)*high(0,1+.01*pct));
}
static double power(int k,int w,bool boost,bool shot){
    auto &s=ATTACKS[k];
    double base=shot?s.power+s.powerStep*(w-1):s.damage+s.damageStep*(w-1);
    return roundedD5(base*scaleD5(k,w,false)*(boost?1.25:1.));
}
struct Warning {
    double x,y,u,v,angle,on,off,dmg;
    int owner;bool circle,cancel;
};
