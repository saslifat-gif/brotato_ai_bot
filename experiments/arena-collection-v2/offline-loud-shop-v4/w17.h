// D5 wave 17 only. Combat-state estimates, never part of the policy feature vector.
// Slots match W17_ROLE in native.py. The legacy D5 reference (Bull, match 021)
// carried +10% enemy HP. Use unmodified observations from matches 030 and 031.
namespace w17 {
enum Role { Ordinary, Pursuer, Buffer, Helmet, Spawner, Tentacle, Junkie, Count };
struct Stats { double hp, damage, speed, boostedHP, boostedDamage; };
constexpr Stats stats[Count]={
    {}, {552,28,150,1379,35}, {95,15,150,0,0}, {101,24,0,252,30},
    {36,20,120,91,26}, {588,24,175,1470,30}, {97,24,300,242,30}
};
constexpr double pulseRadius=300, firstPulse=.35, cooldown=4, retryDelay=.25;
inline double sprint(const ChaseState &s,double now){
    // Step once per second, not +50% applied to already accumulated speed.
    return (s.boosted?225.:150.) + 45.*clip(floor(now-s.since+1e-8),0.,10.);
}
inline void spawn(Actor &a,int role,double now){
    a.effect={role,false,now,now+firstPulse};
    if(!role)return;
    const auto &base=stats[role];
    a.hp=base.hp;a.damage=base.damage;
    if(base.speed>0){
        double ratio=base.speed/high(a.walk,1e-9);
        a.u*=ratio;a.v*=ratio;a.walk=base.speed;
    }
}
inline bool boost(Actor &a,double now){
    auto &s=a.effect;
    const auto &base=stats[s.role];
    if(a.hp<=0 || s.boosted || !base.boostedHP || a.elite || a.boss)return false;
    s.boosted=true;
    // Injured targets were seen returning to full boosted HP on transformation.
    a.hp=base.boostedHP;a.damage=base.boostedDamage;
    double prev=a.walk;
    a.walk=s.role==Pursuer?sprint(s,now):prev*1.5;
    if(prev>0){a.u*=a.walk/prev;a.v*=a.walk/prev;}
    return true;
}
inline void pulse(Actor &src,Actor *actors,const int *live,int n,double now,int &nBuffed){
    if(src.hp<=0 || src.effect.role!=Buffer || now+1e-8<src.effect.nextPulse)return;
    bool cast=false;
    for(int i=0;i<n;i++){
        Actor &a=actors[live[i]];
        if(sq(a.x-src.x)+sq(a.y-src.y)>sq(pulseRadius))continue;
        if(boost(a,now)){
            cast=true;
            if(a.effect.role==Pursuer)nBuffed++;
        }
    }
    src.effect.nextPulse=now+(cast?cooldown:retryDelay);
}
inline double bufferVelocity(double r){
    return r<500?-150:r>540?150:0;
}
}
