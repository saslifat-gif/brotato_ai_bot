enum StyleId {Follow, StandOff, Orbit, Waypoint, Wander, Fixed};
struct MotionSpec {
    double speed;
    int randomization;
    StyleId style;
    double distance;
    int variation,boostable;
    double charge,trigger,windup,duration;
    int cooldown,jitter;
    double recovery;
    int walls;
};
#include "motion_specs.inc"
// No global PRNG or cross-lane pointers. Counterfactual copies carry their own streams.
struct Motion {
    double base,since,ready,recover,pulse,target,tx,ty;
    uint32_t state;
    bool boosted,haveTarget;
    double sample(){
        state^=state<<13;state^=state>>17;state^=state<<5;
        return double(state)/4294967296.;
    }
    int jitter(int n){return n?int(sample()*(2*n+1))-n:0;}
};
static uint32_t motionStream(uint32_t seed,int wave,int slot){
    uint32_t x=seed+0x9e3779b9u*uint32_t(slot+1)+0x632be5abu*uint32_t(wave);
    x=(x^(x>>16))*0x7feb352du;x=(x^(x>>15))*0x846ca68bu;x^=x>>16;
    return x?x:1;
}
static double actualSpeed(int kind,const Motion &m,double now,double multiplier){
    double ramp=kind==M_pursuer?RAMP_STEP*clip(floor((now-m.since+1e-9)/RAMP_DT),0,RAMP_COUNT):0;
    return (m.base*(m.boosted?BOOST_SCALE:1.)+ramp)*multiplier;
}
