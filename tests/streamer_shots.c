// Exercise the static scorer against the actual one-tick physics.
#define STREAMER
#include "bull_continuous.c"
#include <assert.h>

static float risk(World *w,int a){
    return shot_risk(w,w->shots,dx[a]*w->speed,dy[a]*w->speed);
}

int main(void){
    // Rounded wave 15 state from demo seed 153, tick 598.
    float row[STRIDE]={15,2048,1536,424.6f,1323.2f,90,90,485.5f};
    row[14]=1;row[17]=3;row[19]=60;row[21]=20;
    World w={0};
    initialize(&w,row,1,153,0);
    w.detailed=1;
    w.shots[0]=(Shot){456.71f,1290.90f,-418,274,17};
    float obs[OBS],ids[16]={0};
    observe(&w,1,obs,ids);
    for(int a=0;a<9;a++){
        World next=w;
        advance(&next,a);
        int hit=a!=2 && a!=3 && a!=7;
        assert((next.hp<90)==hit);
        assert((risk(&w,a)==.25f)==hit);
        assert(fabsf(obs[RISK+a]-risk(&w,a))<1e-5f);
    }
    // A crossing within a tick matters even when both endpoints are clear.
    w.lag=0;
    w.shots[0]=(Shot){w.x+45,w.y,-2400,0,17};
    assert(risk(&w,0)==.25f);
    // A wall blocks the same escape that works in the open.
    w.shots[0]=(Shot){w.x+45,w.y,-240,0,17};
    assert(risk(&w,3)<.25f);
    w.x=24;w.shots[0].x=69;
    assert(risk(&w,3)==.25f);
    // A shot that has already hit cannot be dodged in the swept model.
    w.shots[0]=(Shot){w.x+1,w.y,200,0,17};
    for(int a=0;a<9;a++)assert(risk(&w,a)==.25f);
    w.shots[0]=(Shot){w.x+120,w.y,600,0,17};
    for(int a=0;a<9;a++)assert(risk(&w,a)==0);
    return 0;
}
