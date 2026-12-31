// Cost prior for the existing 9 moves. Read only the player and currently
// visible objects from the same packed observation passed to the Transformer.
// No change to the simulator, its time step or any currency or health updates.
#include "combat.cpp"
struct Style {double gather,coast,orbit,avoid,sharp,radius;};
static void policy(const Lane& l,const double *dir,float *cost,const Style& s,const float* base){
    auto p=l.frame[0];double x=p[0],y=p[1],w=p[2],h=p[3],speed=p[6];
    double cx=(x-w*.5)/(w*.5),cy=(y-h*.5)/(h*.5),r=length(cx,cy);
    double radius=s.radius==1?.67:s.radius;
    double ox=-cy+(radius-r)*cx*2.6,oy=cx+(radius-r)*cy*2.6;
    double os=length(ox,oy);if(os>.01){ox/=os;oy/=os;}else{ox=1;oy=0;}
    double vx=dir[2*int(p[7])],vy=dir[2*int(p[7])+1];
    double heat[9]={},loot[9]={},worst[9]={};
    double closest=1e20;int count=0;
    for(int i=1;i<l.nf;i++){
        const float *o=l.frame[i];int kind=int(o[0]);
        double rx=o[1]-x,ry=o[2]-y,r2=rx*rx+ry*ry;
        if(kind==4 && s.gather>0){
            if(r2<sq(109)||r2>sq(840))continue;
            double d=sqrt(r2);double weight=1/(1+r2/sq(320));
            for(int j=1;j<9;j++){
                double a=(rx*dir[2*j]+ry*dir[2*j+1])/d;
                loot[j]+=weight*(a+.45*sq(high(0,a)));
            }
        }
        if(kind!=1&&kind!=2)continue;
        if(kind==1){closest=low(closest,r2);if(r2<sq(450))count++;}
        if(s.avoid<=0||r2>sq(650))continue;
        // Relative closest approach, with shorter prediction for turning enemies.
        double horizon=kind==1?.36:.48;
        double rad=o[5]+21;
        for(int j=0;j<9;j++){
            double u=o[3]-speed*dir[2*j],v=o[4]-speed*dir[2*j+1];
            double t=clip(-(rx*u+ry*v)/(1+u*u+v*v),0,horizon);
            double d2=sq(rx+u*t)+sq(ry+v*t);
            if(d2>sq(rad+120))continue;
            double gap=sqrt(d2)-rad;
            double q=clip(1-gap/(kind==2?58:100),0,1.35)*(1-.52*t/horizon);
            double danger=q*q*(kind==2?1.3:1);
            worst[j]=high(worst[j],danger);
            heat[j]+=danger;
        }
    }
    // Approach the outer edge of thrust range with a health cushion.
    // Negative orbit selects the melee prior. It backs off when low.
    double press[9]={};
    double ideal=l.p.trait==10?27:132;
    if(s.orbit<0 && closest<sq(640) && p[5]>0){
        double hp=clip((p[4]/p[5]-.48)/.35,0,1);
        for(int i=1;i<l.nf;i++){
            const float *o=l.frame[i];if(int(o[0])!=1)continue;
            double rx=o[1]-x,ry=o[2]-y,d2=sq(rx)+sq(ry);
            if(d2>closest+sq(75))continue;
            for(int j=0;j<9;j++){
                double d=length(rx+.14*(o[3]-speed*dir[2*j]),ry+.14*(o[4]-speed*dir[2*j+1]));
                press[j]+=hp*clip((fabs(sqrt(d2)-ideal)-fabs(d-ideal))/60,-1,1);
            }
        }
    }
    double scale=1;
    for(double v:loot)scale=high(scale,v);
    double gather=s.gather*(count>7?.25:count>3?.6:1.);
    double orbit=(s.orbit<0?2:s.orbit)*(count==0?.32:count<4?.65:1);
    if(p[8]<7)orbit*=.45;
    for(int j=0;j<9;j++){
        double ax=dir[j*2],ay=dir[j*2+1];
        double score=high(0,-s.orbit)*clip(press[j],-1.4,1.4)+gather*loot[j]/scale+s.coast*(vx*ax+vy*ay)+orbit*(ox*ax+oy*ay);
        double nx=x+speed*ax*.38,ny=y+speed*ay*.38;
        double wall=clip((120-low(low(nx-24,w-24-nx),low(ny-36,h-12-ny)))/150,0,2);
        score-=s.avoid*(1.25*worst[j]+.38*heat[j]+.78*wall);
        if(!j)score-=.5*s.coast;
        cost[j]=float(base[j]-s.sharp*(base[j]-cost[j])-score);
    }
}
API void steer(const Pool *pool,int n,float *cost,const Style *cfg,const float *rows){
    for(int i=0;i<n;i++){
        const Lane &l=pool->lanes[i];
        if(!l.status)policy(l,pool->dirs,cost+9*i,cfg[i],rows+i*WIDTH+1360);
    }
}
