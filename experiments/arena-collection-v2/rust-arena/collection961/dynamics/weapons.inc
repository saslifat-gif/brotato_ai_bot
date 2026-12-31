    // 1 SMG, 2 shotgun, 3 pistol, 4 slingshot, 5 stick, 6 ghost flint.
    double rate(double value){return value>=0?1+value*.01:1/(1-value*.01);}
    void deal(Actor &a,double amount,bool ability=false){
        if(a.hp<=0)return;
        dealt+=low(amount,a.hp);a.hp-=amount;
        if(a.hp<=0){drop(a);if(ability)passive++;}
    }
    void explode(){
        procs++;
        for(int j=0;j<ne;j++){
            auto &a=actors[live[j]];
            if(a.hp<=0||sq(a.x-player.x)+sq(a.y-player.y)>sq(p.reach+a.body))continue;
            deal(a,p.burst*(damage.random()<p.crit?1.5:1.),true);
        }
    }
    int nearest(double x,double y,double reach,const int *exclude=nullptr,int used=0){
        int id=-1;double dmin=sq(reach);
        for(int j=0;j<ne;j++){
            int k=live[j];auto &a=actors[k];if(a.hp<=0)continue;
            double d=sq(a.x-x)+sq(a.y-y);if(d>dmin)continue;
            bool seen=false;for(int h=0;h<used;h++)if(exclude[h]==k)seen=true;
            if(!seen){id=k;dmin=d;}
        }
        return id;
    }
    void lucky(){
        if(!ne||damage.random()>=.75)return;
        int offset=int(damage.random()*ne);
        for(int i=0;i<ne;i++){
            auto &a=actors[live[(offset+i)%ne]];if(a.hp<=0)continue;
            procs++;deal(a,high(1,floor(.5+(1+.15*p.chance)*(1+.01*p.pct))),true);break;
        }
    }
    void hit(Gun &g,Actor &a,double amount,int index){
        if(a.hp<=0)return;
        bool crit=damage.random()<g.crit;
        deal(a,hit_power(a,amount,crit,g));
        secondary(a,crit);
        if(phys>=siphon && damage.random()<p.leech){heal(1);siphon=phys+.1;}
        if(a.hp<=0&&g.kind==6){
            const int thresholds[]={20,18,16,12};
            if(++stacks[index]%thresholds[int(g.tier)]==0){bonus++;procs++;}
        }
    }
    void ray(Gun &g,int index,double ux,double uy,int pierce,double scale,double amount){
        int ids[5],count=0;double dist[5];
        for(int j=0;j<ne;j++){
            int id=live[j];auto &a=actors[id];if(a.hp<=0)continue;
            double x=a.x-player.x,y=a.y-player.y,z=x*ux+y*uy;
            if(z<0||z>g.reach+a.body||fabs(y*ux-x*uy)>a.body+6)continue;
            int pos=count;
            while(pos>0&&dist[pos-1]>z){
                if(pos<=pierce){ids[pos]=ids[pos-1];dist[pos]=dist[pos-1];}
                --pos;
            }
            if(pos<=pierce){ids[pos]=id;dist[pos]=z;if(count<=pierce)count++;}
        }
        for(int j=0;j<count;j++){
            auto &a=actors[ids[j]];hit(g,a,amount,index);
            if(!a.boss&&!a.elite){double push=p.trait==9?14:4;a.x=clip(a.x+ux*push,0,p.width);a.y=clip(a.y+uy*push,0,p.height);}
            amount*=scale;
        }
    }
    #include "thrust.inc"
    #include "smg.inc"
    void fire(double h){
        if(p.trait==1 || (ng && guns[0].kind==4)){fireSMG(h);return;}
        bool moving=player.u!=0||player.v!=0;
        int keep=0;
        for(int j=0;j<nh;j++){
            Hit q=pending[j];if(q.when>phys){pending[keep++]=q;continue;}
            auto &a=actors[q.id];if(a.hp<=0)continue;
            deal(a,q.damage);
            if(phys>=siphon&&damage.random()<p.leech){heal(1);siphon=phys+.1;}
        }
        nh=keep;
        for(int i=0;i<ng;i++){
            auto &g=guns[i];g.cd=high(0,g.cd-h);if(g.cd>0||(moving&&p.trait==9))continue;
            if(g.kind==6){
                double extra=bonus+crowd()+(prev?0:fx.stationary_attack_speed);
                begin_flint(i,rate(p.attack+extra));
                continue;
            }
            int target=nearest(player.x,player.y,g.reach);if(target<0)continue;
            auto &a=actors[target];double dx=a.x-player.x,dy=a.y-player.y;
            double d=high(.001,length(dx,dy)),ux=dx/d,uy=dy/d;
            double amount=g.damage;
            double extra=bonus+crowd()+(prev?0:fx.stationary_attack_speed);
            g.cd=g.period*rate(p.attack)/rate(p.attack+extra);
            if(p.trait==8)amount=high(1,floor(.5+g.raw*(1+.01*(p.pct+(moving?40:0)-floor(p.cash/15)))));
            swings++;
            if(g.kind==1&&p.pierce==0){
                if(nh>=MAX_QUEUE){err=2;return;}
                pending[nh++]={phys+d/3000,amount*(damage.random()<g.crit?g.mult:1.),target};
            }else if(g.kind==4){
                int seen[5],id=target;
                for(int j=0;j<=1+int(g.tier)&&id>=0;j++){
                    auto &v=actors[id];seen[j]=id;hit(g,v,amount,i); // native Slingshot bounces retain full damage
                    if(j<1+int(g.tier))id=nearest(v.x,v.y,1e6,seen,j+1);
                }
            }else if(g.kind==5){
                for(int j=0;j<ne;j++){
                    auto &v=actors[live[j]];if(v.hp<=0)continue;
                    double x=v.x-player.x,y=v.y-player.y,z=clip(x*ux+y*uy,0,g.reach);
                    if(sq(x-z*ux)+sq(y-z*uy)<=sq(v.body+15))hit(g,v,amount,i);
                }
            }else{
                int pellets=g.kind==2?(g.tier==3?6:4):1;
                int through=int(low(4,p.pierce+(g.kind==2?(g.tier==3?3:2):g.kind==3?1:0)));
                for(int j=0;j<pellets;j++){
                    double angle=(j-.5*(pellets-1))*.087;
                    double co=cos(angle),si=sin(angle);
                    ray(g,i,ux*co-uy*si,ux*si+uy*co,through,g.kind==2?.7:.5,amount);
                }
            }
        }
    }
