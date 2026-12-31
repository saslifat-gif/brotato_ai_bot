    // Slingshot only. Scene: inherited circle r=44, centre 21 ahead of the
    // projectile root. Use unscaled resource units; no homing or target binding.
    static constexpr double STONE_SPEED=2000.,STONE_RADIUS=44.;
    void startStones(uint32_t seed){
        bounceRng.state=motionStream(seed^0xc3958a1u,int(p.wave),0);
        for(int j=0;j<ng;j++)if(guns[j].kind==4){
            // First cooldown = reload. Later slots: fit to native opening frames.
            double cut=high(0,(10*clockRng[j].sample()-5)*j);
            guns[j].cd=high(0,guns[j].cd-cut/60.);
        }
    }
    Vec stoneAim(int i,double t,double h){
        int id=live[i];auto &a=actors[id];const auto &c=shape(id).hurt;
        return {a.x+c.x+(moves[i].x-a.x)*t/h,a.y+c.y+(moves[i].y-a.y)*t/h};
    }
    void pointStone(Stone &q,double dx,double dy){
        double d=length(dx,dy);
        q.u=d>1e-10?dx/d:1;q.v=d>1e-10?dy/d:0;
    }
    void launchStone(int j,double h){
        auto &g=guns[j];double at=g.cd;
        g.cd=high(0,at-h);
        if(at>h)return;
        const auto &m=SLOTS[ng*(ng-1)/2+j];
        double x=player.x+m.x,y=player.y+m.y,dx=0,dy=0,best=1e30;
        for(int i=0;i<ne;i++){
            int id=live[i];auto &a=actors[id];if(a.hp<=0)continue;
            auto &c=shape(id).hurt;
            double u=a.x+c.x-x,v=a.y+c.y-y,d=u*u+v*v;
            if(d<best && d<=sq(g.reach+c.r)){dx=u;dy=v;best=d;}
        }
        if(best==1e30)return;
        if(nstone>=96){err=2;return;}
        Stone &q=stones[nstone++];q={};q.at=at;q.gun=j;q.left=g.reach;
        pointStone(q,dx,dy);
        // Muzzle 18 relative to sprite -10; initial hitbox offset +21.
        q.x=x+29*q.u;q.y=y+29*q.v;
        g.cd=high(0,g.period*rate(p.attack)/rate(p.attack+crowd()+
                 (prev?0:fx.stationary_attack_speed))-(h-at));
        swings++;
    }
    bool eligible(const Stone &q,int id){
        if(actors[id].hp<=0)return false;
        for(int k=0;k<q.count;k++)if(q.seen[k]==id)return false;
        return true;
    }
    // First entry time for relative motion over [0,limit], including overlaps.
    static double entry(double x,double y,double vx,double vy,double r,double limit){
        double c=x*x+y*y-r*r;
        if(c<=0)return 0;
        double b=x*vx+y*vy;
        if(b>=0)return -1;
        double disc=b*b-(vx*vx+vy*vy)*c;
        if(disc<0)return -1;
        double dt=c/(-b+sqrt(disc));
        return dt<=limit?dt:-1;
    }
    void travel(Stone &q,double dt){
        double d=low(q.left,STONE_SPEED*dt);
        q.x+=d*q.u;q.y+=d*q.v;q.left-=d;q.at+=dt;
    }
    bool redirect(Stone &q,double h){
        int n=0;
        for(int i=0;i<ne;i++)n+=eligible(q,live[i]);
        if(!n)return false;
        int pick=int(bounceRng.sample()*n);
        for(int i=0;i<ne;i++)if(eligible(q,live[i]) && pick--==0){
            Vec pos=stoneAim(i,q.at,h);
            double dx=pos.x-q.x,dy=pos.y-q.y;
            if(dx*dx+dy*dy>sq(guns[q.gun].reach))longBounces++;
            pointStone(q,dx,dy);
            // No weapon-range cap after impact. A missed ray exits the map
            // within a diagonal plus off-edge hurtbox/muzzle allowance.
            q.left=length(p.width,p.height)+512;
            return true;
        }
        return false;
    }
    void impact(Stone &q,int i,double h){
        int id=live[i];Actor &a=actors[id];auto &g=guns[q.gun];
        bool crit=damage.random()<g.crit;
        double amount=g.damage;
        if(p.trait==8)amount=high(1,floor(.5+g.raw*(1+.01*(p.pct+((player.u||player.v)?40:0)-floor(p.cash/15)))));
        deal(a,high(1,floor(.5+hit_power(a,amount,crit,g))));
        stoneHits++;if(q.count){bounces++;throughHits++;}
        double old=fx.knockback,x=a.x,y=a.y;
        fx.knockback=q.count?0:high(0,5+old);
        secondary(a,crit);fx.knockback=old;
        // Preserve the push when piece() commits the predicted actor position.
        moves[i].x+=a.x-x;moves[i].y+=a.y-y;
        double now=phys+q.at;
        if(now+1e-10>=siphon && damage.random()<p.leech){
            double before=p.hp;heal(1);leechHP+=int(p.hp-before);siphon=now+.1;
        }
        q.seen[q.count++]=id;
        if(q.count>1+int(g.tier) || !redirect(q,h))q.left=0;
    }
    void advanceStones(double h){
        // Re-evaluate after each collision: another shot may have killed or
        // displaced the intended target. Work in time order, not weapon order.
        double cursor=0;
        while(true){
            int shot=-1,slot=-1;double first=h+1;
            for(int j=0;j<nstone;j++){
                Stone &q=stones[j];if(q.left<=0)continue;
                if(q.at<cursor)travel(q,cursor-q.at);
                if(q.left<=0)continue;
                double limit=low(h-q.at,q.left/STONE_SPEED);
                for(int i=0;i<ne;i++){
                    int id=live[i];if(!eligible(q,id))continue;
                    Vec pos=stoneAim(i,q.at,h);auto &a=actors[id];
                    double dt=entry(q.x-pos.x,q.y-pos.y,STONE_SPEED*q.u-(moves[i].x-a.x)/h,
                        STONE_SPEED*q.v-(moves[i].y-a.y)/h,STONE_RADIUS+shape(id).hurt.r,limit);
                    if(dt>=0 && q.at+dt<first){first=q.at+dt;shot=j;slot=i;}
                }
            }
            if(shot<0)break;
            Stone &q=stones[shot];cursor=low(h,first);travel(q,high(0,cursor-q.at));
            impact(q,slot,h);
        }
        int keep=0;
        for(int j=0;j<nstone;j++){
            auto &q=stones[j];if(q.left<=0)continue;
            travel(q,high(0,h-q.at));q.at=0;
            if(q.left>1e-9)stones[keep++]=q;
            else stoneMisses++;
        }
        nstone=keep;
    }
    void medical(){
        for(int i=0;i<nturrets;i++){
            auto &t=turrets[i];
            if(t.arrival>0 && t.arrival<=phys){
                double old=p.hp;heal(medPower);medHP+=int(p.hp-old);t.arrival=0;
            }
            if(phys<t.next || p.hp>=p.maxhp || t.arrival>0)continue;
            double dist=length(player.x-t.x,player.y-t.y);
            if(dist>400)continue;
            t.next=phys+2.;t.arrival=phys+high(.001,dist/3000.);
        }
    }
