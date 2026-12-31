    // Keep a single delivery queue: target order is sampled at firing,
    // travel delay at 3000 units/s. Not a continuous projectile solver.
    void enqueue(int id,double d,double factor,int gun){
        if(nh>=MAX_QUEUE){err=2;return;}
        pending[nh++]={phys+d/3000.,factor,id,gun};
    }
    void corpseShots(const Actor& a){
        for(int i=0;i<beard;i++){
            int id=nearest(a.x,a.y,1e6);
            if(id<0)return;
            Actor &b=actors[id];
            enqueue(id,length(b.x-a.x,b.y-a.y),high(1,floor(.5+(1+p.rd)*(1+.01*p.pct))),-1);
            beardShots++;
        }
    }
    void volley(int i,int target){
        auto &g=guns[i];auto &a=actors[target];
        double dx=a.x-player.x,dy=a.y-player.y,d=length(dx,dy);
        if(!p.pierce||d<.01){enqueue(target,d,1,i);return;}
        double ux=dx/d,uy=dy/d;
        int ids[5],count=0,cap=1+int(p.pierce);
        double depth[5];
        for(int j=0;j<ne;j++){
            int id=live[j];auto &b=actors[id];if(b.hp<=0)continue;
            auto &hurt=shape(id).hurt;
            double x=b.x+hurt.x-player.x,y=b.y+hurt.y-player.y;
            double z=id==target?d:x*ux+y*uy;
            if(id!=target && (z<0||z>g.reach+hurt.r||fabs(y*ux-x*uy)>hurt.r+6))continue;
            int pos=count;
            while(pos>0&&depth[pos-1]>z){
                if(pos<cap){depth[pos]=depth[pos-1];ids[pos]=ids[pos-1];}
                --pos;
            }
            if(pos<cap){depth[pos]=z;ids[pos]=id;if(count<cap)count++;}
        }
        double factor=1;
        for(int j=0;j<count;j++){
            enqueue(ids[j],depth[j],factor,i);
            factor*=throughScale;
        }
    }
    #include "stone.inc"
    void fireSMG(double h){
        if(nturrets)medical();
        if(nstone)ricochet();
        // Newly queued corpse shots cannot recursively fire in this substep.
        int keep=0,n=nh;
        for(int j=0;j<n;j++){
            auto q=pending[j];if(q.when>phys){pending[keep++]=q;continue;}
            auto &a=actors[q.id];if(a.hp<=0)continue;
            if(q.gun<0){deal(a,q.damage,true);continue;}
            auto &g=guns[q.gun];
            bool crit=damage.random()<g.crit;
            double value=hit_power(a,g.damage,crit,g);
            deal(a,high(1,floor(.5+q.damage*value)));
            if(q.damage!=1)throughHits++;
            secondary(a,crit);
            if(phys>=siphon&&damage.random()<p.leech){
                double before=p.hp;heal(1);leechHP+=int(p.hp-before);siphon=phys+.1;
            }
        }
        for(int j=n;j<nh;j++)pending[keep++]=pending[j];
        nh=keep;
        for(int i=0;i<ng;i++){
            auto &g=guns[i];g.cd=high(0,g.cd-h);if(g.cd>1e-9)continue;
            int id=nearest(player.x,player.y,g.reach);if(id<0)continue;
            g.cd=g.period*rate(p.attack)/rate(p.attack+crowd()+(prev?0:fx.stationary_attack_speed));
            if(g.kind==4){
                if(nstone>=96){err=2;return;}
                auto &a=actors[id];
                stones[nstone++]={phys+length(a.x-player.x,a.y-player.y)/2000.,id,i,0,{}};
            }else volley(i,id);
            swings++;
        }
    }
