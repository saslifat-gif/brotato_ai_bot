    // One projectile; the next target is chosen at impact, not at launch.
    void ricochet(){
        int keep=0;
        for(int j=0;j<nstone;j++){
            Stone q=stones[j];
            if(q.when>phys){stones[keep++]=q;continue;}
            Actor &a=actors[q.id];
            if(a.hp<=0)continue;
            auto &g=guns[q.gun];
            bool crit=damage.random()<g.crit;
            double x=a.x,y=a.y;
            deal(a,high(1,floor(.5+hit_power(a,g.damage,crit,g))));
            stoneHits++;
            if(q.count){bounces++;throughHits++;}
            double prior=fx.knockback;
            fx.knockback+=5;secondary(a,crit);fx.knockback=prior;
            if(phys>=siphon&&damage.random()<p.leech){
                double before=p.hp;heal(1);leechHP+=int(p.hp-before);siphon=phys+.1;
            }
            q.seen[q.count++]=q.id;
            if(q.count>1+int(g.tier))continue;
            int next=nearest(x,y,g.reach,q.seen,q.count);
            if(next<0)continue;
            Actor &b=actors[next];
            q.when=phys+length(b.x-x,b.y-y)/2000.;
            q.id=next;stones[keep++]=q;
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
