    // A thrust locks aim at attack start. Its direction rotates the blade's
    // local coordinates. The animation curve and active time are estimates.
    void begin_flint(int index,double speed){
        auto &g=guns[index];auto &s=thrusts[index];
        const Vec &mount=SLOTS[ng*(ng-1)/2+index];
        double nearest2=1e30,ax=0,ay=0;
        for(int j=0;j<ne;j++){
            int id=live[j];const auto &a=actors[id];if(a.hp<=0)continue;
            const Circle &c=shape(id).hurt;
            double x=a.x+c.x-player.x-mount.x,y=a.y+c.y-player.y-mount.y;
            double d2=x*x+y*y;
            if(d2<=sq(g.reach+c.r)&&d2<nearest2){nearest2=d2;ax=x;ay=y;}
        }
        if(nearest2==1e30)return;
        double d=sqrt(nearest2);
        s.ux=d>1e-9?ax/d:1;s.uy=d>1e-9?ay/d:0;
        // Separate the thrust animation (including non-damaging return)
        // from the randomized reload. Minimum animation observed at high AS.
        int tier=int(g.tier);
        const double swing=high(10.,35.*g.reach/(170.*speed));
        const double reload=high(1.,floor(FLINT_CD[tier]/speed));
        auto &rng=clockRng[index];
        double jitter=low(1.,.14*(ng-1)+.25);
        double wait=high(1.,reload*(1+jitter*(2*rng.sample()-1)));
        s.duration=.32*swing/60.;s.age=0;
        s.travel=high(0,g.reach-FLINT_VOL.hx);
        memset(s.struck,0,sizeof s.struck);
        g.cd=(swing+wait)/60.;swings++;
    }
    void advance_flints(double h,double pdx,double pdy){
        for(int i=0;i<ng;i++){
            auto &s=thrusts[i];if(s.age>=s.duration)continue;
            const Vec &mount=SLOTS[ng*(ng-1)/2+i];
            double dt=low(h,s.duration-s.age),ratio=dt/h;
            double at=s.travel*s.age/s.duration,delta=s.travel*dt/s.duration;
            double bx=player.x+mount.x+s.ux*at,by=player.y+mount.y+s.uy*at;
            for(int j=0;j<ne;j++){
                int id=live[j];auto &a=actors[id];
                auto &bits=s.struck[id>>6];uint64_t flag=uint64_t(1)<<(id&63);
                if(a.hp<=0||(bits&flag))continue;
                const auto &c=shape(id).hurt;
                double dx=(moves[j].x-a.x-pdx)*ratio-s.ux*delta;
                double dy=(moves[j].y-a.y-pdy)*ratio-s.uy*delta;
                if(!blade(a.x+c.x-bx,a.y+c.y-by,dx,dy,s.ux,s.uy,c.r))continue;
                bits|=flag;
                double x=a.x,y=a.y;
                hit(guns[i],a,guns[i].damage,i);
                // Apply knockback to the pending position, not the start of the sweep.
                moves[j].x+=a.x-x;moves[j].y+=a.y-y;a.x=x;a.y=y;
            }
            s.age=dt>=s.duration-s.age?s.duration:s.age+dt;
        }
    }
