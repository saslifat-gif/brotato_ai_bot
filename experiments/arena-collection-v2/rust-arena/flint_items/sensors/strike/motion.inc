    uint32_t motionSeed;
    double speedScale;
    int casts,charges,resets;
    bool configured;
    void updateSpeed(int id){
        Actor &a=actors[id];int k=species[id];
        const double scale=speedScale*high(0,1-.01*slowed[id]);
        a.walk=actualSpeed(k,a.motion,phys,scale);
        a.rush=a.walk+SPECS[k].charge*scale;
    }
    void initMotion(int id){
        Actor &a=actors[id];auto &s=a.motion;
        const MotionSpec &cfg=SPECS[species[id]];
        s.state=motionStream(motionSeed,int(p.wave),id);
        s.base=cfg.speed+s.jitter(cfg.randomization);
        s.since=phys;s.pulse=phys+BOOST_CHECK;
        s.target=cfg.distance+s.jitter(cfg.variation);
        a.range=cfg.trigger;a.charge=cfg.charge>0;
        updateSpeed(id);
    }
    // One nearby eligible unit per successful pulse. Keep HP, damage, drops
    // and campaign difficulty unchanged in this movement-only revision.
    void pulse(int src){
        auto &b=actors[src];auto &s=b.motion;
        if(b.hp<=0||phys+1e-9<s.pulse)return;
        int best=-1;double dmin=sq(BOOST_RADIUS);
        for(int j=0;j<ne;j++){
            int id=live[j];const auto &t=actors[id];
            if(id==src||t.hp<=0||t.elite||t.boss||t.motion.boosted||!SPECS[species[id]].boostable||!t.motion.base)continue;
            double d=sq(b.x-t.x)+sq(b.y-t.y);
            if(d<=dmin){best=id;dmin=d;}
        }
        if(best>=0){
            actors[best].motion.boosted=true;refreshStats(best,true);
            s.pulse=phys+BOOST_COOLDOWN;casts++;
        }else s.pulse=phys+BOOST_CHECK;
    }
    void steerMob(int id,double px,double py,double h,double &u,double &v){
        Actor &a=actors[id];auto &s=a.motion;
        const MotionSpec &cfg=SPECS[species[id]];
        u=v=0;
        if(cfg.style==Fixed||a.walk<=0)return;
        double dx=px-a.x,dy=py-a.y,dist=length(dx,dy);
        if(cfg.style==StandOff){
            if(dist<s.target){dx=-dx;dy=-dy;}
            if(fabs(dist-s.target)<=high(2,a.walk*h))return;
        }else if(cfg.style!=Follow){
            // Wander keeps an absolute map target. Waypoints snapshot the player;
            // an orbit follows a relative point as the player moves.
            bool relative=cfg.style==Orbit;
            if(!s.haveTarget){
                if(cfg.style==Wander){
                    s.tx=24+(p.width-48)*s.sample();s.ty=24+(p.height-48)*s.sample();
                }else{
                    double angle=6.283185307179586*s.sample();
                    s.tx=s.target*cos(angle);s.ty=s.target*sin(angle);
                    if(!relative){s.tx=clip(px+s.tx,0,p.width);s.ty=clip(py+s.ty,0,p.height);}
                }
                s.haveTarget=true;
            }
            dx=clip(s.tx+(relative?px:0),0,p.width)-a.x;
            dy=clip(s.ty+(relative?py:0),0,p.height)-a.y;
            dist=length(dx,dy);
            if(dist<=high(12,a.walk*h))s.haveTarget=false;
        }
        if(dist>1e-8){
            double factor=low(a.walk/dist,1./h);
            u=dx*factor;v=dy*factor;
        }
    }
    void move(double x,double y,double h){
        for(int i=0;i<ne;i++)if(species[live[i]]==M_buffer)pulse(live[i]);
        for(int i=0;i<ne;i++){
            int id=live[i];Actor &a=actors[id];auto &s=a.motion;
            const auto &cfg=SPECS[species[id]];
            if(a.hp<=0){moves[i]=a;continue;}
            updateSpeed(id);
            double u=0,v=0,dx=x-a.x,dy=y-a.y,r=length(dx,dy);
            if(a.charge){
                if(a.stop>=0&&phys+1e-9>=a.stop){a.stop=a.launch=-1;s.haveTarget=false;}
                if(a.stop<0 && phys+1e-9>=s.ready && r>1e-8 && r<=a.range){
                    a.ux=dx/r;a.uy=dy/r;
                    a.launch=phys+cfg.windup;a.stop=a.launch+cfg.duration;
                    s.recover=a.stop+cfg.recovery;
                    s.ready=s.recover+(cfg.cooldown+s.jitter(cfg.jitter))/60.;
                    charges++;
                }
            }
            if(a.stop>=0){
                double active=high(0,low(phys+h,a.stop)-high(phys,a.launch));
                u=a.ux*a.rush*(active/h);v=a.uy*a.rush*(active/h);
            }else if(phys+1e-9>=s.recover)steerMob(id,x,y,h,u,v);
            double tx=a.x+u*h,ty=a.y+v*h;
            if(cfg.walls||a.stop>=0){tx=clip(tx,0,p.width);ty=clip(ty,0,p.height);}
            a.mass=a.stop>=0?5:1;
            moves[i]={tx,ty,u,v};
        }
        separate(h);
    }
