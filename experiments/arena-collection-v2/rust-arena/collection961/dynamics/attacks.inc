    double hpPct;
    Warning zones[384];int nz,bullets,slashes,pillars;
    void refreshStats(int id,bool boosted){
        int k=species[id],w=int(p.wave);
        plan[id].hp=life(k,w,boosted,hpPct);
        plan[id].damage=power(k,w,boosted,false);
        if(boosted){actors[id].hp=plan[id].hp;actors[id].damage=plan[id].damage;}
    }
    void warn(int owner,double x,double y,double direction,double speed,double damage,bool circle){
        if(nz>=384){err=9;return;}
        int k=species[owner];double delay=circle?.54:.48;
        zones[nz++]={x,y,speed*cos(direction),speed*sin(direction),direction,phys+delay,phys+delay+(circle?.14:.12),
                     damage,owner,circle,k==M_tentacle||k==M_mom||k==M_colossus||k==M_slasher||k==M_monk||k==M_gargoyle};
        if(circle)pillars++;else slashes++;
    }
    void cast(int id){
        auto &a=actors[id];int k=species[id];const auto &q=ATTACKS[k];
        if(!a.shoots||a.hp<=0||elapsed+1e-8<a.next)return;
        double dx=player.x-a.x,dy=player.y-a.y,r=length(dx,dy);
        // Zero initial cooldown means eligible to begin the animation,
        // not an instant shot. Death before its release cancels the cast.
        double frac=a.hp/high(1,plan[id].hp);
        if(!a.pendingShot){
            if(r<q.nearD||r>q.farD)return;
            if(k==M_predator&&frac>.5)return;
            if(k==M_monk&&((elapsed<10&&frac>.75)||((elapsed>=30||frac<=.5)&&elapsed<40&&frac>.3)))return;
            a.pendingShot=true;a.next=elapsed+WINDUP[k];
            a.castUntil=phys+1.25*WINDUP[k];return;
        }
        a.pendingShot=false;
        const double tau=6.283185307179586;
        auto &rng=a.castRandom;
        double theta=atan2(dy,dx);
        double dmg=power(k,int(p.wave),a.motion.boosted,true);
        int count=int(q.count);double period=q.period,vel=q.velocity;
        bool phase2=elapsed>=25||frac<=.6;
        if(k==M_colossus&&phase2){period=30;count=18;vel=300;}
        if(k==M_invoker)count=elapsed>=60||frac<=.4?24:elapsed>=30||frac<=.75?30:10;
        if(k==M_predator){
            if(frac>.5)return;
            theta=tau*rng.sample();
        }
        if(k==M_gargoyle){
            phase2=elapsed>=30||frac<=.6;
            if(phase2){count=25;vel=0;}
            if(frac<=.3){count=5;vel=350;period=1;}
        }
        if(k==M_monk&&(elapsed>=40||frac<=.3)){count=10;vel=0;}
        a.next=elapsed+high(.25*WINDUP[k],(period+rng.jitter(int(q.jitter)))/60.);
        for(int j=0;j<count;j++){
            double angle=theta+(j-.5*(count-1))*q.spread;
            if(k==M_monk||k==M_gargoyle){
                double t=tau*j/count;
                if(k==M_monk&&vel>0)warn(id,a.x,a.y,angle,vel,dmg,true);
                else if(k==M_gargoyle&&count==5)warn(id,a.x,a.y,theta+.8*(j-2),vel,dmg,true);
                else{
                    double radius=k==M_monk?500:(phase2?700:300);
                    double x=k==M_monk?player.x:a.x,y=k==M_monk?player.y:a.y;
                    warn(id,x+radius*cos(t),y+radius*sin(t),t,vel,dmg,true);
                }
            }else if(k==M_invoker||k==M_colossus){
                bool ring=(k==M_colossus&&phase2)||(k==M_invoker&&count==24);
                double scatter=k==M_colossus?(phase2?400:1000):(count==10?500:count==30?800:600);
                double t=tau*(ring?double(j)/count:rng.sample());
                double radius=scatter*(ring?1.:(j?sqrt(rng.sample()):0));
                double cx=k==M_colossus&&!phase2?a.x:player.x,cy=k==M_colossus&&!phase2?a.y:player.y;
                warn(id,cx+radius*cos(t),cy+radius*sin(t),ring?t+tau*.5:theta,vel,dmg,true);
            }else if(k==M_slasher||(k==M_mom&&phase2)){
                double t=tau*rng.sample(),d=(k==M_mom?75:q.scatter)*sqrt(rng.sample());
                warn(id,player.x+d*cos(t),player.y+d*sin(t),tau*rng.sample(),0,dmg,false);
            }else if(k==M_tentacle||k==M_mom){
                warn(id,a.x,a.y,angle,vel,dmg,false);
            }else{
                if(k==M_predator)angle=theta+tau*j/count;
                if(k==M_fly)angle=rng.sample()*tau;
                if(nshot==N){err=1;return;}
                shots[nshot++]={{a.x,a.y,vel*cos(angle),vel*sin(angle)},dmg,elapsed+4};
                bullets++;
            }
        }
    }
    void hazards(double h,double x,double y,double nx,double ny){
        int keep=0;
        for(int i=0;i<nz;i++){
            auto z=zones[i];
            if(z.off<=phys||(z.cancel&&actors[z.owner].hp<=0))continue;
            double t0=high(0,z.on-phys),t1=low(h,z.off-phys);
            if(t1>t0){
                double vx=(nx-x)/h-z.u,vy=(ny-y)/h-z.v;
                double rx=x+PLAYER_VOL.x-z.x+vx*t0,ry=y+PLAYER_VOL.y-z.y+vy*t0;
                double dt=t1-t0;
                if(z.circle){
                    if(disk(rx,ry,vx*dt,vy*dt,23+PLAYER_VOL.r))touch(z.dmg);
                }else{
                    const double center[]={-122,-71,-6.5,65.5},offset[]={18,18,18,19};
                    const double hx[]={30,79,136.5,88.5},hy[]={17,15,14,12};
                    double c=cos(z.angle),s=sin(z.angle);
                    for(int q=0;q<4;q++){
                        double start=z.on-phys+.03*q;
                        double u=high(t0,start),v=low(t1,start+.03);
                        if(u>=v)continue;
                        double px=rx+vx*(u-t0),py=ry+vy*(u-t0);
                        Box box={center[q],offset[q],hx[q],hy[q]};
                        if(rounded(px*c+py*s,py*c-px*s,(vx*c+vy*s)*(v-u),(vy*c-vx*s)*(v-u),box,PLAYER_VOL.r)){
                            touch(z.dmg);break;
                        }
                    }
                }
            }
            z.x+=z.u*h;z.y+=z.v*h;
            if(z.off>phys+h)zones[keep++]=z;
        }
        nz=keep;
    }
