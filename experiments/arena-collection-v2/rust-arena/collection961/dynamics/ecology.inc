    struct Offspring{int kind;double x,y;};
    Offspring pendingBirth[128];
    int nbirth,children,hatched,generated,suppressed;
    Motion lootRng,clockRng[12];
    bool scripted;
    void materials(Actor &a,int k){
        // Each unit of species value gets its own roll and pickup. Bag
        // bonuses are consumed only by material that actually appears.
        double chance=clip(1-.015*(p.wave-1),.5,1)*(p.trait==8?.5:1.);
        if(p.horde)chance*=HORDE_GOLD[int(p.wave)];
        for(int j=0;j<int(GOLD[k]);j++){
            if(lootRng.sample()>=chance)continue;
            if(np>=N){err=10;return;}
            int bonus=p.bank>0;p.bank-=bonus;generated+=1+bonus;
            double angle=6.283185307179586*lootRng.sample(),r=8*lootRng.sample();
            loot[np++]={{a.x+r*cos(angle),a.y+r*sin(angle),0,0},double(1+bonus),
                lootRng.sample()<.01*fx.instant_gold_attracting?1.:0.};
        }
    }
    void birth(int k,double x,double y){
        if(nbirth>=128){err=11;return;}
        pendingBirth[nbirth++]={k,x,y};
    }
    void arrivals(){
        // Defer births until after movement/separation; do not mutate
        // the active roster while iterating hit tests.
        for(int i=0;i<nbirth;i++){
            if(ns+children>=N){err=12;return;}
            auto &b=pendingBirth[i];int id=ns+children++;
            species[id]=b.kind;refreshStats(id,false);
            dropinfo[id][0]=.01;dropinfo[id][1]=.01;
            spawn(id);actors[id].x=clip(b.x,16,p.width-16);actors[id].y=clip(b.y,16,p.height-16);
        }
        nbirth=0;
        for(int j=0;j<ne;j++){
            int id=live[j];Actor &a=actors[id];int k=species[id];
            if(a.hp<=0||a.summonAt>elapsed)continue;
            if(k==M_slasher_egg){
                // Replace an unbroken egg without awarding a kill or loot.
                double x=a.x,y=a.y;
                species[id]=M_slasher;refreshStats(id,false);
                // spawn resets the actor and appends to live. Preserve roster order.
                int tail=live[--ne];spawn(id);live[ne-1]=tail;
                a.x=x;a.y=y;hatched++;
            }else if(k==M_monk){
                double pct=a.hp/high(1,plan[id].hp);
                bool late=elapsed>=30||pct<=.5;
                if((!late&&elapsed<10&&pct>.75)||(late&&elapsed<40&&pct>.3)){
                    for(int z=0;z<(late?2:3);z++){
                        double t=a.castRandom.sample()*6.283185307179586;
                        birth(late?M_tentacle:M_slasher_egg,a.x+cos(t)*(late?500:300),a.y+sin(t)*(late?500:300));
                    }
                }
                a.summonAt=elapsed+(late?2:1);
            }
        }
    }
