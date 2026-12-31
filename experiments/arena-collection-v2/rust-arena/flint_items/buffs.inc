    struct Buffs {double community,heal_when_pickup_gold,chance_double_gold,gold_on_crit_kill,giant_crit_damage,knockback,instant_gold_attracting,consumable_heal,item_box_gold,stomach,hit_protection,heal_on_crit_kill,remove_speed,damage_against_bosses,torture,heal_on_dodge,stationary_armor,stationary_dodge,stationary_attack_speed,wisdom,triangle,potion,regen_step,crit_major,slow_cap,stomach_cap,drain,luck_pct,fruit_heal,crate_heal,legendary_heal,elephant,cyber,riposte;} fx;
    struct Counts {double materials,doubles,monkey_heals,fruits,boxes,legendary,bonus_cash,protections,tooths,crit_heals,knockbacks,trophy_cash,belt_hits,luck_procs;} cnt;
    double dropinfo[N][2],slowed[N];
    int stomach_used,hurt,elephant_events,cyber_events;
    void passive_events(){
        // Defer until after pickup iteration: extra kills can append drops.
        while((elephant_events>0 || cyber_events>0) && !err){
            double copies=0;
            if(elephant_events>0){elephant_events--;copies=fx.elephant;}
            else{cyber_events--;copies=fx.cyber;}
            for(int k=0;k<copies;k++)if(ne && roll(25)){
                int start=int(drops.random()*ne);
                for(int i=0;i<ne;i++){
                    auto &a=actors[live[(start+i)%ne]];
                    if(a.hp>0){
                        deal(a,high(1,floor(.5+.25*p.chance*(1+p.pct*.01))),true);
                        cnt.luck_procs++;break;
                    }
                }
            }
        }
    }
    bool roll(double pct){return pct>0 && drops.random()<pct*.01;}
    void money(int value){
        income+=value;p.cash+=value;cnt.bonus_cash+=value;
    }
    void pickup(int value){
        if(p.hp<=0)return;
        if(value<0){
            if(value==-1)cnt.fruits++;
            else{
                crates++;cnt.boxes++;
                if(value==-3)cnt.legendary++;
                money(int(fx.item_box_gold));
            }
            if(fx.stomach && p.hp>=p.maxhp && stomach_used<fx.stomach_cap){
                stomach_used++;p.raw_hp+=fx.stomach;p.maxhp=clip(p.raw_hp,1,p.cap);
            }
            const double base=value==-1?fx.fruit_heal:value==-2?fx.crate_heal:fx.legendary_heal;
            heal(high(0,base+fx.consumable_heal));
            return;
        }
        cnt.materials++;if(fx.elephant)elephant_events++;
        if(roll(fx.chance_double_gold)){money(value);cnt.doubles++;}
        if(roll(fx.heal_when_pickup_gold)){double hp=p.hp;heal(1);cnt.monkey_heals+=p.hp-hp;}
        collect(value);
    }
    double hit_power(Actor& a,double amount,bool crit,Gun& g){
        const int id=int(&a-actors);
        bool major=a.elite||a.boss;
        double hit=amount*(crit?g.mult:1);
        if(fx.wisdom || fx.triangle){
            double factor=p.pct+fx.wisdom*floor(elapsed/5.)+fx.triangle*hurt;
            hit=high(1,floor(.5+g.raw*(1+factor*.01)))*(crit?g.mult:1.);
        }
        if(major)hit*=1+.01*fx.damage_against_bosses;
        if(fx.giant_crit_damage>0 && crit){
            hit+=plan[id].hp*.01*(major?fx.crit_major:fx.giant_crit_damage);cnt.belt_hits++;
        }
        return high(1,hit);
    }
    void secondary(Actor& a,bool crit){
        if(a.hp<=0){
            if(crit){
                if(roll(fx.gold_on_crit_kill)){money(1);cnt.trophy_cash++;}
                if(roll(fx.heal_on_crit_kill)){double h=p.hp;heal(1);cnt.crit_heals+=p.hp-h;}
            }
            return;
        }
        if(fx.remove_speed){
            double &loss=slowed[int(&a-actors)],next=low(fx.slow_cap,loss+fx.remove_speed);
            if(loss<next){
                double factor=(100-next)/(100-loss);
                a.walk*=factor;a.rush*=factor;a.u*=factor;a.v*=factor;loss=next;cnt.tooths++;
            }
        }
        if(fx.knockback && !a.elite && !a.boss && a.launch<0){
            double dx=a.x-player.x,dy=a.y-player.y,k=fx.knockback/high(1,length(dx,dy));
            a.x=clip(a.x+k*dx,16,p.width-16);a.y=clip(a.y+k*dy,16,p.height-16);cnt.knockbacks++;
        }
    }
    double crowd(){
        if(!fx.community)return 0;
        int count=0;
        for(int i=0;i<ne;i++)count+=actors[live[i]].hp>0;
        return count*fx.community;
    }
