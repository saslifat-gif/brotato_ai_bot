#include "dynamics/dex.cpp"
static_assert(__is_trivially_copyable(Lane),"Snapshot must be self-contained");
using Step=int(*)(Lane*,size_t,const double*,double*);
using Fork=int(*)(const Lane*,Lane*,size_t,const double*,Step,double*,int);
constexpr int CONTEXT=24,IN=FULL+CONTEXT+36,STAGES=12;
static void measure(Lane &l,double *out){
    double a[]={double(l.damageTaken-l.drained),l.healed-l.level_gain,double(l.picked),l.xp_received,
        l.p.hp,l.p.maxhp,double(l.kills),double(l.status),double(l.ticks),double(l.drained),
        double(l.income+l.banked),double(l.generated)};
    memcpy(out,a,sizeof a);
}
static int advance_one(Lane* l,size_t a,const double* d,double *out){
    l->advance(int(a),d);
    if(l->err)return -l->err;
    measure(*l,out);return l->status;
}
API int audit_bank(Pool*pool,int i,double *out){
    auto &l=pool->lanes[i];measure(l,out);return l.err;
}
static void context(Lane &l,const double *dir,float *row){
    auto &p=l.p;float *s=row+FULL;
    double rate=0,dps=0,mass=0,melee=0;
    for(int j=0;j<l.ng;j++){
        auto &g=l.guns[j];double f=1/high(.01,g.period);
        rate+=f;dps+=g.damage*f*(1+g.crit*(g.mult-1));mass+=1<<int(g.tier);melee+=g.kind>=5;
    }
    double pub[]={p.hp,p.maxhp,p.armor,p.dodge,p.leech,p.regen,l.fx.drain,l.fx.torture,
        p.speed,p.pickup,p.wave,l.left,p.cash,p.level,p.xp,p.xp_gain,rate,dps,mass,melee,
        l.ng?0:p.burst,p.trait,p.horde,l.fx.heal_when_pickup_gold};
    for(int i=0;i<CONTEXT;i++)s[i]=float(pub[i]);
    // Per direction: actual magnet crossings, ordinary contact estimate,
    // severe contact flag, wall clearance. Public observations only.
    double h=10./24;
    for(int a=0;a<9;a++){
        auto v=s+CONTEXT+a*4;
        double x=l.frame[0][0],y=l.frame[0][1],dx=p.speed*(.025*dir[2*l.prev]+(h-.025)*dir[2*a]);
        double dy=p.speed*(.025*dir[2*l.prev+1]+(h-.025)*dir[2*a+1]);
        dx=clip(x+dx,24,p.width-24)-x;dy=clip(y+dy,36,p.height-12)-y;
        v[3]=low(low(x+dx-24,p.width-24-x-dx),low(y+dy-36,p.height-12-y-dy));
        for(int j=1;j<l.nf;j++){
            auto f=l.frame[j];int k=int(f[0]);double rx=f[1]-x,ry=f[2]-y;
            if(k==4 && p.pickup>0 && sq(f[3])+sq(f[4])<sq(750) &&
               !rounded(rx,ry,0,0,ITEM_VOL,p.pickup) && rounded(rx,ry,-dx,-dy,ITEM_VOL,p.pickup))v[0]++;
            if(k!=1&&k!=2)continue;
            if(!disk(rx,ry,h*f[3]-dx,h*f[4]-dy,21+f[5]+6))continue;
            if(k==2||f[8]>0||f[9]>0)v[2]++;
            else v[1]=high(v[1],ceil(f[6]*(1-p.armor/(15+fabs(p.armor)))));
        }
    }
}
API void see(Pool *pool,int n,float *row){
    for(int i=0;i<n;i++,row+=IN){
        auto &l=pool->lanes[i];memset(row,0,IN*sizeof(float));if(l.status)continue;
        Pool tmp=*pool;tmp.lanes=&l;tmp.n=1;
        observe_plus(&tmp,1,row);context(l,pool->dirs,row);
    }
}
static int vote(const float *base,const float *cost,const float *draw){
    int a=0;double best=-1e30;
    for(int j=0;j<9;j++){
        double s=base[j]-(cost?cost[j]:0)-log(high(1e-35,draw[j]));
        if(s>best){a=j;best=s;}
    }
    return a;
}
API int act(Pool *pool,int n,const float *obs,const float *pred,const float *draw,
    const double *styles,const int *arms,int *hold,int *trace,int *done,long long *counts,
    int stride,int phase,Fork fork,int *valid,double *labels){
    Lane *buf=nullptr;int err=0;
    for(int i=0;i<n;i++){
        Lane &l=pool->lanes[i];valid[i]=0;if(l.status)continue;
        const float *x=obs+i*IN,*s=x+WIDTH,*base=x+1360,*q=pred+i*54,*z=draw+i*9,*ctx=x+FULL+CONTEXT;
        int *r=trace+16*i;float cost[9],rec[4];
        for(int j=0;j<9;j++)cost[j]=q[18+j];
        r[0]=vote(base,nullptr,z);
        for(int k=0;k<3;k++)r[1+k]=vote(base,q+9*k,z);
        Style style;memcpy(&style,styles+i*6,sizeof style);
        policy(l,pool->dirs,cost,style,base);r[4]=vote(base,cost,z);
        int plan=l.decide(pool->cb,cost,z,rec);
        if(l.err){err=l.err;break;}
        r[5]=int(rec[0]);r[6]=plan;
        uint64_t stats[5]={};
        int c=collect_route(l,pool->dirs,plan,l.p.pickup,stats);r[7]=c;
        auto cues=[&](int a){return s+GLOBAL+a*ACTION;};
        if(cues(c)[2]>cues(plan)[2]+.06)c=plan;
        r[8]=c;r[9]=revise(c,s);
        int base_action=r[9];
        auto path=[&](int a){return ctx+4*a;};
        auto safe=[&](int a){
            auto t=path(a);
            return (a==base_action)||(t[2]<=path(base_action)[2] && t[1]<l.p.hp-1 &&
                cues(a)[2]<=cues(plan)[2]+.06 && cues(a)[2]<=cues(base_action)[2]+.06 &&
                (t[3]>12 || t[3]>=path(base_action)[3]) && l.p.hp>3);
        };
        int avoid=base_action,calm=base_action,fast=base_action;bool opp=false;
        auto risk=[&](int a){return path(a)[1]+cues(a)[0]+cues(a)[2]*10+path(a)[2]*30;};
        for(int a=0;a<9;a++){
            if(path(a)[0]>0)opp=true;
            if(!safe(a))continue;
            if(risk(a)<risk(avoid) || (risk(a)==risk(avoid)&&path(a)[0]<path(avoid)[0]))avoid=a;
            if(path(a)[0]>path(calm)[0] && path(a)[1]<=path(base_action)[1] && risk(a)<=risk(base_action)+.01)calm=a;
            if(path(a)[0]>path(fast)[0] || (path(a)[0]>0 && path(a)[0]==path(fast)[0] && risk(a)<risk(fast)))fast=a;
        }
        r[12]=avoid;r[13]=calm;r[14]=fast;r[15]=opp;
        int a=base_action,mode=arms[i];
        if(l.ticks%10==0){
            hold[i]=-1;
            if(opp && mode>=1 && mode<=3)hold[i]=r[11+mode];
            // Values are predicted changes in win log odds relative to the
            // state value. No extra material bonus or damage discount.
            if(opp && mode>=4){
                const float *value=q+27+9*(mode-4);
                int best=base_action;
                for(int k=0;k<9;k++)if(safe(k)&&path(k)[0]>path(base_action)[0]&&value[k]>value[best])best=k;
                if(best!=base_action && value[best]>value[base_action]+.001)hold[i]=best;
            }
        }
        if(hold[i]>=0)a=hold[i];
        r[10]=a;
        if(!safe(a) || (r[6]!=r[5] && r[6]==0) || (r[9]!=r[8] && cues(r[9])[4]+cues(r[9])[5]>0)){
            hold[i]=-1;a=base_action;
        }
        r[11]=a;
        long long *h=counts+i*(STAGES*4+2);
        h[0]++;h[1]+=opp;
        for(int k=1;k<STAGES;k++){
            bool change=r[k]!=r[k-1];
            auto u=h+2+4*k;u[0]+=change;u[1]+=opp&&change;
            u[2]+=opp&&path(r[k])[0]<path(r[k-1])[0];
            u[3]+=opp&&path(r[k])[0]>path(r[k-1])[0];
        }
        if(stride && opp && l.left>.45 && (l.ticks+phase+i*10)%stride==0){
            if(!buf)buf=(Lane*)calloc(1,sizeof(Lane));
            if(!buf){err=80;break;}
            double *dst=labels+i*120;measure(l,dst);
            if(fork(&l,buf,sizeof l,pool->dirs,advance_one,dst+12,0)){err=81;break;}
            if(stride==10){
                double test[108];
                if(fork(&l,buf,sizeof l,pool->dirs,advance_one,test,1)||memcmp(test,dst+12,sizeof test)){err=82;break;}
            }
            valid[i]=1;
        }
        l.advance(a,pool->dirs);done[i]=l.status;
        if(l.err){err=l.err;break;}
    }
    free(buf);return err;
}
