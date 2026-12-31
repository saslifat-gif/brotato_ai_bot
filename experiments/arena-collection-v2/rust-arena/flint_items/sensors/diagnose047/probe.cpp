// A read-only observation export. Same source, no changes to pool/physics.
#include "../strike/sensors.cpp"
API void snapshot(const Pool *pool,int n,double *v){
    for(int j=0;j<n;j++,v+=10){
        const Lane &l=pool->lanes[j];
        if(l.status)continue;
        v[0]++;
        v[1]+=l.ne;
        for(int i=0;i<l.ne;i++){
            int id=l.live[i];auto &a=l.actors[id];
            if(l.species[id]==M_spitter){
                v[2]++;
                if(length(a.x-l.player.x,a.y-l.player.y)<=700)v[3]++;
            }
        }
        for(int i=0;i<l.nshot;i++){
            auto &a=l.shots[i];
            if(a.x>=0&&a.x<=l.p.width&&a.y>=0&&a.y<=l.p.height){
                v[4]++;
                if(fabs(length(a.u,a.v)-600)<1)v[5]++;
            }
        }
        v[6]+=l.nz;
        v[7]+=l.swings;
        v[8]+=l.kills;
        v[9]+=l.p.hp;
    }
}
