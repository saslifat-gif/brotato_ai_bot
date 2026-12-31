// Isolated arena with identical ticks, guide, routing, and collector.
#include "gather.cpp"
typedef void (*Configure)(const float*);
API int run_mpc(Pool *pool,int n,float *cost,const float *draw,float *rec,
                int *out,const Route *routes,const float *weights,Configure configure,
                uint64_t *stats,uint64_t *audit){
    if(!configure || !pool || n>pool->n)return -1;
    for(int i=0;i<n;i++){
        auto& l=pool->lanes[i];
        if(l.status)continue;
        configure(weights+6*i);
        float *record=rec+4*i;
        int action=l.decide(pool->cb,cost+9*i,draw+9*i,record);
        if(l.err)return l.err;
        audit[2*i]++;
        audit[2*i+1]+=action!=int(record[0]);
        if(routes[i].reach>0)action=select_move(l,pool->dirs,action,int(record[0]),routes[i]);
        action=collect_route(l,pool->dirs,action,l.p.pickup,stats+5*i);
        out[i]=action;record[1]=float(action);
    }
    return 0;
}
