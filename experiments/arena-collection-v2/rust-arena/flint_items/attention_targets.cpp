// The same build owns, steps and clones the expanded item arena.
#include "gather.cpp"

// Counterfactual damage after holding each of the nine directions for one
// second. Only the copied Lane sees future events or consumes additional RNG.
API int measure(const Pool *pool, int n, int phase, int stride, int *valid, float *damage) {
    if (!pool || n<1 || n>pool->n || stride<1 || !valid || !damage) return -1;
    Lane *copy=nullptr;
    int err=0;
    for (int i=0; i<n && !err; ++i) {
        const Lane &src=pool->lanes[i];
        valid[i]=0;
        if(src.status || src.left<1.-1e-7 || (src.ticks+phase+i)%stride) continue;
        if(!copy) copy=static_cast<Lane*>(malloc(sizeof(Lane)));
        if(!copy) return -2;
        for(int a=0; a<9 && !err; ++a) {
            memcpy(copy,&src,sizeof(Lane));
            for(int t=0; t<24 && !copy->status; ++t) {
                copy->advance(a,pool->dirs);
                if(copy->err) {err=copy->err;break;}
            }
            damage[9*i+a]=float(copy->damageTaken-src.damageTaken);
        }
        valid[i]=1;
    }
    free(copy);
    return err;
}
