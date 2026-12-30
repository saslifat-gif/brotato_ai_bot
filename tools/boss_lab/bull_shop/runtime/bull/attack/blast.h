// Included by the separate Bull arena only. Hit all targets once in reverse
// order because the normal kill path swaps the last enemy into a free slot.
static void bull_burst(World *w){
    if(w->hp<=0)return;
    Campaign *d=&w->detail;
    d->volleys++;
    // Explosions already visit each enemy. Shot piercing here could kill a
    // second target and invalidate the reverse traversal after a swap.
    int saved_pierce=w->pierce;
    w->pierce=0;
    for(int i=w->n-1;i>=0;i--){
        Enemy *e=w->enemies+i;
        if(distance2(w,e->x,e->y)>sq(w->radius+e->r))continue;
        d->shots++;
        fire(w,i,w->blast,0,NULL);
    }
    w->pierce=saved_pierce;
    for(int i=d->nt-1;i>=0;i--){
        Tree *p=d->tree+i;
        if(distance2(w,p->x,p->y)>sq(w->radius+20))continue;
        if((p->hp-=w->blast)<=0){
            drop_food(w,p->x,p->y,draw(&d->rng)<.20f*d->luck);
            *p=d->tree[--d->nt];d->trees++;
        }
    }
}
