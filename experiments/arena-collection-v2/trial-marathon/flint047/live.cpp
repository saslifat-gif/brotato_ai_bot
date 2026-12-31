// A frame-only interface. No game memory access and no cross-DLL Lane pointers.
#include "../../rust-arena/flint_items/sensors/strike/gather.cpp"
static Lane view;
static bool fill(const float* frame,int n){
    if(n<1||n>321)return false;
    view.nf=n;memcpy(view.frame,frame,n*10*sizeof(float));return true;
}
API void guide(const float* f,int n,const double* dir,float* cost,const Style* cfg,const float* base){
    if(fill(f,n))policy(view,dir,cost,*cfg,base);
}
API int route_live(const float* f,int n,const double* dir,int planned,int proposed,const Route* route,double radius,uint64_t* stats){
    if(!fill(f,n)||planned<0||planned>8||proposed<0||proposed>8)return -1;
    int action=planned;
    return collect_route(view,dir,action,radius,stats);
}
