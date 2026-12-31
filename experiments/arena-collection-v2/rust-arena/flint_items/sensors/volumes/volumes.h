struct Circle{double x,y,r;};
struct Box{double x,y,hx,hy;};
struct Vec{double x,y;};
struct Profile{Circle body,attack,hurt;};
#include "dimensions.inc"
constexpr int TYPES=sizeof(PROFILES)/sizeof(Profile);
struct Thrust{
    double ux,uy,age,duration,travel;
    uint64_t struck[(N+63)/64];
};
inline bool disk(double x,double y,double dx,double dy,double r){
    double a=dx*dx+dy*dy;
    double t=a?clip(-(x*dx+y*dy)/a,0,1):0;
    return sq(x+t*dx)+sq(y+t*dy)<=r*r;
}
inline bool strip(double x,double dx,double width,double &lo,double &hi){
    if(!dx)return fabs(x)<=width;
    double t=(-width-x)/dx,u=(width-x)/dx;
    lo=high(lo,low(t,u));hi=low(hi,high(t,u));
    return lo<=hi;
}
inline bool slab(double x,double y,double dx,double dy,double hx,double hy){
    double lo=0,hi=1;
    return strip(x,dx,hx,lo,hi)&&strip(y,dy,hy,lo,hi);
}
// Segment vs rectangle expanded by a disk (round corners, not an enlarged AABB).
inline bool rounded(double x,double y,double dx,double dy,const Box &b,double r){
    x-=b.x;y-=b.y;
    if(fabs(x)>b.hx+r+fabs(dx)||fabs(y)>b.hy+r+fabs(dy))return false;
    if(sq(high(0,fabs(x)-b.hx))+sq(high(0,fabs(y)-b.hy))<=r*r)return true;
    if(dx==0&&dy==0)return false;
    if(slab(x,y,dx,dy,b.hx+r,b.hy)||slab(x,y,dx,dy,b.hx,b.hy+r))return true;
    for(int sx=-1;sx<=1;sx+=2)for(int sy=-1;sy<=1;sy+=2)
        if(disk(x+sx*b.hx,y+sy*b.hy,dx,dy,r))return true;
    return false;
}
inline bool blade(double x,double y,double dx,double dy,double ux,double uy,double r){
    return rounded(x*ux+y*uy,y*ux-x*uy,dx*ux+dy*uy,dy*ux-dx*uy,FLINT_VOL,r);
}
inline bool contact(double x,double y,double dx,double dy,const Circle& c){
    x+=c.x-PLAYER_VOL.x;y+=c.y-PLAYER_VOL.y;
    double r=c.r+PLAYER_VOL.r;
    return fabs(x)<=r+fabs(dx)&&fabs(y)<=r+fabs(dy)&&disk(x,y,dx,dy,r);
}
inline bool loot_overlap(double x,double y,double dx,double dy){
    return rounded(PICKUP_VOL.x-x,PICKUP_VOL.y-y,-dx,-dy,ITEM_VOL,PICKUP_VOL.r);
}
