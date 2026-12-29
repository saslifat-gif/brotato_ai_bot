// Observed positions only. No simulation ticks, spawns or future commands.
static void read_frame(World *w,const float *r,int rows){
    w->x=r[0];w->y=r[1];w->w=r[2];w->h=r[3];
    w->hp=r[4];w->maxhp=fmaxf(1,r[5]);w->speed=r[6];w->prev=(int)clip(r[7],0,8);
    w->wave=(int)r[8];w->life=fmaxf(1,r[9]);w->lag=.4f;w->detailed=1;
    w->vx=dx[w->prev]*w->speed;w->vy=dy[w->prev]*w->speed;
    float nearest=1e30f;
    for(int i=1;i<rows;i++){
        r+=10;
        if(r[0]==1 && w->n<EN){
            Enemy *e=w->enemies+w->n++;
            e->x=r[1];e->y=r[2];e->vx=r[3];e->vy=r[4];e->r=r[5];e->damage=r[6];
        }else if(r[0]==2 && w->m<SH){
            w->shots[w->m++]=(Shot){r[1],r[2],r[3],r[4],r[5]};
        }else if(r[0]==3 && w->n_indicators<64){
            w->indicators[w->n_indicators++]=(Indicator){
                r[1],r[2],r[3],r[4],cosf(r[6]),sinf(r[6]),r[7],r[8],r[5]};
            float d=distance2(w,r[1],r[2]);
            if(d<nearest){nearest=d;w->warning=1;w->wx=r[1];w->wy=r[2];}
        }else if(r[0]==4 && w->l<MAT){
            w->coins[w->l++]=(Coin){r[1],r[2],1};
        }
    }
}
