__declspec(dllexport) void move_mpc(float *cost,float *metrics,int *actions,int record){
    for(int i=0;i<count;i++,metrics+=10){
        World *w=&env[i].state;
        if(!active(w))continue;
        penalty=cost?cost+i*9:NULL;
        stay_bias=stance(w,env+i);
        int a=plan(w,sample_action(w,env[i].weights),i==0);
        if(actions)actions[i]=a;
        if(record==i+1)capture(w,a);
        float px=w->x,py=w->y;
        int prior=w->income;
        advance(w,a);
        env[i].stopped+=w->x==px && w->y==py;
        env[i].payments+=w->income>prior;
        if(record==i+1 && !active(w))capture(w,-1);
        metrics[0]=w->step;metrics[1]=w->hp;metrics[2]=w->lost;metrics[3]=w->kills;
        metrics[4]=w->loss_by_source[10];metrics[5]=w->loss_by_source[9];metrics[6]=w->loss_by_source[8];
        metrics[7]=w->hp>0;metrics[8]=w->escape.contact_ticks;metrics[9]=w->hits;
    }
}
