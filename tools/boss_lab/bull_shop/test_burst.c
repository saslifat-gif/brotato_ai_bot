/* Regression test. A blast has no projectile to pierce with. */
#include "attack.c"
#include <stdio.h>
int main(void){
    for(int pierce=0;pierce<=4;pierce++){
        World w={0};
        w.w=2048;w.h=1536;w.wave=19;w.hp=w.maxhp=60;w.blast=100;
        w.n=2;w.pierce=pierce;w.radius=220;w.x=w.y=400;
        for(int i=0;i<2;i++){
            w.enemies[i]=(Enemy){.x=500-50*i,.y=400,.hp=300,.r=14};
        }
        bull_burst(&w);
        printf("Piercing %d, HP after blast %.0f and %.0f, total damage %.0f\n",
            pierce,w.enemies[0].hp,w.enemies[1].hp,w.dealt);
        if(w.n!=2||w.pierce!=pierce||w.dealt!=200||w.enemies[0].hp!=200||w.enemies[1].hp!=200)
            return 1;

        // Killing both targets exercises the swap-and-remove path too.
        w.enemies[0].hp=w.enemies[1].hp=25;
        bull_burst(&w);
        if(w.n!=0||w.pierce!=pierce||w.kills!=2||w.dealt!=250)
            return 2;
    }
    return 0;
}
