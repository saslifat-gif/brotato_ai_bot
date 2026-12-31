"""Compile a private read-only probe for the controller's pre-sampling scores."""

from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
src = HERE.parent / "source/builder-calibration"
lab = src / "tools/boss_lab/boss_paths"
original = (lab / "sim.c").read_text()
head = original.split(
    "static inline int sample_action(World *w,const float *weights){"
)[1].split("    float sum=0;")[0]
assert "z[a]=v" in head and "draw(" not in head
head = head.replace("if(penalty)v-=penalty[a]; if(!a)v+=stay_bias;", "")
code = (
    """#include "branches.c"
static void base_logits(World *w,const float *weights,float *out){
"""
    + head
    + """
    memcpy(out,z,sizeof(z));
}
void inspect_base(float *out){
 for(int i=0;i<count;i++,out+=10){
  if(!active(&env[i].state))continue;
  Env duplicate=env[i];
  base_logits(&duplicate.state,duplicate.weights,out);
  const float *prior=penalty;penalty=NULL;
  out[9]=stance(&duplicate.state,&duplicate);
  penalty=prior;
 }
}
"""
)
(HERE / "probe.c").write_text(code)
