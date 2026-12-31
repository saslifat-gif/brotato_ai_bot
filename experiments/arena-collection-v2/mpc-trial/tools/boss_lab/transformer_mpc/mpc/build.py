from pathlib import Path
import subprocess, sys

D = Path(__file__).resolve().parent
src = D.parent / "source/builder-calibration"
lab = src / "tools/boss_lab/boss_paths"
subprocess.run([sys.executable, str(D.parent / "refine/build.py")], check=True)
s = (lab / "sim.c").read_text()
part = s[s.index("void move_all(") : s.index("__declspec(dllexport) void flush_trace")]
assert part.count("int a=sample_action(w,env[i].weights);") == 1
(D / "step.inc").write_text(
    part.replace("void move_all(", "void move_mpc(").replace(
        "int a=sample_action(w,env[i].weights);",
        "int a=plan(w,sample_action(w,env[i].weights),i==0);",
    )
)
subprocess.run(
    [
        "cc",
        "-O3",
        "-ffast-math",
        "-DSTREAMER",
        "-D__declspec(x)=",
        "-I../jepa",
        "-I" + str(lab),
        "-I" + str(src / "native"),
        "-shared",
        "-fPIC",
        "plan.c",
        "-o",
        "plan.so",
        "-lm",
    ],
    cwd=D,
    check=True,
)
