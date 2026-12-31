"""Frozen Boss Lab movement and learned contact forecast on live observations."""
import ctypes as ct
import hashlib
from pathlib import Path
import shutil

import numpy as np
import torch

from tools.launch.streamer_boss_large import LAB_COMMIT, WEIGHTS, library, predictor
from v4.practice.runtime import digest
from v4.dots_predict import LivePredictor
from v4.streamer_projectiles import ShotTracker


LAB = Path("models/arena/streamer") / f"boss-lab-{LAB_COMMIT[:7]}"
REQUEST = "streamer-large-once.json"


def parameters(net):
    h=hashlib.sha256()
    for p in net.state_dict().values():
        h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


class StreamerLarge(LivePredictor):
    def __init__(self,root,output,request):
        lab=root/LAB
        build=(lab/request['build']).resolve(strict=True)
        if build.parent!=lab.resolve() or request['commit']!=LAB_COMMIT:
            raise ValueError('Unexpected Boss Lab build')
        for src,key in [(build/'batch.so','library'),(build/'actor.npy','head'),(lab/'large.pt','predictor')]:
            if digest(src)!=request[key]:
                raise ValueError('Boss Lab artifact changed')
        self.actor=np.load(build/'actor.npy',allow_pickle=False)
        if self.actor.shape!=(9,35) or self.actor.dtype!=np.float32 or not self.actor.flags.c_contiguous:
            raise ValueError('Invalid Boss Lab head')
        self.net=predictor(lab).requires_grad_(False)
        self.lib=ct.CDLL(str(build/'batch.so'))
        f=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
        self.lib.lab_live.argtypes=[f,ct.c_int,f,f,f]
        self.lib.lab_live.restype=None
        self.lib.lab_demo_head.argtypes=[f]
        self.lib.lab_demo_head.restype=None
        expected=np.zeros_like(self.actor)
        self.lib.lab_demo_head(expected)
        if not np.array_equal(self.actor,expected):
            raise ValueError('Expected the published movement weights')
        self.actor.flags.writeable=False
        self.frame=np.empty((321,10),np.float32)
        self.features=np.empty((1,216),np.float32)
        self.logits=np.empty(9,np.float32)
        self.tensor=torch.from_numpy(self.features)
        self.base=torch.from_numpy(self.logits)
        self.steps=0
        self.tracker=ShotTracker()
        self.shot_velocities={}
        self.meta=dict(name='boss_lab_large',commit=LAB_COMMIT,sha256=WEIGHTS,head=request['head'],
                       library=request['library'],parameters=parameters(self.net),penalty=12,
                       scope='all_combat',inputs=216,actions=9,projectile_tracking='position_delta_v1')
        self.archive=output/'boss-lab'
        self.archive.mkdir()
        for src in (lab/'large.pt',build/'actor.npy',build/'batch.so'):
            shutil.copyfile(src,self.archive/src.name)

    def verify(self):
        if (parameters(self.net)!=self.meta['parameters'] or digest(self.archive/'large.pt')!=WEIGHTS
                or digest(self.archive/'actor.npy')!=self.meta['head']
                or digest(self.archive/'batch.so')!=self.meta['library']):
            raise ValueError('Frozen Boss Lab build changed')
        return dict(self.meta,decisions=self.steps,updates=0)

def arm_once(parent):
    """Prepare the published actor for one normal frozen Streamer handoff."""
    import fcntl
    import json
    import os
    import tempfile
    from v4.live_storage import require_arena_space

    runs = Path("models/live-linux")
    request = runs / REQUEST

    def check_parent():
        if any((runs / file).read_text().strip() != parent for file in ("current", "verified")):
            raise ValueError("Expected the current verified session")
        game = json.loads((runs / parent / "verified-game.json").read_bytes())
        if (game["session"] != parent or game["character"] != "character_streamer"
                or game["danger"] != 5 or game["result"] != "death"):
            raise ValueError("Expected a completed Streamer Danger 5 loss")
        if request.exists():
            raise FileExistsError(request)

    check_parent()
    require_arena_space(LAB)
    predictor(LAB)
    build = Path(tempfile.mkdtemp(dir=LAB, prefix="live-"))
    lib = library(LAB, build, live=True)
    actor = np.zeros((9, 35), np.float32)
    lib.lab_demo_head(actor)
    np.save(build / "actor.npy", actor)
    params = dict(parent=parent, commit=LAB_COMMIT, build=build.name, predictor=WEIGHTS,
                  head=digest(build / "actor.npy"), library=digest(build / "batch.so"))
    manifest = build / "request.json"
    manifest.write_text(json.dumps(params))
    # Publish without overwriting another request or racing an entering game.
    with (runs / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_parent()
        os.link(manifest, request)
    return params


if __name__ == "__main__":
    import argparse
    import os
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once-after", required=True, help="Verified Streamer session ID")
    print(arm_once(parser.parse_args().once_after))
