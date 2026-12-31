"""Hash-checked private MPC planners and persistent Rust CPU dispatch."""
from contextlib import ExitStack, contextmanager
import ctypes as ct
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import _ctypes

import numpy as np
from arena import lib as arena

P, Z = ct.c_void_p, ct.c_size_t
arena.arena_pool_new.argtypes = [Z]
arena.arena_pool_new.restype = P
arena.arena_pool_step.argtypes = [P,P,P,Z,P,P,P,P,P,Z]
arena.arena_pool_step.restype = ct.c_int
arena.arena_pool_free.argtypes = [P]
arena.arena_pool_free.restype = None


@contextmanager
def planners(model, pins, count):
    if not 1 <= count <= 16:
        raise ValueError('Expected 1-16 CPU workers')
    if count == 1:
        yield [model]
        return
    binary = Path(model.lib._name).read_bytes()
    expected = pins['rounded.dll']
    if hashlib.sha256(binary).hexdigest() != expected:
        raise RuntimeError('Planner changed after preflight')
    with TemporaryDirectory(prefix='rust-arena-mpc-') as temp, ExitStack() as stack:
        owners = []
        seen = {model.lib._handle}
        for i in range(count):
            path = Path(temp) / f'planner-{i}.dll'
            path.write_bytes(binary)
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise RuntimeError('Planner copy mismatch')
            lib = ct.CDLL(str(path))
            stack.callback(_ctypes.FreeLibrary, lib._handle)
            if lib._handle in seen:
                raise RuntimeError('Planner state is not isolated')
            seen.add(lib._handle)
            owners.append(SimpleNamespace(lib=lib,live=model.live,dirs=model.dirs,styles=model.styles,radius=model.radius))
        yield owners


@contextmanager
def worker_pool(count):
    handle = arena.arena_pool_new(count)
    if not handle:
        raise RuntimeError('Failed to start Rust CPU workers')
    try:
        yield handle
    finally:
        arena.arena_pool_free(handle)


class Context(ct.Structure):
    _fields_ = [('wave',ct.c_int),('horde',ct.c_int),('reach',ct.c_double),('radius',P),('route',P)]


class Parallel:
    """Lane-aligned buffers owned until the final synchronous CPU step."""
    def __init__(self, controller, owners, envs, engine, done, pool, offset):
        n = len(envs)
        self.group = slice(offset,offset+n)
        self.rows = engine.rows[self.group]
        self.out = engine.out[self.group]
        self.done = done[self.group]
        if not (1 < len(owners) <= 16 and 1 <= n <= 256 and self.rows.shape==(n,1370)
                and self.rows.dtype==np.float32 and self.rows.flags.c_contiguous
                and self.out.shape==(n,9) and self.out.is_contiguous()
                and self.out.element_size()==4 and self.out.device.type=='cpu'
                and self.done.shape==(n,) and self.done.dtype==np.int32
                and self.done.flags.c_contiguous):
            raise ValueError('Invalid worker layout')
        self.owners = owners
        self.envs = envs
        self.ctrl = (controller*len(owners))(*(controller(owner,envs[0]) for owner in owners))
        self.handles = (P*n)(*(env.ptr for env in envs))
        self.history = np.zeros((n,24,216),dtype=np.float32)
        self.args = pool,self.ctrl,self.handles,n,self.rows.ctypes.data,self.out.data_ptr()
        self.tail = self.done.ctypes.data,self.history.ctypes.data
        self.tick = 0
        self.contexts = None
        if getattr(engine,'campaign',False):
            if len({e.w for e in envs})!=1:
                raise ValueError('Group must be on one wave')
            owner = owners[0]
            self.contexts = (Context*n)(*(Context(e.w,e.tag=='horde',e.reach,owner.radius.ctypes.data,
                                           ct.cast(owner.live.route_live,P)) for e in envs))
            arena.arena_pool_campaign.argtypes = arena.arena_pool_step.argtypes+[P,P]
            arena.arena_pool_campaign.restype = ct.c_int
        self.samples = getattr(engine, 'samples', None)
        if self.samples is not None:
            if not (self.samples.shape==((int(self.envs[0].cfg[2]*24)+7)//8,len(engine.rows),1392)
                    and self.samples.dtype==np.float32 and self.samples.flags.c_contiguous
                    and self.samples.flags.writeable):
                raise ValueError('Expected writable FP32 trace every eight decisions')
            arena.arena_pool_sample.argtypes = arena.arena_pool_step.argtypes+[P]
            arena.arena_pool_sample.restype = ct.c_int

    def start(self):
        if self.contexts is not None:
            self.live = arena.arena_pool_campaign(*self.args,None,*self.tail,0,None,self.contexts)
        else:
            self.live = arena.arena_pool_step(*self.args,None,*self.tail,0)
        if self.live != len(self.envs):
            raise RuntimeError(('Invalid initial lane count',self.live))
        return self.live

    def advance(self, exp):
        if exp.shape!=(len(self.envs),9) or exp.dtype!=np.float32 or not exp.flags.c_contiguous:
            raise ValueError('Noncontiguous or mismatched random draws')
        self.tick += 1
        count = self.live
        dst = None
        if self.samples is not None and (self.tick-1)%8==0:
            dst = self.samples[(self.tick-1)//8,self.group]
        if self.contexts is not None:
            ptr = None if dst is None else dst.ctypes.data
            self.live = arena.arena_pool_campaign(*self.args,exp.ctypes.data,*self.tail,self.tick,ptr,self.contexts)
        elif dst is not None:
            self.live = arena.arena_pool_sample(*self.args,exp.ctypes.data,*self.tail,self.tick,dst.ctypes.data)
        else:
            self.live = arena.arena_pool_step(*self.args,exp.ctypes.data,*self.tail,self.tick)
        if not 0 <= self.live <= count:
            raise RuntimeError(('Rust CPU dispatch',self.live))
        return count,self.live
