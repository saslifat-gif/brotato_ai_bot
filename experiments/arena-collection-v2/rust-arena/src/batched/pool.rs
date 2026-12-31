//! Persistent CPU dispatch for one half of the CUDA pipeline at a time.
//! Each thread owns one independently loaded planner. Arena histories, in
//! contrast, belong to lanes, which may move between workers on every tick.
use super::{Context, transition, Arena, Controller, Input, Sample, Scores};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};

type History = [[f32; 216]; 24];
const AGES: [usize; 5] = [1, 3, 6, 12, 24];

#[derive(Clone, Copy)]
struct Job {
    controller: *const Controller,
    arenas: *const *mut Arena,
    lanes: usize,
    rows: *mut Input,
    scores: *const Scores,
    draws: *const Scores,
    done: *mut i32,
    history: *mut History,
    sample: *mut Sample,
    contexts: *const Context,
    tick: usize,
}

// SAFETY: one dispatch at a time, exclusive mutable slices assigned by fetch_add.
// The caller retains all backing allocations until every worker has replied.
// No callback uses Python, and controllers never share mutable planner state.
unsafe impl Send for Job {}

impl Job {
    unsafe fn execute(self, next: &AtomicUsize) -> i32 {
        let mut remaining = 0;
        loop {
            let lo = next.fetch_add(2, Ordering::Relaxed);
            if lo >= self.lanes {
                return remaining;
            }
            let n = (self.lanes - lo).min(2);
            let contexts = if self.contexts.is_null() { self.contexts } else { self.contexts.add(lo) };
            let handles = self.arenas.add(lo);
            let rows = self.rows.add(lo);
            let done = self.done.add(lo);
            if self.tick != 0 {
                let dst = if self.sample.is_null() { self.sample } else { self.sample.add(lo) };
                let count = transition(self.controller, handles, n, rows,
                    self.scores.add(lo), self.draws.add(lo), done, dst, contexts);
                if count < 0 { return count; }
                if count == 0 { continue; }
            }
            let live = transition(self.controller, handles, n, rows,
                std::ptr::null(), std::ptr::null(), done, std::ptr::null_mut(), contexts);
            if live < 0 { return live; }
            remaining += live;
            for i in lo..lo+n {
                if *self.done.add(i) != 0 { continue; }
                let row = &mut *self.rows.add(i);
                let past = &mut *self.history.add(i);
                for (j, age) in AGES.iter().enumerate() {
                    let offset = (j + 1) * 216;
                    if self.tick == 0 {
                        row.copy_within(0..216, offset);
                    } else {
                        let slot = self.tick.saturating_sub(*age) % 24;
                        row[offset..offset + 216].copy_from_slice(&past[slot]);
                    }
                }
                // Read age 24 before replacing the oldest slot.
                past[self.tick % 24].copy_from_slice(&row[..216]);
            }
        }
    }
}

struct Worker {
    send: Option<mpsc::SyncSender<Job>>,
    result: mpsc::Receiver<i32>,
    thread: Option<JoinHandle<()>>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.send.take();
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

pub struct Pool {
    next: Arc<AtomicUsize>,
    workers: Vec<Worker>,
}

#[no_mangle]
pub extern "C" fn arena_pool_new(count: usize) -> *mut Pool {
    if !(1..=16).contains(&count) { return std::ptr::null_mut(); }
    let mut pool = Pool {
        next: Arc::new(AtomicUsize::new(0)),
        workers: Vec::with_capacity(count),
    };
    for index in 0..count {
        let next = pool.next.clone();
        let (send, jobs) = mpsc::sync_channel::<Job>(1);
        let (reply, result) = mpsc::sync_channel(1);
        let worker = thread::Builder::new().name(format!("arena-{index}")).spawn(move || {
            while let Ok(job) = jobs.recv() {
                let value = unsafe { job.execute(&next) };
                if reply.send(value).is_err() { break; }
            }
        });
        let Ok(handle) = worker else { return std::ptr::null_mut() };
        pool.workers.push(Worker { send: Some(send), result, thread: Some(handle) });
    }
    Box::into_raw(Box::new(pool))
}

/// # Safety
/// Exclusive live pool. Controls has one independent planner per worker.
/// Arena handles, rows, scores, draws, status and history have n nonaliasing
/// entries each. Tick zero initializes observations; later ticks must be
/// consecutive, with the previous observation's scores and matching noise.
#[no_mangle]
pub unsafe extern "C" fn arena_pool_step(
    pool: *mut Pool, controls: *const Controller, arenas: *const *mut Arena,
    n: usize, rows: *mut Input, scores: *const Scores, draws: *const Scores,
    done: *mut i32, history: *mut History, tick: usize,
) -> i32 {
    arena_pool_sample(pool,controls,arenas,n,rows,scores,draws,done,history,tick,std::ptr::null_mut())
}

/// # Safety
/// Same contract as arena_pool_step. A non-null sample must additionally
/// provide n distinct writable rows of 1392 floats for the current tick.
#[no_mangle]
pub unsafe extern "C" fn arena_pool_sample(
    pool: *mut Pool, controls: *const Controller, arenas: *const *mut Arena,
    n: usize, rows: *mut Input, scores: *const Scores, draws: *const Scores,
    done: *mut i32, history: *mut History, tick: usize, sample: *mut Sample,
) -> i32 {
    arena_pool_campaign(pool,controls,arenas,n,rows,scores,draws,done,history,tick,sample,std::ptr::null())
}

/// # Safety
/// As for arena_pool_sample. Non-null contexts point to n read-only lane
/// descriptors whose controller functions and radius arrays live through the call.
#[no_mangle]
pub unsafe extern "C" fn arena_pool_campaign(
    pool: *mut Pool, controls: *const Controller, arenas: *const *mut Arena,
    n: usize, rows: *mut Input, scores: *const Scores, draws: *const Scores,
    done: *mut i32, history: *mut History, tick: usize, sample: *mut Sample,
    contexts: *const Context,
) -> i32 {
    let Some(pool) = pool.as_mut() else { return -1 };
    if controls.is_null() || arenas.is_null() || rows.is_null() || history.is_null()
        || done.is_null() || !(1..=256).contains(&n) || tick > 2160
        || (tick != 0 && (scores.is_null() || draws.is_null())) {
        return -1;
    }
    pool.next.store(0, Ordering::Relaxed);
    let mut sent = 0;
    for (i, worker) in pool.workers.iter().enumerate() {
        let job = Job { controller: controls.add(i), arenas, lanes: n, rows,
                        scores, draws, done, history, sample, contexts, tick };
        if worker.send.as_ref().unwrap().send(job).is_err() { break; }
        sent += 1;
    }
    // Always join the full batch, even if one worker rejects its input.
    let mut total = if sent == pool.workers.len() { 0 } else { -5 };
    for worker in &pool.workers[..sent] {
        let result = worker.result.recv().unwrap_or(-5);
        if result < 0 { total = result; }
        else if total >= 0 { total += result; }
    }
    total
}

/// # Safety
/// The non-null pool must be idle and freed exactly once.
#[no_mangle]
pub unsafe extern "C" fn arena_pool_free(pool: *mut Pool) {
    if !pool.is_null() { drop(Box::from_raw(pool)); }
}
