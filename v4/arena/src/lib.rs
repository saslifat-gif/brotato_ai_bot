//! Persistent CPU workers. Each owns its arenas. No Python callbacks or
//! borrowed pointers cross threads, and scheduling never changes a lane's seed.
mod sim;
use sim::hall::{Lane, Profile, Row, OBS};
use std::{
    slice,
    sync::mpsc::{sync_channel, Receiver, SyncSender},
    thread,
};

struct Block {
    actions: Vec<u8>,
    rows: Vec<Row>,
}
struct Worker {
    tx: Option<SyncSender<Block>>,
    rx: Receiver<Block>,
    task: Option<thread::JoinHandle<()>>,
    block: Option<Block>,
}
impl Drop for Worker {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(task) = self.task.take() {
            let _ = task.join();
        }
    }
}
pub struct Pool {
    workers: Vec<Worker>,
    count: usize,
}
impl Pool {
    fn new(
        profiles: &[Profile],
        count: usize,
        threads: usize,
        seed: u64,
        start: u8,
        danger: u8,
        repeat: u8,
    ) -> Option<Self> {
        if !(1..=4096).contains(&count)
            || !(1..=64).contains(&threads)
            || profiles.is_empty()
            || profiles.len() > count
            || start > 20
            || danger > 6
            || !(1..=12).contains(&repeat)
        {
            return None;
        }
        for p in profiles {
            if !p.iter().all(|v| v.is_finite() && v.abs() <= 10000.)
                || ![8, 12, 13, 21].iter().all(|&i| p[i].fract() == 0.)
                || !(0.0..=24.).contains(&p[8])
                || !(1.0..=12.).contains(&p[12])
                || !(1.0..=300.).contains(&p[15])
                || !(0.0..=511.).contains(&p[21])
                || !(1.0..=999.).contains(&p[0])
                || p[3] < -95.
                || p[22] < -100.
                || p[11] < 0.02
                || p[16] <= 0.
                || p[17] <= 0.
                || p[18] < 0.
                || p[19] < 10.
            {
                return None;
            }
        }
        let mut workers = Vec::new();
        for lo in (0..count).step_by(count.div_ceil(threads)) {
            let hi = (lo + count.div_ceil(threads)).min(count);
            let mut lanes = Vec::new();
            let mut block = Block {
                actions: vec![0; hi - lo],
                rows: vec![[0.; OBS + 4]; hi - lo],
            };
            for i in lo..hi {
                let lane = Lane::new(
                    profiles[i % profiles.len()],
                    seed.wrapping_add(i as u64),
                    start,
                    danger,
                )
                .ok()?;
                lane.observe(&mut block.rows[i - lo]);
                lanes.push(lane);
            }
            let (tx, recv) = sync_channel::<Block>(1);
            let (send, rx) = sync_channel(1);
            let task = thread::Builder::new()
                .spawn(move || {
                    while let Ok(mut b) = recv.recv() {
                        for ((a, &action), row) in lanes.iter_mut().zip(&b.actions).zip(&mut b.rows)
                        {
                            if a.advance(action, repeat, row).is_err() {
                                return;
                            }
                        }
                        if send.send(b).is_err() {
                            return;
                        }
                    }
                })
                .ok()?;
            workers.push(Worker {
                tx: Some(tx),
                rx,
                task: Some(task),
                block: Some(block),
            });
        }
        Some(Self { workers, count })
    }
    fn run(&mut self, actions: Option<&[u8]>, out: &mut [Row]) -> Option<()> {
        let mut offset = 0;
        if let Some(a) = actions {
            if a.iter().any(|&x| x >= 9) {
                return None;
            }
            for worker in &mut self.workers {
                let mut b = worker.block.take()?;
                let end = offset + b.actions.len();
                b.actions.copy_from_slice(&a[offset..end]);
                worker.tx.as_ref()?.send(b).ok()?;
                offset = end;
            }
        }
        offset = 0;
        for worker in &mut self.workers {
            if actions.is_some() {
                worker.block = Some(worker.rx.recv().ok()?);
            }
            let rows = &worker.block.as_ref()?.rows;
            out[offset..offset + rows.len()].copy_from_slice(rows);
            offset += rows.len();
        }
        Some(())
    }
}

/// # Safety
/// profiles points to n initialized, aligned arrays of 24 doubles. The returned
/// handle has one owner, which must release it exactly once with hall_free.
#[no_mangle]
pub unsafe extern "C" fn hall_new(
    profiles: *const Profile,
    n: usize,
    count: usize,
    threads: usize,
    seed: u64,
    start: u8,
    danger: u8,
    repeat: u8,
) -> *mut Pool {
    if profiles.is_null() || n > 4096 {
        return std::ptr::null_mut();
    }
    Pool::new(
        slice::from_raw_parts(profiles, n),
        count,
        threads,
        seed,
        start,
        danger,
        repeat,
    )
    .map_or(std::ptr::null_mut(), |p| Box::into_raw(Box::new(p)))
}
/// # Safety
/// p is an exclusive live handle. Input is null for observation, otherwise
/// count bytes. Output holds count x width aligned floats and cannot alias input.
#[no_mangle]
pub unsafe extern "C" fn hall_step(
    p: *mut Pool,
    a: *const u8,
    out: *mut Row,
    count: usize,
    width: usize,
) -> bool {
    let Some(pool) = p.as_mut() else { return false };
    if out.is_null() || count != pool.count || width != OBS + 4 {
        return false;
    }
    let actions = if a.is_null() {
        None
    } else {
        Some(slice::from_raw_parts(a, count))
    };
    pool.run(actions, slice::from_raw_parts_mut(out, count))
        .is_some()
}
/// # Safety
/// p must be null or the unique handle returned by hall_new, with no pending calls.
#[no_mangle]
pub unsafe extern "C" fn hall_free(p: *mut Pool) {
    if !p.is_null() {
        drop(Box::from_raw(p))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn profiles() -> Vec<Profile> {
        include_str!("../roster.csv")
            .lines()
            .skip(1)
            .map(|r| {
                r.split(',')
                    .skip(1)
                    .map(|x| x.parse::<f64>().unwrap())
                    .collect::<Vec<_>>()
                    .try_into()
                    .unwrap()
            })
            .collect()
    }
    #[test]
    fn all_profiles_all_waves() {
        let p = profiles();
        assert!(p.len() >= 50);
        for w in 1..=20 {
            for (i, &x) in p.iter().enumerate() {
                let mut l = Lane::new(x, i as u64, w, 6).unwrap();
                let mut row = [0.; OBS + 4];
                for t in 0..30 {
                    l.advance(t % 9, 4, &mut row).unwrap();
                }
                assert!(row.iter().all(|x| x.is_finite()));
            }
        }
    }
    #[test]
    fn deterministic_across_workers_and_autoreset() {
        let p = profiles();
        let count = p.len();
        let mut a = Pool::new(&p, count, 1, 77, 1, 6, 6).unwrap();
        let mut b = Pool::new(&p, count, 7, 77, 1, 6, 6).unwrap();
        let mut x = vec![[0.; OBS + 4]; count];
        let mut y = x.clone();
        assert!(a.run(Some(&vec![9; count]), &mut x).is_none());
        let mut finished = false;
        for t in 0..110 {
            let act = vec![t % 9; count];
            a.run(Some(&act), &mut x).unwrap();
            b.run(Some(&act), &mut y).unwrap();
            assert_eq!(x, y);
            finished |= x.iter().any(|r| r[OBS + 3] > 0.);
        }
        assert!(finished);
    }
}
