//! C ABI used by the local Python driver. The handle owns its events and RNGs.
use crate::sim::*;
use std::{ptr, slice};

/// The probe receives a single starting actor and an interpolated player path.
/// It never receives the actor's recorded endpoint or the native hit result.
#[no_mangle]
pub unsafe extern "C" fn arena_forecast(
    actor: *const [f64; 7],
    path: *const [f64; 5],
    n: usize,
    out: *mut [f64; 3],
) -> i32 {
    if actor.is_null() || path.is_null() || out.is_null() || !(2..=256).contains(&n) {
        return -1;
    }
    match forecast(*actor, slice::from_raw_parts(path, n)) {
        Some(r) => {
            *out = r;
            0
        }
        None => -1,
    }
}

/// Caller provides initialized contiguous f64 arrays of the stated lengths.
/// Returns null on a rejected configuration. Release exactly once via arena_free.
#[no_mangle]
pub unsafe extern "C" fn arena_new(
    seed: u64,
    config: *const [f64; PARAMS],
    g: *const [f64; GUN],
    ng: usize,
    plan: *const [f64; EVENT],
    n: usize,
) -> *mut Arena {
    if config.is_null() || g.is_null() || plan.is_null() || ng > 6 || n > 4096 {
        return ptr::null_mut();
    }
    match Arena::new(
        seed,
        *config,
        slice::from_raw_parts(g, ng),
        slice::from_raw_parts(plan, n),
    ) {
        Ok(a) => Box::into_raw(Box::new(a)),
        Err(_) => ptr::null_mut(),
    }
}
#[no_mangle]
pub unsafe extern "C" fn arena_step(a: *mut Arena, action: usize) -> i32 {
    let Some(a) = a.as_mut() else { return -1 };
    a.step(action).map_or(-1, i32::from)
}
#[no_mangle]
pub unsafe extern "C" fn arena_read(a: *const Arena, out: *mut [f64; SUMMARY]) -> i32 {
    if a.is_null() || out.is_null() {
        return -1;
    }
    *out = (*a).summary();
    0
}
#[no_mangle]
pub unsafe extern "C" fn arena_view(a: *const Arena, out: *mut [[f32; 10]; MAX_VIEW]) -> i32 {
    if a.is_null() || out.is_null() {
        return -1;
    }
    (*a).view(&mut *out) as i32
}
#[no_mangle]
pub unsafe extern "C" fn arena_free(a: *mut Arena) {
    if !a.is_null() {
        drop(Box::from_raw(a));
    }
}
