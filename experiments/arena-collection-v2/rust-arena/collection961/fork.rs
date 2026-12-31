//! The original Rust simulator and the extended roster backend share the
//! same fixed-action intervention. No RNG reseed. Terminal states stop early.
#![allow(dead_code)]
mod sim;
use sim::Arena;
use std::{ffi::c_void,ptr};
type Step=unsafe extern "C" fn(*mut c_void,usize,*const f64,*mut f64)->i32;
const H:usize=10;
fn rollout(mut advance:impl FnMut()->i32)->i32{
    for _ in 0..H{let rc=advance();if rc!=0{return rc}}
    0
}
// Exact Rust reference kernels. The saved arena remains owned by the caller.
#[no_mangle]
pub unsafe extern "C" fn rust_reference(src:*const Arena,out:*mut [f64;27])->i32{
    if src.is_null()||out.is_null(){return -1}
    for a in 0..9{
        let mut branch=(*src).clone();
        if rollout(||branch.step(a).map(i32::from).unwrap_or(-1))<0{return -2}
        out.add(a).write(branch.summary());
    }
    0
}
#[no_mangle]
pub unsafe extern "C" fn root(seed:u64,c:*const [f64;25],gun:*const [f64;5],plan:*const [f64;13],n:usize)->*mut Arena{
    if c.is_null()||gun.is_null()||plan.is_null()||n>4096{return ptr::null_mut()}
    match Arena::new(seed,*c,&[*gun],std::slice::from_raw_parts(plan,n)){
        Ok(a)=>Box::into_raw(Box::new(a)),Err(_)=>ptr::null_mut()
    }
}
#[no_mangle]
pub unsafe extern "C" fn dispose(src:*mut Arena){if !src.is_null(){drop(Box::from_raw(src))}}
#[no_mangle]
pub unsafe extern "C" fn advance(src:*mut Arena,a:usize,out:*mut [f64;27])->i32{
    if src.is_null()||out.is_null(){return -1}
    let status=(*src).step(a).map(i32::from).unwrap_or(-1);out.write((*src).summary());status
}
// The extended Lane has no pointers, is trivially copyable, and includes
// hidden state, input delay, all clocks, actors, loot, queues and RNGs.
// Scratch is a disjoint, aligned Lane allocated by the same C++ module.
// SAFETY: invoked synchronously on a worker exclusively owning both handles.
#[no_mangle]
pub unsafe extern "C" fn forks(src:*const c_void,scratch:*mut c_void,bytes:usize,dirs:*const f64,
    step:Step,out:*mut f64,order:i32)->i32{
    if src.is_null()||scratch.is_null()||src==scratch.cast_const()||dirs.is_null()||out.is_null()||bytes==0{return -1}
    for j in 0..9{
        let a=if order==0{j}else{8-j};
        ptr::copy_nonoverlapping(src.cast::<u8>(),scratch.cast::<u8>(),bytes);
        let dst=out.add(12*a);
        let rc=rollout(||step(scratch,a,dirs,dst));
        if rc<0{return rc}
    }
    0
}
