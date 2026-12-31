//! Offline movement path. The host owns the models, handles, history and RNG.
//! rounded.dll has ONE mutable planner. Restore the lane's observation before
//! each plan. Concurrent workers must use independent planner instances.
mod pool;
use crate::{Arena, MAX_VIEW};
use std::slice;
type Frame = [[f32;10]; MAX_VIEW];
type Input = [f32;1370];
type Scores = [f32;9];
// Observed input, raw costs, post-guide costs, proposed and planned action,
// pre-transition damage and income. Never fed back into the controller.
type Sample = [f32;1392];

#[repr(C)]
pub struct Controller {
    observe: unsafe extern "C" fn(*const f32,i32,*const f32,*mut f32,*mut f32,*mut f32),
    guide: unsafe extern "C" fn(*const f32,i32,*const f64,*mut f32,*const f64,*const f32),
    pressure: unsafe extern "C" fn(*mut f32,*const f32,*mut f32),
    choose: unsafe extern "C" fn(i32,*const f32,*mut f32)->i32,
    dirs: *const f64,
    style: *const f64,
    reach: f64,
    horde: i32,
}

// Per-lane public state, independent of the planner selected by the worker.
#[repr(C)]
pub struct Context {
    wave: i32,
    horde: i32,
    reach: f64,
    radius: *const f64,
    route: unsafe extern "C" fn(*const f32,i32,*const f64,i32,i32,*const f64)->i32,
}

unsafe fn observe(c:&Controller,a:&Arena,frame:&mut Frame,row:&mut Input,ctx:Option<&Context>)->Option<i32>{
    let n=a.view(frame);
    if frame[0][8]!=ctx.map_or(17,|v|v.wave) as f32 {return None}
    let s=a.summary();
    let bosses=frame[1..n].iter().filter(|r| r[9]>0.).count();
    let info=[s[6].trunc() as f32,(frame[0][9] as f64-s[3]) as f32,
              ctx.map_or(c.horde,|v|v.horde) as f32,bosses as f32,0.];
    let p=row.as_mut_ptr();
    (c.observe)(frame.as_ptr().cast(), n as i32, info.as_ptr(),p,p.add(1296),p.add(1360));
    if row[1369]!=0. {return None}
    Some(n as i32)
}

/// # Safety
/// Valid immutable controller and n distinct live arena handles. Output buffers
/// have n writable rows; scores and draws each have n rows of nine floats.
/// Null scores requests observations only. Calls exclusively own the planner.
#[no_mangle]
pub unsafe extern "C" fn arena_batch17(
    control:*const Controller,handles:*const *mut Arena,n:usize,
    rows:*mut Input,scores:*const Scores,draws:*const Scores,done:*mut i32
)->i32{
    transition(control,handles,n,rows,scores,draws,done,std::ptr::null_mut(),std::ptr::null())
}

unsafe fn transition(
    control:*const Controller,handles:*const *mut Arena,n:usize,
    rows:*mut Input,scores:*const Scores,draws:*const Scores,done:*mut i32,
    sample:*mut Sample,contexts:*const Context
)->i32{
    if n==0 || n>256 || handles.is_null() || rows.is_null() || done.is_null() ||
       (!scores.is_null() && draws.is_null()) {return -1}
    let Some(c)=control.as_ref() else{return -1};
    if c.dirs.is_null() || c.style.is_null() {return -1}
    let mut frame=[[0.;10]; MAX_VIEW];
    let mut scratch=[0.;1370];
    let mut calls=0;
    for (i,&handle) in slice::from_raw_parts(handles,n).iter().enumerate(){
        if *done.add(i)!=0 {continue}
        let Some(a)=handle.as_mut() else{return -1};
        let ctx=if contexts.is_null() {None} else {Some(&*contexts.add(i))};
        calls+=1;
        if scores.is_null() {
            if observe(c,a,&mut frame,&mut *rows.add(i),ctx).is_none(){return -2}
            continue
        }
        scratch.fill(0.);
        let Some(count)=observe(c,a,&mut frame,&mut scratch,ctx) else{return -2};
        let mut cost=*scores.add(i);
        let base=&scratch[1360..];
        (c.guide)(frame.as_ptr().cast(),count,c.dirs,cost.as_mut_ptr(),c.style,base.as_ptr());
        let hp=frame[0][4]/frame[0][5];
        let params=[(3.*((hp as f64-0.45)/0.4).clamp(0.,1.)) as f32,
                    (ctx.map_or(c.reach,|v|v.reach)*0.7).clamp(195.,350.) as f32,0.12,0.,0.];
        let mut report=[0.;12];
        (c.pressure)(cost.as_mut_ptr(),params.as_ptr(),report.as_mut_ptr());
        // Silent stance has base[9] == 0, so no stay-action logit adjustment.
        let mut probs=[0.;9];
        for j in 0..9 {probs[j]=base[j]-cost[j];}
        let peak=probs.iter().copied().fold(f32::NEG_INFINITY,f32::max);
        for p in &mut probs {*p=(*p-peak).exp();}
        let sum:f32=probs.iter().sum();
        if !sum.is_finite() || sum<=0. {return -3}
        let exp=&*draws.add(i);
        let (mut best,mut proposed)=(-1.,0);
        for j in 0..9 {
            probs[j]/=sum;
            let rank=probs[j]/exp[j];
            if rank>best {best=rank; proposed=j as i32;}
        }
        let mut b=(c.choose)(proposed,probs.as_ptr(),report.as_mut_ptr());
        if let Some(v)=ctx {
            if v.wave==14 || v.wave==19 {
                if v.radius.is_null() {return -6}
                b=(v.route)(frame.as_ptr().cast(),count,c.dirs,b,proposed,v.radius);
            }
        }
        if !sample.is_null() {
            let dst = &mut *sample.add(i);
            let state = a.summary();
            dst[..1370].copy_from_slice(&*rows.add(i));
            dst[1370..1379].copy_from_slice(&*scores.add(i));
            dst[1379..1388].copy_from_slice(&cost);
            dst[1388..].copy_from_slice(&[proposed as f32,b as f32,state[13] as f32,state[14] as f32]);
        }
        let Ok(status)=a.step(b as usize) else{return -4};
        *done.add(i)=i32::from(status);
    }
    calls
}
