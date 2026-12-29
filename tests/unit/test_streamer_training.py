"""Check the two offline policies without attaching to a game."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
from tools.launch import bull_continuous as sim
from tools.launch.streamer_arena import utility,projection
from v4.streamer_shop import CHAR,FEATURES,features,score,validate,freeze
from v4.practice.runtime import atomic_json,digest


@pytest.fixture(scope='module')
def lib(tmp_path_factory):
    pytest.importorskip('ziglang')
    return sim.build(tmp_path_factory.mktemp('streamer'),streamer=True)


def sample():
    r=np.zeros((1,sim.INPUT),np.float32)
    r[0,:24]=[4,2048,1536,1000,750,25,25,450,0,0,0,14,0,0,0,0,0,0,0,20,100,16,300,0]
    return r


def play(lib,r,actions):
    worlds=sim.initialize(lib,r,23)
    for a in actions:
        lib.step_batch(worlds,1,np.array([a],np.int32))
    return sim.results(lib,worlds,len(actions))[0]


def test_credits_require_a_full_stop(lib):
    r=sample()
    assert play(lib,r,[0]*23)[7]==0
    assert play(lib,r,[0]*24)[7]==3
    assert play(lib,r,[0]*17+[2]+[0]*19)[7]==0
    r[0,20]=999
    assert play(lib,r,[0]*48)[9]==50


def test_moving_shot_and_no_bull_blast(lib):
    r=sample()
    r[0,13]=r[0,16]=1
    r[0,24:32]=(110,0,0,0,13,16,4,0)
    assert play(lib,r,[0])[6]==0 and play(lib,r,[4])[6]==1
    r[0,23]=24
    r[0,24]=2
    loss=play(lib,r,[0])
    assert loss[3]==4 and loss[5]==0 and loss[6]==0


def test_attack_reward_counts_nonlethal_damage_and_excludes_overkill(lib):
    r=sample()
    r[0,13]=r[0,16]=1
    r[0,24:32]=(110,0,0,0,8000,16,4,0)
    standing=play(lib,r,[0])
    moving=play(lib,r,[4])
    assert moving[6]==standing[6]==0
    assert moving[11]==pytest.approx(1.)
    assert standing[11]==pytest.approx(1/1.4)
    for w in (4,12,20):
        assert utility(moving,w,1)>utility(standing,w,1)
    r[0,28]=1
    assert play(lib,r,[4])[11]==pytest.approx(1/14)


def test_arena_actor_observes_live_timer_and_wallet_limits(lib):
    rows=np.repeat(sample(),4,axis=0)
    rows[:,0]=[1,11,19,20]
    rows[:,19]=[10,30,30,45]
    rows[:,20]=[0,175,500,900]
    obs=sim.observe(lib,sim.initialize(lib,rows,17))
    np.testing.assert_allclose(obs[:,5],.5)
    np.testing.assert_allclose(obs[:,7],[0,.35,1.,1.])


def test_lifesteal_is_per_hit_and_capped_in_the_simulator(lib):
    r=np.pad(sample(),((0,0),(0,1)))
    r[0,5]=10
    r[0,13]=r[0,16]=2
    r[0,21]=1
    r[0,24:40]=np.tile([210,0,0,0,500,16,4,0],2)
    assert play(lib,r,[0]*4)[4]==0
    r[0,-1]=100
    assert play(lib,r,[0])[4]==1
    assert play(lib,r,[0]*3)[4]==1
    assert play(lib,r,[0]*5)[4]==2
    r[0,5]=25
    assert play(lib,r,[0]*4)[4]==0


def test_new_and_archived_streamer_rows_keep_samples_separate(lib):
    r=np.repeat(sample(),2,axis=0)
    r[1,5]=9
    from tools.launch.streamer_snapshot import WIDTH
    assert lib.input_width==WIDTH
    assert list(sim.results(lib,sim.initialize(lib,r,99),1)[:,2])==[25,9]
    archive=SimpleNamespace(input_width=sim.INPUT)
    assert np.array_equal(sim.native_rows(archive,sim.native_rows(lib,r)),r)


def test_warning_is_visible_before_it_can_hit(lib):
    assert sim.actor_columns(lib)[20:22]==[733,734]
    r=np.pad(np.repeat(sample(),80,axis=0),((0,0),(0,3)))
    r[:,0]=13
    r[:40,-1]=1
    worlds=sim.initialize(lib,r,239)
    def step():
        lib.step_batch(worlds,len(r),np.zeros(len(r),dtype=np.int32))
    step()
    obs=sim.observe(lib,worlds)
    assert (obs[:40,739]>0).all() and (obs[:,741]==0).all()
    assert (obs[40:,733:742]==0).all()
    assert (obs[:40,737]==273./2048).all()
    for _ in range(5):
        step()
    assert not sim.results(lib,worlds,6)[:,5].any()
    for _ in range(3):
        step()
    stats=sim.results(lib,worlds,9)
    assert stats[:40,5].sum()>0 and not stats[40:,5].any()
    for _ in range(8):
        step()
    assert (sim.observe(lib,worlds)[:,733:742]==0).all()


def test_actual_warning_is_not_tied_to_a_fixed_elite_wave(monkeypatch):
    from tools.launch import streamer_arena as arena
    monkeypatch.setattr(sim,'record',lambda *a,**kw:sample()[0])
    gun=dict(id='weapon_slingshot',damage=26,crit_chance=.1,cooldown_duration=29,range=300,cooldown_remaining=8)
    row=dict(wave=14,nearby=[],weapons=[gun],wallet=100,stats=dict(attack_speed=40))
    assert arena.encode(dict(row,warnings=4),1,0)[-1]==1
    assert arena.encode(dict(row,warnings=0),1,0)[-1]==0


def test_elite_phase_is_causal_and_distant_slots_survive_a_crowd():
    from tools.launch.streamer_elites import annotate
    import copy
    def event(t,x):
        return dict(wave_number=20,timestamp_ms=t,boss_context=dict(player=[1000,750],
            threats=[dict(id='predator',position=[x,750],velocity=[-240,0]),
                     dict(id='invoker',position=[200,810],velocity=[160,0])]))
    row=dict(wave=20,time=10,x=1000,y=750,nearby=[dict(runtime_id=str(i)) for i in range(12)],
             elites=[dict(runtime_id=k,id=k,hp=4000,max_hp=8000) for k in ('predator','invoker')])
    earlier=copy.deepcopy(row)
    annotate([row],[event(8,1700),event(11,1300)])
    annotate([earlier],[event(8,1700)])
    assert row==earlier and len(row['nearby'])==12
    assert row['nearby'][-2]['id']=='predator' and row['nearby'][-2]['dx']==700
    assert row['nearby'][-1]['id']=='invoker'
    assert [m[0] for m in row['_elite']]==[11,12]


def test_croc_charge_retains_heading_and_boss_channels(lib):
    from tools.launch.streamer_elites import extend
    r=np.pad(sample()[0],(0,3))
    r[0]=11
    r[13]=r[16]=1
    r[23]=40
    r[24:32]=[300,0,-950,0,4000,40,17,4]
    meta=[1,1,8000,2,1,0,-300,0,1,-1,.12,.34]
    world=sim.initialize(lib,extend({'_elite':[meta]},r)[None,:],231)
    obs=sim.observe(lib,world)[0]
    np.testing.assert_allclose(obs[[36,38,39,384,385,391]],[.5,1,1,.12,.34,1])
    for _ in range(3):
        lib.step_batch(world,1,np.array([2],np.int32))
    after=sim.observe(lib,world)[0]
    assert after[34]==pytest.approx(-.95)
    assert after[35]==pytest.approx(0)


def test_elite_speed_lookup_and_archived_views_are_distinct(lib):
    from tools.launch.streamer_elites import KINDS,tracks
    assert len(KINDS)==lib.elite_kinds()
    rows=[dict(timestamp_ms=200,wave_number=11,
               boss_context=dict(player=(0,0),threats=[
                    dict(id=name,position=(350,0),velocity=(-280,0))
                    for name in ('croc','gargoyle')]))]
    result=list(tracks(rows))
    assert [(t['kind'],t['slow']) for t in result]==[(1,70),(10,70)]
    assert [(t['kind'],t['slow']) for t in tracks(rows,limit=9)]==[(1,0)]


def test_gargoyle_casts_a_moving_ring_then_static_pillars_then_bullets(lib):
    from tools.launch.streamer_elites import extend
    def world(left):
        row=np.pad(sample()[0],(0,3))
        row[0]=11
        row[13]=row[16]=1
        row[19]=left
        row[23]=200
        row[24:32]=[-500,0,0,350,7876,40,17,0]
        meta=[1,10,7876,0,0,0,500,0,0,-1,.12,.34]
        return sim.initialize(lib,extend({'_elite':[meta]},row)[None,:],78)
    def step(w,count):
        for _ in range(count):
            lib.step_batch(w,1,np.zeros(1,np.int32))
        return sim.observe(lib,w)[0]
    def positions(obs):
        p=obs[732:832].reshape(10,10)
        assert np.all(p[:,5]>0)
        return p[:,1:3]*[2048,1536]
    early=world(46)
    obs=step(early,10)
    assert obs[38]==1 and obs[35]==pytest.approx(.35)
    # The cast originates at the boss position before this tick's motion.
    center=obs[32:34]*[2048,1536]-obs[34:36]*1000/sim.HZ
    np.testing.assert_allclose(np.linalg.norm(positions(obs)-center,axis=1),150+375/24,atol=.01)
    np.testing.assert_allclose(np.linalg.norm(positions(step(early,1))-center,axis=1),150+750/24,atol=.01)
    mid=world(24)
    first=step(mid,10)
    assert first[34]==pytest.approx(.2625)
    np.testing.assert_allclose(positions(first),positions(step(mid,1)))
    late=step(world(10),6)
    assert late[9]*128==4 and not late[732:832].any()
    speeds=np.linalg.norm(late[192:224].reshape(4,8)[:,2:4],axis=1)
    np.testing.assert_allclose(speeds,.35,atol=1e-5)


def test_real_warning_set_is_sorted_and_expires(lib):
    from tools.launch.streamer_elites import extend
    r=np.pad(sample()[0],(0,3))
    shapes=[[140,0,0,0,0,.15,.12,0],[10,0,0,0,0,.08,.14,23]]
    world=sim.initialize(lib,extend({'attack_shapes':shapes},r)[None,:],7)
    obs=sim.observe(lib,world)[0]
    np.testing.assert_allclose(obs[[733,737,743,747]],np.array([10,46,140,273])/2048)
    for _ in range(8):
        lib.step_batch(world,1,np.zeros(1,np.int32))
    assert not sim.observe(lib,world)[0,732:832].any()
    assert sim.results(lib,world,8)[0,5]==1


def test_sweep_geometry_respects_motion_rotation_and_activation():
    from tools.launch.streamer_warnings import geometry,intersects
    warning=dict(slash_frames=[[.1,0,0,100,8],[.3,0,0,100,8]],
                 velocity=dict(x=300,y=0),rotation=np.pi/2)
    t=np.array([0,.1,.2,.3,.4])
    g=geometry(warning,t)
    # Moving vertical rectangle. Two paths share the same attack.
    points=np.array([[[0,0],[30,75],[60,90],[90,0],[120,0]],
                     [[0,0],[60,0],[0,40],[90,0],[120,0]]])
    assert intersects(g,points).tolist()==[[False,True,True,True,False],[False,False,False,True,False]]


def test_warning_probe_uses_common_random_draws(lib):
    from tools.launch import streamer_warnings
    w=dict(slash_frames=[[.2,1000,750,100,8],[.3,1000,750,100,8]],
           position=dict(x=1000,y=750),velocity=dict(x=0,y=0),rotation=0.,
           width=200,height=16,time_to_activate=.2)
    def actor(obs):
        return np.zeros((len(obs),9))
    from unittest.mock import patch
    with patch.object(sim,'policy_eval',lambda model,obs:actor(obs)):
        scores=streamer_warnings.sweep_rewards(lib,None,[(sample()[0],[w])],[(1,2),(1,2)],10)
    np.testing.assert_array_equal(scores[0],scores[1])


def test_rare_contact_weight_depends_on_cases_not_seed_count():
    from tools.launch.streamer_arena import add_contact_trials
    ordinary=dict(utility=1.1,survival=.99)
    data=np.array([[.5,1,0,0,0],[0,0,0,1,0]])
    assert add_contact_trials(ordinary,[],0)==ordinary
    first=add_contact_trials(ordinary,[data],2)
    again=add_contact_trials(ordinary,[data]*32,2)
    assert first['utility']==again['utility']==pytest.approx(.98*1.1+.02*.25)
    assert first['unhurt']==.5 and again['contact_trials']==64
    assert add_contact_trials(ordinary,[data]*15,30)['contact_weight']==.20


def test_moving_pillar_is_only_dangerous_inside_its_active_interval():
    from tools.launch.streamer_warnings import pillar,pillar_hit,end_time
    w=dict(id='res://projectiles/pillar_enemy/pillar_projectile.tscn',shape='circle',
           radius=23,time_to_activate=.2,duration=.14,
           position=dict(x=0,y=10),velocity=dict(x=150,y=0))
    assert pillar(w) and end_time(w)==pytest.approx(.34)
    assert not pillar(dict(w,id='another.tscn'))
    times=np.array([.1,.2,.25,.3,.35])
    p=np.array([[15,20],[30,20],[81.5,20],[88,20],[52,20]])
    assert pillar_hit(w,p,times).tolist()==[False,True,False,True,False]


@pytest.mark.parametrize('speed',[200,500,600])
def test_projectiles_count_only_damaging_hits(lib,speed):
    r=sample()
    r[0,14]=1
    r[0,120:125]=[75,0,-speed,0,17]
    stats=play(lib,r,[0]*8)
    assert stats[3]==8 and stats[5]==1
    assert utility(stats,4,1)-utility(stats,4,1,shot_cost=.75)==pytest.approx(.375)
    r[0,9]=100
    dodged=play(lib,r,[0]*8)
    assert dodged[3]==dodged[5]==0


@pytest.mark.parametrize('wave,speeds',[(13,{200,600}),(14,{500}),(15,{500})])
def test_generated_shot_speeds_match_sources(lib,wave,speeds):
    rows=np.repeat(sample(),384,axis=0)
    rows[:,0]=wave
    rows[:,13]=rows[:,16]=1
    if wave==13:
        rows[:192,24:32]=[300,0,0,345,88,14,16,0]
        rows[192:,24:32]=[450,0,0,0,28,22,11,3]
    else:
        rows[:,24:32]=[300,0,0,300,1,20,20,4]
        rows[:192,31]=7
    worlds=sim.initialize(lib,rows,315)
    for _ in range(8):
        lib.step_batch(worlds,len(rows),np.zeros(len(rows),dtype=np.int32))
    obs=sim.observe(lib,worlds)
    assert set(np.rint(np.linalg.norm(obs[:,194:196],axis=1)*1000))-{0}==speeds
    if wave!=13:
        # A surviving Junkie has no death shot.
        rows[:,28]=80
        worlds=sim.initialize(lib,rows,315)
        lib.step_batch(worlds,len(rows),np.zeros(len(rows),np.int32))
        assert not sim.observe(lib,worlds)[:,9].any()


def test_empty_wave_has_no_fabricated_long_range_shots(lib):
    rows=np.repeat(sample(),256,axis=0)
    rows[:,0]=np.repeat([12,13,14,15],64)
    worlds=sim.initialize(lib,rows,315)
    for _ in range(2*sim.HZ):
        lib.step_batch(worlds,len(rows),np.zeros(len(rows),np.int32))
    assert not sim.observe(lib,worlds)[:,9].any()
    assert not sim.results(lib,worlds,2*sim.HZ)[:,3].any()


@pytest.mark.parametrize('left,angles',[(55,[-1,1]),(28,[-2,-2/3,2/3,2])])
def test_rhino_fires_from_the_dash_then_repeats_after_six_ticks(lib,left,angles):
    from tools.launch.streamer_elites import extend
    v=np.pad(sample()[0],(0,3))
    v[0],v[13],v[16],v[19],v[23]=11,1,1,left,100
    v[24:32]=-680,0,0,0,8500,40,17,0
    boss=[1,3,8663,1,9,0,680,0,0,-1,.1,.2]
    world=sim.initialize(lib,extend({'_elite':[boss]},v)[None,:],121)
    for i in range(7):
        lib.step_batch(world,1,np.zeros(1,np.int32))
        obs=sim.observe(lib,world)[0]
        assert obs[9]*128==len(angles)*(1+(i==6))
        assert not obs[732:832].any()
        if not i:
            bullets=obs[192:352].reshape(20,8)[:len(angles),2:4]
            np.testing.assert_allclose(np.linalg.norm(bullets,axis=1),.6,atol=.0001)
            np.testing.assert_allclose(np.sort(np.arctan2(bullets[:,1],bullets[:,0])),angles,atol=.0001)


def test_monk_separates_slow_bursts_from_stationary_pillars(lib):
    from tools.launch.streamer_elites import extend
    v=np.pad(sample()[0],(0,3))
    v[0],v[13],v[16],v[23]=12,1,1,100
    v[24:32]=500,0,0,350,7400,40,18,0
    boss=[1,9,8086,0,0,0,-500,0,0,-1,.1,.2]
    rows=np.tile(extend({'_elite':[boss]},v),(4,1))
    rows[:,19]=[55,48.42,25,18.62]
    worlds=sim.initialize(lib,rows,121)
    lib.step_batch(worlds,4,np.zeros(4,np.int32))
    obs=sim.observe(lib,worlds)
    assert list(obs[:,9]*128)==[0,6,0,0]
    shots=obs[1,192:352].reshape(20,8)[:6,2:4]
    np.testing.assert_allclose(np.linalg.norm(shots,axis=1),.4,atol=.0001)
    assert not obs[:3,732:832].any()
    pillars=obs[3,732:832].reshape(10,10)
    np.testing.assert_allclose(np.linalg.norm(pillars[:,1:3]*v[1:3],axis=1),250,atol=.001)


def test_wave11_uses_the_wave_clock_and_separates_hordes(lib):
    from tools.launch.streamer_snapshot import HORDE
    rows=sim.native_rows(lib,np.repeat(sample(),4,axis=0))
    rows[:,0]=11
    rows[:,12]=[1.7,3.5,0,2.8]
    rows[:,19]=[60,60,60,50]
    rows[:,23]=100
    rows[1,HORDE]=1
    worlds=sim.initialize(lib,rows,315)
    actions=np.zeros(len(rows),np.int32)
    for _ in range(2*sim.HZ-1):
        lib.step_batch(worlds,len(rows),actions)
    assert not sim.observe(lib,worlds)[:,8:10].any()
    lib.step_batch(worlds,len(rows),actions)
    obs=sim.observe(lib,worlds)
    damage=np.rint(obs[:,388:588:10]*100)
    for i in (0,1,3):
        assert 2<=np.sum(damage[i]==18)<=3
    assert np.sum(damage[1]==10)==5
    assert np.sum(damage[3]==13) in (2,3)
    assert obs[2,8]==0 and not obs[:,9].any()


def test_wave11_shots_require_a_source_and_preserve_fly_heading(lib):
    rows=np.repeat(sample(),128,axis=0)
    rows[:,0]=11
    rows[:,13]=rows[:,16]=1
    # Local and reserve snapshots use different legacy proxy codes.
    rows[:64,24:32]=[200,0,0,345,77,14,13,0]
    rows[32:64,31]=7
    rows[64:,24:32]=[450,0,0,0,25,22,10,3]
    rows[64:,23]=240
    worlds=sim.initialize(lib,rows,501)
    actions=np.zeros(len(rows),np.int32)
    for _ in range(8):
        lib.step_batch(worlds,len(rows),actions)
    obs=sim.observe(lib,worlds)
    np.testing.assert_allclose(obs[:64,34:36],np.tile([0,.345],(64,1)))
    assert np.all(obs[:64,8:10]==1/128)
    speeds=np.rint(np.linalg.norm(obs[:,194:196],axis=1)*1000)
    assert set(speeds[:64])=={200}
    assert set(speeds[64:])=={0,600}
    rows[:,13]=rows[:,16]=0
    worlds=sim.initialize(lib,rows,501)
    for _ in range(2*sim.HZ):
        lib.step_batch(worlds,len(rows),actions)
    assert not sim.observe(lib,worlds)[:,9].any()


def test_crowded_path_channels_are_capped_like_live_inputs(lib):
    r=sample()
    r[0,13]=r[0,14]=r[0,16]=12
    r[0,24:120]=np.tile([1,1,0,0,13,16,4,0],12)
    r[0,120:180]=np.tile([1,1,200,0,17],12)
    obs=sim.observe(lib,sim.initialize(lib,r,15))
    assert (obs[0,sim.RISK:sim.RISK+18]==1).all()


def test_fast_and_full_contact_channels_agree_for_packs(lib):
    rows=np.repeat(sample(),48,axis=0)
    rows[:,0]=11
    rows[:,13]=3
    rows[:,16]=np.linspace(3,72,len(rows)).astype(int)
    rows[:,24:48]=[0,95,0,0,30,16,10,0, 0,-120,0,0,30,16,10,0,
                    340,0,-450,0,300,26,18,2]
    rows[:,23]=30
    worlds=sim.initialize(lib,rows,701)
    out=np.empty((len(rows),9),np.float32)
    for step in range(24):
        lib.contact_projection(worlds,len(rows),out)
        expected=sim.observe(lib,worlds)[:,sim.RISK+9:sim.RISK+18]
        np.testing.assert_allclose(out,expected,rtol=1e-5,atol=1e-6)
        if step==0:
            assert out[0,4]>.2
        lib.step_batch(worlds,len(rows),np.full(len(rows),step%9,np.int32))


def test_late_shot_profile_uses_only_available_training_waves():
    from tools.launch.streamer_arena import plan
    early=list(plan([1,2,9,10],272000,80))
    assert len(early)==6
    complete=list(plan(list(range(1,15)),272000,80))
    assert complete[-1][3:]==([11,12,13,14],57600,60)
    assert sum(p[4] for p in complete)==1689600
    assert all(n%(40*g)==0 for *_,n,g in complete)


def test_arrivals_use_horde_and_elapsed_time_with_a_fixed_reward_scale():
    from tools.launch.streamer_arena import arrival_rate,RATES
    assert arrival_rate(14,True,60,10)==4
    assert arrival_rate(14,True,10,10)==21
    assert arrival_rate(14,True,35,10)==pytest.approx((12.9+19.8)/2)
    assert arrival_rate(11,True,25,5)>arrival_rate(11,False,25,5)
    assert arrival_rate(14,False,10,10)==7.7 and RATES[14]==10.5
    assert arrival_rate(8,False,55,5)==1.2
    assert arrival_rate(20,False,90,5)==1.5
    assert arrival_rate(20,False,10,5)==RATES[20]
    assert arrival_rate(15,True,35,10)==pytest.approx((15.3+23.5)/2)
    assert arrival_rate(15,True,10,5)==36 and RATES[15]==8.7


@pytest.mark.parametrize('wave',[14,15])
def test_crowded_horde_tracks_the_physical_roster_beyond_the_visible_sample(lib,wave):
    from tools.launch.streamer_snapshot import HORDE,ROSTER
    rows=sim.native_rows(lib,np.repeat(sample(),4,axis=0))
    rows[:,0]=wave
    rows[:,23]=500
    rows[:,16]=[64,64,64,0]
    rows[:,ROSTER]=[115,115,900,0]
    rows[:,HORDE]=[1,0,1,1]
    rows[3,12]=48
    worlds=sim.initialize(lib,rows,2047)
    report=np.empty((4,2),np.float32)
    lib.roster_counts(worlds,4,report)
    assert list(report[:,0])==[115,64,120,0]
    assert not report[:,1].any()
    assert list(sim.observe(lib,worlds)[:,8]*128)==[64,64,64,0]
    for _ in range(6):
        lib.step_batch(worlds,4,np.zeros(4,np.int32))
    lib.roster_counts(worlds,4,report)
    assert list(report[3])==[12,12]


@pytest.mark.parametrize('wave',[14,15])
def test_crowded_horde_uses_paid_pickup_effects_and_only_the_previous_bag(lib,wave):
    from tools.launch.streamer_snapshot import BAG,HORDE,PICKUP,ROSTER,pack,pickup_at_exit
    item=dict(effects=[dict(key='instant_gold_attracting',value=25),
                      dict(key='pickup_range',value=30)])
    event=dict(phase='shop',selected_role='next_wave',wave=dict(number=wave-1),
               build=dict(items=[item]))
    assert pickup_at_exit([event])=={wave:(25,30)}
    values=np.pad(sample()[0],(0,3))
    row=dict(weapons=[],nearby=[],nearby_materials=[],_bag=2,roster_count=114,pending_removal=3)
    snap=pack(row,values)
    assert list(snap[[ROSTER,BAG]])==[111,2]
    rows=sim.native_rows(lib,np.repeat(sample(),3,axis=0))
    rows[:,0]=wave
    rows[:,HORDE]=[1,1,0]
    rows[:,PICKUP+1]=[0,30,30]
    rows[:,15]=1
    rows[:,180:183]=[190,0,2]
    assert list(sim.results(lib,sim.initialize(lib,rows,33),1)[:,7])==[0,0,0]
    assert [play(lib,r[None,:],[4])[7] for r in rows]==[0,2,2]
    rows=sim.native_rows(lib,np.repeat(sample(),128,axis=0))
    rows[:,0]=wave
    rows[:,HORDE]=1
    rows[:,PICKUP]=100
    rows[:,13]=rows[:,16]=1
    rows[:,24:32]=[320,0,0,0,1,16,13,0]
    def wallet():
        worlds=sim.initialize(lib,rows,32)
        lib.step_batch(worlds,len(rows),np.zeros(len(rows),np.int32))
        return sim.results(lib,worlds,1)[:,7]
    normal=wallet()
    assert set(normal)=={0,1}
    rows[:,BAG]=1
    np.testing.assert_array_equal(wallet(),normal*2)


def test_crowded_snapshot_preserves_visible_positions_and_estimates_only_missing_ranks(lib):
    from tools.launch.streamer_snapshot import HORDE,ROSTER
    rows=sim.native_rows(lib,np.repeat(sample(),2,axis=0))
    rows[:,0]=14
    rows[:,HORDE]=[1,0]
    rows[:,13]=12
    rows[:,16]=64
    rows[:,ROSTER]=105
    rows[:,24:120]=np.tile([200,0,-240,0,84,21,20,0],12)
    obs=sim.observe(lib,sim.initialize(lib,rows,55))
    offsets=obs[:,32:192].reshape(2,20,8)[:,:,:2]*rows[:,None,1:3]
    radii=np.linalg.norm(offsets,axis=2)
    np.testing.assert_allclose(radii[:,:12],200,atol=.001)
    np.testing.assert_allclose(radii[0,12:],200*np.sqrt(np.arange(13,21)/12),atol=.001)
    assert np.all(radii[1,12:]>500)


def test_full_damage_ricochet_uses_weapon_range_and_piercing_still_decays(lib):
    from tools.launch.streamer_snapshot import EFFECTS
    r=sim.native_rows(lib,sample())
    r[0,13]=r[0,16]=3
    r[0,24:48]=[100,0,0,0,14,16,4,0, 390,0,0,0,14,16,4,0, 535,0,0,0,13,16,4,0]
    r[0,EFFECTS+1]=1
    assert play(lib,r,[4])[6]==2
    r[0,44]=11
    assert play(lib,r,[4])[6]==3
    r[0,22]=280
    assert play(lib,r,[4])[6]==1


def test_archived_horde_replay_recovers_pre_calendar_rate():
    from tools.launch.streamer_replay import reference_rows
    from tools.launch.streamer_snapshot import HORDE,WIDTH
    rows=np.zeros((3,WIDTH),np.float32)
    rows[:,0]=[15,15,14]
    rows[:,12]=[36,9.2,21]
    rows[:,HORDE]=[1,0,1]
    old=reference_rows(SimpleNamespace(input_width=1087),rows,'game')
    np.testing.assert_allclose(old[:,12],[8.7,9.2,21])
    assert reference_rows(SimpleNamespace(input_width=WIDTH),rows,'game')[0,12]==36


def test_tiers_enter_at_the_next_wave_only(lib):
    from tools.launch.streamer_arena import tiers_at_exit
    guns=[dict(base_id='weapon_slingshot',tier=i) for i in (1,3)]
    row=dict(phase='shop',actions=[dict(role='buy'),dict(role='next_wave')],selected_index=0,
             wave=dict(number=9),build=dict(weapons=guns))
    assert tiers_at_exit([row])=={}
    assert tiers_at_exit([dict(row,selected_index=1)])=={10:3}
    r=np.pad(sample(),((0,0),(0,2)))
    r[0,13]=r[0,16]=3
    r[0,24:48]=np.tile([160,0,0,0,4,16,4,0],3)
    assert play(lib,r,[0])[6]==2
    r[0,-1]=3
    assert play(lib,r,[0])[6]==3


def test_shop_selection_requires_both_comparisons():
    from tools.launch.streamer_shop import accepted
    ok=dict(validation=dict(delta=.0094))
    assert accepted(ok)
    assert accepted(dict(**ok,paired=dict(delta=0.)))
    assert accepted(dict(**ok,paired=dict(delta=np.float64(-.00006)))) is False
    assert not accepted(dict(validation=dict(delta=-.0001),paired=dict(delta=.002)))


def test_only_new_unused_contenders_from_previous_window(tmp_path):
    from tools.launch.streamer_arena import previous_contenders
    def record(name,score,survival,root=tmp_path):
        return dict(checkpoint=dict(weights=name,path=str(root/name/'offline.zip')),
                    results=dict(all=dict(utility=score),late=dict(survival=survival)))
    entries=[record('current',3,1),record('first',2,.7),record('second',1,.8),
             record('expired',5,1,tmp_path.parent)]
    source=entries[0]['checkpoint']
    atomic_json(tmp_path/'comparison.json',dict(rankings=entries))
    assert previous_contenders(tmp_path,source)==[x['checkpoint'] for x in entries[1:3]]
    entries[1]['results']['late']=None
    entries[2]['results']['late']=None
    atomic_json(tmp_path/'comparison.json',dict(rankings=entries))
    assert previous_contenders(tmp_path,source)==[entries[1]['checkpoint']]


def test_check_keeps_latest_game_and_a_separate_late_sample(monkeypatch):
    from tools.launch import streamer_arena as arena
    assert arena.select_pressure_game([('a',14),('b',10)]) is None
    assert arena.select_pressure_game([('a',14),('b',14),('c',13)])=='b'
    assert arena.select_pressure_game([('a',20),('b',18),('c',13)])=='b'
    assert arena.select_pressure_game([('a',20),('b',18),('c',20)])=='c'
    latest=np.ones((500,4))
    late=np.full((200,4),14.)
    late[:20,0]=5
    monkeypatch.setattr(arena,'collect',lambda names,t:(late,))
    rows,n=arena.comparison_rows(latest,'b')
    assert n==168 and len(rows)==240
    assert (rows[:n]==1).all() and (rows[n:]==14).all()
    rows,n=arena.comparison_rows(latest[:70],'b')
    assert n==70 and len(rows)==100


def test_compact_candidate_requires_exact_base_and_update(tmp_path,monkeypatch):
    import copy
    import torch
    from tools.launch import bull_cycle,streamer_arena
    from v4.practice.runtime import weights
    policy=torch.nn.Module()
    policy.action_net=torch.nn.Linear(sim.OBS+9,9)
    policy.optimizer=SimpleNamespace(state={})
    original=SimpleNamespace(policy=policy)
    base=tmp_path/'model.zip'
    base.write_bytes(b'original')
    monkeypatch.setattr(bull_cycle,'load_temporal_checkpoint',lambda *a,**kw:copy.deepcopy(original))
    source=dict(path=str(base),sha256=digest(base),weights=weights(original))
    model=copy.deepcopy(original)
    item=streamer_arena.save_candidate(tmp_path,source,model,np.ones((9,32)),sim.STREAMER_COLS)
    assert weights(streamer_arena.load_candidate(item))==weights(model)!=weights(original)
    base.write_bytes(b'changed')
    with pytest.raises(ValueError,match='Checkpoint changed'):
        streamer_arena.load_candidate(item)
    base.write_bytes(b'original')
    (tmp_path/'head.npz').write_bytes(b'changed')
    with pytest.raises(ValueError,match='Checkpoint changed'):
        streamer_arena.load_candidate(item)


def test_utility_weights_and_shape():
    row=np.zeros(11)
    row[[1,6,7,8]]=[1,15,15,10]
    assert utility(row,1,10,(1,1,.5))==pytest.approx(.5+.4)
    assert projection().shape[1:]==(9,32)


def test_opening_earnings_and_kills_outrank_health_and_duration():
    from tools.launch.streamer_arena import plan
    a=np.zeros(11)
    a[[1,2,6,7,8,10]]=[1,30,10,12,10,30]
    b=a.copy()
    b[[1,2,3,5,8]]=[0,0,30,5,3]
    for reward,edge,shot,waves,*_ in plan(list(range(1,21)),3200,80):
        for wave in set(waves)&{1,9,11,14}:
            scores=utility(np.stack((a,b)),wave,10,reward,edge_cost=edge,shot_cost=shot)
            assert scores[0]==scores[1]
            for index in (6,7):
                c=b.copy()
                c[index]+=1
                assert utility(c,wave,10,reward)>scores[0]
    assert utility(a,20,10)>utility(b,20,10)
    extra=a.copy()
    extra[7]+=100
    assert utility(extra,20,10)==utility(a,20,10)
    assert utility(extra,14,10)>utility(a,14,10)


def test_rollout_workers_reproduce_same_seed_and_starts(lib,tmp_path):
    from tools.launch.bull_cycle import train_one
    rows=sim.native_rows(lib,sample())
    def run(workers,partitions=1):
        out=tmp_path/f'{workers}-{partitions}'
        out.mkdir()
        return train_one(lib,None,rows,out,42,160,2,reward=(.7,1,.8),wave_ids=[4],
                         objective=utility,teacher=(np.zeros((9,32)),{}),workers=workers,save=False,
                         partitions=partitions)
    a,b=run(1),run(4)
    assert a['unique']==b['unique']==160
    assert a['theta']==b['theta']
    assert a['simulated_seconds']==b['simulated_seconds']
    split=run(4,2)
    assert split['unique']==a['unique']
    np.testing.assert_allclose(split['theta'],a['theta'],atol=1e-12)


def test_parallel_profile_offsets_cover_ten_million_distinct_cells():
    from tools.launch.streamer_arena import plan,cell_seed
    profiles=list(plan(list(range(1,21)),1_600_000,80,(400000,80)))
    seen=np.zeros(1<<24,bool)
    total=0
    for *_,count,generations in profiles:
        assert count%(40*generations)==0
        seed=cell_seed(44721,total)
        ids=np.arange(count,dtype=np.uint32)
        indices=(ids*np.uint32(0x9e3779b9)+np.uint32(seed))&0xffffff
        seen[indices]=True
        total+=count
    assert np.count_nonzero(seen)==total==10_000_000


def test_greedy_shop_uses_power_and_cash_before_final_six_shops():
    from tools.launch.streamer_shop import targets
    def value(w,**changes):
        from v4.streamer_shop import BURST_FEATURES
        b=SimpleNamespace(wave=w,weapons=[1]*6)
        x=[changes.get(key,0.) for key in BURST_FEATURES]
        return targets(x,b,np.random.default_rng(15),4096,{w+1:.8})
    assert value(13,durability=.5,burst_survival=.7)==pytest.approx(0.)
    assert value(13,firepower=.1)>0
    assert value(13,harvest=.1)>0
    assert value(13,cost=.1)<0
    assert value(19,durability=.5,burst_survival=.7)>0


def test_forked_work_returns_in_submission_order_and_propagates_errors():
    from tools.launch.streamer_parallel import parallel
    table=[9,1,8,2]
    assert list(parallel(lambda i:table[i],range(4),2))==table
    with pytest.raises(IndexError):
        list(parallel(lambda i:table[i],range(5),2))
    assert list(parallel(lambda i:i**2,[4,2],2))==[16,4]


def test_held_reserve_and_rejected_cards():
    b=SimpleNamespace(weapons=['weapon_slingshot_1'],stats=Counter(),hp=16,wave=4,character=CHAR)
    c=dict(id='item_lens',effects=[dict(key='stat_ranged_damage',value=1)],price=24,affordable=True)
    assert features(b,c,100)[7]>0
    weights=[1.]*len(FEATURES)
    assert score(weights,b,c,100,0)==0
    assert score(weights,b,dict(c,affordable=False),100,4)==4
    assert score(weights,b,dict(c,id='weapon_slingshot_1'),100,133)==133
    b.character='character_bull'
    assert score(weights,b,c,100,5)==5


def test_freeze_rejects_mutation(tmp_path):
    folder=tmp_path/'models/arena/streamer'
    folder.mkdir(parents=True)
    p=folder/'shop.json'
    data=dict(character=CHAR,schema=1,features=list(FEATURES),weights=[0.]*len(FEATURES),
              validation=dict(delta=.01))
    atomic_json(p,data)
    atomic_json(folder/'shop-active.json',dict(path=str(p),sha256=digest(p)))
    freeze(tmp_path,tmp_path)
    assert digest(p)==digest(tmp_path/'shop-frozen.json')
    p.write_text('{}')
    with pytest.raises(ValueError):
        freeze(tmp_path,tmp_path)
    with pytest.raises(ValueError):
        validate(dict(data,weights=[float('nan')]*len(FEATURES)))


def test_reserve_changes_with_actual_payments():
    from tools.launch.streamer_budget import value
    sparse=[dict(matches=0,seconds=45)]
    frequent=[dict(matches=12,seconds=45)]
    assert value(50,sparse)>value(834,sparse)
    assert value(834,frequent)>value(50,frequent)


def test_end_control_requires_verified_last_clear_in_same_broadcast():
    from tools.launch.streamer_end import CHAR,ORIGIN,ROOM,START,cleared,same_stream
    ok=dict(session='last',origin=ORIGIN,character=CHAR,danger=5,wave=20,result='victory',
            updates=0,five_star=[CHAR]+list(range(49)),total=50)
    assert cleared(ok,'last')
    for change in (dict(wave=19),dict(result='death'),dict(updates=1),dict(character='character_bull'),
                   dict(five_star=list(range(49))),dict(danger=4),dict(session='stale')):
        assert not cleared(dict(ok,**change),'last')
    room=dict(room_id=ROOM,live_time=START,live_status=1)
    assert same_stream(room)
    assert not same_stream(dict(room,live_time='2026-12-29T01:00:00'))
    assert not same_stream(dict(room,live_status=0))


def test_identify_only_matched_live_end_buttons():
    from tools.launch.streamer_dialog import target,matching
    buttons=[('取消',124,154),('确认',254,153)]
    top=('确定要结束本次直播吗？',200,61)
    assert target([top,*buttons],400,220)==(254,153)
    for title in ('确认取消关播？','开始直播','结束直播后退出软件','是否预约关播','验证身份'):
        assert target([(title,200,61),*buttons],400,220) is None
    for footer in (buttons[:1],buttons[1:],buttons+[('确认',330,152)],[('确定',169,152),('取消',197,154)]):
        assert target([top,*footer],400,220) is None
    assert matching(('first',102,199),('first',104,200))
    assert not matching(('first',102,199),('second',102,199))
    assert not matching(('first',102,199),('first',171,200))
    assert not matching(('first',102,199),None)


def test_dialog_requires_fresh_verified_session_and_same_publisher(tmp_path,monkeypatch):
    from tools.launch import streamer_dialog as dialog,streamer_end as end
    monkeypatch.setattr(end,'RUNS',tmp_path)
    monkeypatch.setattr(end,'ARENA',tmp_path)
    monkeypatch.setattr(end,'active',lambda _:False)
    monkeypatch.setattr(end,'display_env',lambda:{})
    monkeypatch.setattr(end,'verify',lambda name: name=='win' or pytest.fail('wrong match'))
    clicks=[]
    monkeypatch.setattr(end.sp,'run',lambda argv,**kwargs:clicks.append(argv[-1]))
    (tmp_path/'current').write_text('win')
    atomic_json(tmp_path/'end-request.json',dict(session='win',requested=end.time.time()))
    monkeypatch.setattr(dialog,'read_button',lambda root,scale: ('first',345,123))
    monkeypatch.setattr(dialog,'focused',lambda env: 'second')
    monkeypatch.setattr(end,'room',lambda:dict(room_id=end.ROOM,live_status=1,live_time=end.START))
    assert not end.confirm_dialog('old')
    assert not end.confirm_dialog('win')
    monkeypatch.setattr(dialog,'focused',lambda env: 'first')
    with monkeypatch.context() as p:
        p.setattr(end,'room',lambda:dict(room_id=end.ROOM,live_status=1,live_time='another'))
        assert not end.confirm_dialog('win')
    assert clicks==[]
    assert end.confirm_dialog('win')
    with pytest.raises(FileExistsError):
        end.confirm_dialog('win')
    assert clicks==['345,123']


def test_later_wave_rows_are_finite_under_pressure(lib):
    from tools.launch.streamer_arena import RATES
    rows=np.repeat(sample(),11,axis=0)
    rows[:,0]=np.arange(10,21)
    rows[:,12]=[RATES[w] for w in rows[:,0]]
    rows[:,16]=55
    worlds=sim.initialize(lib,rows,812,True)
    # Turn every third of a second. Pushing continuously into a wall
    # eventually has zero displacement and earns stationary income.
    for step in range(120):
        a=(4,2,3,1)[(step//8)%4]
        lib.step_batch(worlds,len(rows),np.full(len(rows),a,dtype=np.int32))
    values=sim.results(lib,worlds,120)
    assert np.all(np.isfinite(values))
    assert np.all((values[:,1]==0)|(values[:,1]==1))
    assert np.all(values[:,9]==0)


def test_shop_does_not_learn_ban_button_as_a_second_purchase(tmp_path,monkeypatch):
    from tools.launch import streamer_shop
    import json
    monkeypatch.setattr(streamer_shop,'RUNS',tmp_path)
    folder=tmp_path/'check/match-001'
    folder.mkdir(parents=True)
    card=dict(id='item_lens',price=15,affordable=True,effects=[dict(key='stat_ranged_damage',value=1)])
    actions=[dict(role='buy',name=btn,choice=card,enabled=True) for btn in ('BuyButton','BanButton')]
    row=dict(phase='shop',wave=dict(number=6),counters=dict(materials=200),actions=actions,selected_index=0,
             build=dict(character_id=CHAR,native_stats=True,items=[],weapons=[dict(id='weapon_slingshot_1')]*6))
    (folder/'shop.jsonl').write_text(json.dumps(row)+'\n')
    monkeypatch.setattr(streamer_shop.D5Menu,'rate_trade',lambda *a:9.)
    screens=list(streamer_shop.screens('check'))
    assert len(screens)==1 and screens[0][2]==[(card,9.)]


def test_wall_fraction_is_measured_and_only_enters_weighted_objective(lib):
    r=sample()
    r[0,3]=26
    stats=play(lib,r,[0]*24)
    assert stats[0]==1.
    assert utility(stats,4,1)-utility(stats,4,1,edge_cost=.6)==pytest.approx(.30)
    r[0,3]=800
    assert play(lib,r,[0]*24)[0]==0.


def test_short_game_keeps_most_recent_usable_reserve_check(tmp_path,monkeypatch):
    from tools.launch import streamer_budget as budget
    rows=[dict(wave=6,matches=0,seconds=42)]
    monkeypatch.setattr(budget,'payments',lambda s: [] if s.name=='short' else rows)
    result=budget.fit_budget(tmp_path,['a','b','short'])
    assert result['cap']==50 and result['held_out']=='b'
    assert budget.fit_budget(tmp_path,['a','short'])['cap']==834


def test_early_interest_does_not_lock_late_spending(tmp_path,monkeypatch):
    from tools.launch import streamer_budget as budget
    rows=[dict(wave=6,matches=36,seconds=45),dict(wave=10,matches=0,seconds=60)]
    monkeypatch.setattr(budget,'payments',lambda s:rows)
    d=budget.fit_budget(tmp_path,['a','b'])
    assert d['cap']==50 and d['first_wave']==9 and d['test']==rows[1:]


def test_sling_recovery_accounts_for_number_of_weapons_and_wounded_time():
    from v4.streamer_shop import RECOVERY_FEATURES
    build=SimpleNamespace(weapons=['weapon_slingshot_1']*6,stats=Counter(attack_speed=35),
                          hp=36,wave=9,character=CHAR)
    card=dict(id='upgrade_lifesteal_3',effects=[dict(key='stat_lifesteal',value=3)])
    x=features(build,card,None)
    assert len(x)==len(RECOVERY_FEATURES)
    assert x[-1]>.20
    build.stats['lifesteal']=9
    assert 0<features(build,card,None)[-1]<x[-1]
    build.weapons=build.weapons[:1]
    assert features(build,card,None)[-1]<x[-1]/4
    assert len(features(build,card,None,recovery=False))==len(FEATURES)


def test_armour_improves_three_contact_margin():
    b=SimpleNamespace(weapons=['weapon_slingshot_2']*6,stats=Counter(armor=4),
                      hp=39,wave=13,character=CHAR)
    c=dict(id='item_metal_plate',price=85,affordable=True,
           effects=[dict(key='stat_armor',value=2),dict(key='stat_percent_damage',value=-3)])
    assert features(b,c,151,burst=True)[-1]>0
    b.hp=110
    assert features(b,c,151,burst=True)[-1]==0


def test_guide_calibration_applies_only_to_upgrades():
    from v4.streamer_shop import BURST_FEATURES,TradeWeights
    build=SimpleNamespace(weapons=['weapon_slingshot_1']*5,stats=Counter(attack_speed=15),
                          hp=24,wave=7,character=CHAR)
    c=dict(id='upgrade_armor_1',effects=[dict(key='stat_armor',value=1)])
    weights=TradeWeights([0.]*len(BURST_FEATURES),.1,1.8)
    assert score(weights,build,c,None,10)==pytest.approx(1.8)
    assert score(weights,build,dict(c,id='item_helmet',price=35,affordable=True),90,10)==4
    with pytest.raises(ValueError):
        TradeWeights([0.],guide=float('nan'))


def test_projected_recovery_changes_only_early_upsides_on_upgrades():
    from tools.launch.streamer_shop import upgrade_trials
    from v4.streamer_shop import BURST_FEATURES,TradeWeights,later_build
    b=SimpleNamespace(weapons=['weapon_slingshot_1']*3,stats=Counter(attack_speed=10),
                      hp=23,wave=4,character=CHAR)
    c=dict(id='upgrade_lifesteal_1',effects=[dict(key='stat_lifesteal',value=1)])
    weights=[0.]*len(BURST_FEATURES)
    weights[-2]=.35
    plain=TradeWeights(weights)
    price=TradeWeights(weights,later=.5)
    x,delta,vals=upgrade_trials(b,[(c,1)],{5:.3,11:1.2},80,128)
    assert delta[0]>0 and np.isfinite(vals).all()
    assert score(price,b,c,None,1)-score(plain,b,c,None,1)==pytest.approx(17.5*delta[0])
    future=later_build(b)
    assert future.wave==10 and len(future.weapons)==6 and len(b.weapons)==3
    assert later_build(future) is future
    item=dict(c,id='item_plant',affordable=True,price=30)
    assert score(plain,b,item,90,1)==score(price,b,item,90,1)
    with pytest.raises(ValueError):
        TradeWeights(weights,later=1.01)


def test_price_structure_armor_once_without_changing_the_offer():
    from v4.streamer_shop import value_structure,TradeWeights
    turret=dict(id='item_turret',price=60,effects=[dict(text_key='effect_turret',value=1)])
    priced=value_structure(turret)
    assert value_structure(priced) is priced
    assert priced['effects'][-1]==dict(key='stat_armor',value=2)
    assert turret['effects']==[dict(text_key='effect_turret',value=1)]
    for name in ('item_improved_tools','item_turret_fake','item_garden'):
        other=dict(turret,id=name)
        assert value_structure(other) is other
    with pytest.raises(ValueError):
        TradeWeights([0],reserve=999)


def test_joint_cash_cannot_create_gold_or_forget_an_unpaid_bill():
    from tools.launch.streamer_income import settle
    cap=np.array([50,100,210])
    money,owed=settle(60,100,100,60,True,cap,0)
    np.testing.assert_array_equal(money,[60,100,160])
    np.testing.assert_array_equal(owed,[0,40,100])
    money,owed=settle(money,0,100,50,False,cap,owed)
    np.testing.assert_array_equal(money,[0,0,0])
    np.testing.assert_array_equal(owed,[40,40,40])


def test_joint_holdout_uses_score_without_a_survival_veto():
    from tools.launch.streamer_income import choose
    base=dict(survival=.9,score=.5,materials=400.)
    assert choose([base,dict(base,score=.6,survival=.89),dict(base,score=.7,materials=399)])==2
    assert choose([base,dict(base,score=.6,survival=.89)])==1
    assert choose([base,dict(base,survival=1.)])==0
    assert choose([base,dict(base,score=.51,materials=402)])==1


def test_linked_profiles_get_identical_starting_conditions_and_rng(lib,monkeypatch):
    from tools.launch import streamer_income as money
    rows=np.repeat(sample(),3,axis=0)
    monkeypatch.setattr(sim,'policy_eval',lambda model,obs:np.zeros((len(obs),9)))
    values=money.episode(lib,None,rows,[money.FIRST,money.FIRST],8,96,np.ones((2,3))*50,np.zeros((2,3)))
    np.testing.assert_array_equal(values[0],values[1])


def test_grouped_indicator_fit_changes_only_existing_position_inputs():
    import torch
    from tools.launch.streamer_income import add_warning_fit
    from tools.launch.streamer_warnings import DIRECTIONS
    layer=torch.nn.Linear(sim.OBS+9,9)
    old=layer.weight.detach().clone()
    params=[-300.,50.,50.,50.]
    add_warning_fit(SimpleNamespace(policy=SimpleNamespace(action_net=layer)),params)
    diff=layer.weight.detach()-old
    for j,value in enumerate(params):
        start=9+733+10*j
        np.testing.assert_allclose(diff[:,start:start+2],value*DIRECTIONS,atol=1.e-5)
        diff[:,start:start+2]=0.
    assert torch.count_nonzero(diff)==0


def test_grouped_fit_gives_each_observed_attack_type_equal_weight(monkeypatch):
    from tools.launch import streamer_warnings as warning
    magic=dict(shape='circle',id='x/pillar_projectile.tscn',duration=.14,radius=23)
    monkeypatch.setattr(warning,'examples',lambda _: [(None,[magic])]*10+[(None,[dict(slash_frames=[]) ]*4)])
    def samples(lib,model,training,grid,seed):
        scores=np.zeros((len(grid),len(training),5))
        scores[0,1:,0]=.8
        scores[1,:,0]=.6
        return scores
    monkeypatch.setattr(warning,'sweep_rewards',samples)
    result=warning.fit_grouped(None,None,['completed'])
    assert result['best']==1 and result['pillars']==10 and result['slashes']==1
    assert result['means'][0][0]==pytest.approx(.4)


def test_separate_weapon_timers_and_simultaneous_hits(lib):
    from tools.launch.streamer_snapshot import pack,tiers
    r=np.pad(sample()[0],(0,3))
    r[13]=r[16]=1
    r[24:32]=[120,0,0,0,25,16,4,0]
    gun=dict(damage=14,crit_chance=0,cooldown_duration=39,cooldown_remaining=0)
    row=dict(weapons=[gun,gun.copy()],stats=dict(attack_speed=40),nearby=[],nearby_materials=[])
    shot=pack(row,r)
    tiers(shot,[1,3])
    assert shot[193]==2 and list(shot[[303,307]])==[1,3]
    assert play(lib,shot[None,:],[4])[6]==1
    row['weapons'][1]['cooldown_remaining']=20
    shot=pack(row,r)
    assert play(lib,shot[None,:],[4])[6]==0
    assert play(lib,shot[None,:],[4]*8)[6]==1


def test_snapshot_restores_distant_enemies_and_extra_materials_once(lib):
    from tools.launch.streamer_snapshot import pack,RESERVE
    r=np.pad(sample()[0],(0,3))
    r[16]=2
    r[13]=1
    r[24:32]=[350,0,0,0,250,40,4,4]
    r[23]=24
    row=dict(nearby=[dict(runtime_id='boss')],weapons=[],nearby_materials=[],
             material_field=[[i,0,2] for i in range(8)],
             reserve=[['boss','croc',350,0,0,0,250,40,4],
                      ['second','baby_alien',690,0,-240,0,21,16,4]])
    shot=pack(row,r)
    assert list(shot[RESERVE:RESERVE+2])==[1,4]
    assert play(lib,shot[None,:],[0])[7]==16
    obs=sim.observe(lib,sim.initialize(lib,shot[None,:],6))[0]
    np.testing.assert_allclose(obs[[32,40,48]],np.array([350,690,0])/2048)


def test_replay_reports_absolute_errors_after_seed_average():
    from tools.launch.streamer_replay import compare
    rows=np.zeros((3,299))
    rows[:,0]=11
    rows[0,195]=1
    actual=np.array([[0,0,4,4],[4,0,2,2],[np.nan]*4])
    old=np.array([[4,0,2,2],[0,0,4,4],[0]*4])
    data=compare(rows,actual,old,actual)
    assert data['all']['n']==2 and data['elite']['n']==1
    assert data['all']['before']['mae']==[4,0,2,2]
    assert data['all']['after']['mae']==[0]*4
    assert data['damaged']['n']==data['unhurt']['n']==1
    assert data['damaged']['before']['mean'][0]==0
    assert data['unhurt']['before']['mean'][0]==4
    assert data['damaged']['real'][0]==4 and data['unhurt']['real'][0]==0
    assert 'damaged' not in compare(rows[:1],actual[:1],None,old[:1])
    assert 'unhurt' not in compare(rows[1:],actual[1:],None,old[1:])


def test_all_pillars_collide_even_beyond_actor_warning_capacity(lib):
    from tools.launch.streamer_snapshot import pack
    r=np.pad(sample()[0],(0,3))
    r[0]=20
    # Only the distant, final pillar moves into the player. The actor can
    # see ten slots at a time, but the physics must advance every shape.
    shapes=[[90,0,0,0,0,.17,.14,23]]*29+[[120,0,-720,0,0,.16,.14,23]]
    row=dict(weapons=[],nearby=[],nearby_materials=[],attack_shapes=shapes)
    full=pack(row,r)
    obs=sim.observe(lib,sim.initialize(lib,full[None,:],6))[0]
    np.testing.assert_allclose(obs[733:832:10],90/2048)
    assert play(lib,full[None,:],[0]*5)[5]==1
    row['attack_shapes']=shapes[:-1]
    assert play(lib,pack(row,r)[None,:],[0]*5)[5]==0


def test_terminal_replay_stops_at_death_and_uses_only_previous_hits(lib,tmp_path,monkeypatch):
    from tools.launch import streamer_replay as sr
    monkeypatch.setattr(sr,'RUNS',tmp_path)
    m=tmp_path/'held'/'match-001'
    m.mkdir(parents=True)
    (m/'damage.jsonl').write_text(
        '{"wave":4,"after_left":21,"lost":4,"health":25}\n'
        '{"wave":4,"after_left":19.5,"lost":25,"health":0}\n')
    r=sample()
    r[0,13]=r[0,16]=1
    r[0,24:32]=(2,0,0,0,100,16,25,0)
    r[0,23]=24
    result=sr.terminal(lib,r,np.zeros((120,1),np.int32),'held',[1,2])
    assert result['ticks']==12 and result['deaths']==2
    assert result['real_loss']==result['simulated_loss']==25


@pytest.mark.parametrize('left,hp',[(35,10000),(49.5,8500)])
def test_colossus_ring_translates_along_cast_direction(lib,left,hp):
    from tools.launch.streamer_elites import extend
    r=np.pad(sample()[0],(0,3))
    r[0]=15
    r[13]=r[16]=1
    r[19]=left
    r[23]=80
    r[24:32]=[-800,0,300,0,hp,48,31,0]
    meta=[1,7,14701,0,0,0,800,0,0,-1,.12,.34]
    world=sim.initialize(lib,extend({'_elite':[meta]},r)[None,:],73)
    for tick in range(1,15):
        lib.step_batch(world,1,np.zeros(1,np.int32))
        if tick<10:
            continue
        visible=sim.observe(lib,world)[0,732:832].reshape(10,10)
        positions=visible[:,1:3]*r[1:3]
        # Velocity is 300 world units/s toward the cast point on the right.
        center=[(tick-9)*300/sim.HZ,0]
        np.testing.assert_allclose(np.linalg.norm(positions-center,axis=1),200,atol=.001)


def test_pursuers_accelerate_and_motion_probe_disables_every_gun(lib):
    from tools.launch.streamer_campaign import Build,opening
    from tools.launch.streamer_pursuit import predict
    rows=[]
    for speed in (150,240):
        r,_=opening(Build(),11)
        r[13]=r[16]=1
        r[24:32]=350,0,-speed,0,1,26,18,2
        rows.append((r,np.tile(r[3:5],(24,1)),0))
    xy,route,_=predict(lib,rows)
    # Semi-implicit integration uses 45/24 additional speed at the first tick.
    np.testing.assert_allclose(xy[:,-1,0]-route[:,-1,0],
                               350-np.array([150,240])-45*25/48,atol=.01)


def test_campaign_checkout_cannot_spend_future_income_or_take_an_unseen_offer():
    from tools.launch.streamer_campaign import Build,Order
    weapon=Order('shop','buy',17,'weapon_slingshot_1',{'max_hp':3},1)
    upgrade=Order('upgrade','upgrade_choice',0,'upgrade_ranged_damage_1',{'ranged_damage':1})
    structure=Order('shop','buy',26,'item_turret',{})
    b=Build()
    b.checkout([weapon,upgrade,structure])
    assert b.cash==13 and b.paid==17 and b.skipped==1
    assert b.weapons==[1,1] and b.stats==Counter(max_hp=14,ranged_damage=1)
    b.checkout([Order('shop','reroll',15,'',{}),Order('shop','buy',5,'item_lens',{'range':-5})])
    assert b.cash==13 and b.stats['range']==0 and b.skipped==3
    b.cash+=100
    b.checkout([structure])
    assert b.stats['armor']==2 and b.cash==87
    b.checkout([weapon]*5)
    assert b.weapons==[1,1,1,1,1,2] and b.stats['max_hp']==26 and b.cash==2
    assert not b.add_weapon(4)


def test_campaign_bag_conserves_value_and_wave20_stops_after_last_boss(lib):
    from tools.launch.streamer_campaign import Build,opening,encounter
    row,opt=opening(Build(bank=12),20)
    row[300]=100
    row[302]=0
    row[22]=800
    enemies=encounter(row,{'invoker':(1,200),'predator':(1,200)},np.random.default_rng(32))
    world=sim.initialize(lib,row[None,:],270)
    lib.campaign_start(world,1,np.array([opt],np.float32))
    lib.campaign_encounter(world,1,sim.initialize(lib,enemies[None,:],270))
    d=np.empty((1,4),np.float32)
    lib.campaign_result(world,1,d)
    assert list(d[0])==[12,2,2,0]
    for _ in range(48):
        lib.step_batch(world,1,np.zeros(1,np.int32))
    lib.campaign_result(world,1,d)
    r=sim.results(lib,world,48)[0]
    assert list(d[0,1:])==[0,0,1]
    assert 12<=d[0,0]+r[7]<=14
    assert r[6]==2 and r[8]==pytest.approx(1/24) and r[9]==0


def test_campaign_does_not_resurrect_dead_runs_during_standalone_tests(monkeypatch):
    from tools.launch import streamer_campaign as c
    def battle(lib,model,builds,route,wave,seed,active):
        assert list(active)==[wave==1,True,True]
        assert builds[1].cash==30+2*(wave-1)
        assert builds[2].cash==300
        v=np.zeros((3,12))
        v[1,1]=1
        v[:,7]=2
        return v,np.zeros((3,4))
    monkeypatch.setattr(c,'battle',battle)
    report=c.run(None,None,c.Route('s',{},{},()),17,2,
                 starts={w:c.Build(cash=300) for w in range(1,21)},checks=1)
    assert report['cleared']==[0,20] and report['victories']==1 and report['mean']==10
    assert len(report['history'])==len(report['isolated'])==20
    assert report['isolated'][-1]['cleared']==0
    assert report['history'][1]['entered']==1
    assert 'spent' not in report['history'][-1]['events'][0]
    assert sum(c.duration(w) for w in range(1,21))==1050


def test_last_wave_pair_keeps_build_and_seeds_and_uses_no_live_actions(monkeypatch,tmp_path):
    import json
    from tools.launch import streamer_campaign as c
    monkeypatch.setattr(c,'RUNS',tmp_path)
    match=tmp_path/'session/match-001'
    match.mkdir(parents=True)
    game=dict(character='character_streamer',wave=15,danger=5,result='death')
    atomic_json(match.parent/'verified-game.json',game)
    (tmp_path/'continuous.so').write_bytes(b'fixture')
    item=dict(id='item_baby_gecko',effects=[dict(key='instant_gold_attracting',value=25)])
    build=dict(stats=dict(stat_armor=0),items=[item],weapons=[dict(base_id='weapon_slingshot',tier=1)])
    data=dict(shop=dict(wave=dict(number=14),selected_role='next_wave',build=build),
              encounters=dict(wave=14,bag_after_wave=20,elite_waves=[11,17],hordes=[15]),
              combat=dict(wave=15,left=59.8,max_hp=45,stats=dict(armor=8),wallet=126))
    for key,row in data.items():
        (match/(key+'.jsonl')).write_text(json.dumps(row)+'\n')
    calls=[]
    monkeypatch.setattr(c,'load_candidate',lambda actor:actor['weights'])
    def battle(lib,model,builds,route,wave,seed,active):
        assert (wave,seed,route.hordes)==(15,17,(15,))
        assert active.all() and len(builds)==len(active)==3
        b=builds[0]
        assert (b.cash,b.bank,b.weapons,b.stats['instant_gold_attracting'])==(126,20,[2],25)
        calls.append(model)
        v=np.zeros((3,12))
        v[:,1]=[1,0,0] if model=='prior' else [0,1,1]
        return v,np.zeros((3,4))
    monkeypatch.setattr(c,'battle',battle)
    prior=dict(weights='prior')
    result=c.failed_wave(tmp_path,None,'session',prior,dict(weights='selected'),count=3,seed=17)
    assert calls==['prior','selected']
    assert result['gained']==2 and result['lost']==1
    assert result['after']['cleared']==2 and result['before']['cleared']==1
    assert json.loads((tmp_path/'last-wave.json').read_bytes())==result
    calls.clear()
    result=c.failed_wave(tmp_path,None,'session',prior,prior,count=3,seed=17)
    assert calls==['prior'] and result['gained']==result['lost']==0
    atomic_json(match.parent/'verified-game.json',dict(game,result='win'))
    assert c.failed_wave(tmp_path,None,'session',prior,prior) is None
    with pytest.raises(ValueError,match='19 shop exits'):
        c.read_route('session')


def test_campaign_pair_resamples_complete_games_and_rejects_mismatched_scenarios():
    from tools.launch.streamer_campaign import paired_campaigns
    base=dict(seed=31,count=4,session='route',arena='current',hordes=[15],bosses={},
              weights='previous',cleared=[10,13,15,19],isolated=[dict(trials=3,cleared=3)])
    new=dict(base,weights='new',cleared=[9,14,15,20],isolated=[dict(trials=3,cleared=0)])
    result=paired_campaigns(base,new)
    assert result['change']==.25 and result['wins']==[0,1] and result['wave14_clears']==[2,3]
    assert (result['improved'],result['worse'],result['tied'])==(2,1,1)
    assert result['interval95'][0]<0<result['interval95'][1]
    for change in (dict(seed=32),dict(arena='other'),dict(isolated=[]),dict(cleared=[21]*4)):
        with pytest.raises(ValueError):
            paired_campaigns(base,dict(new,**change))


def test_replay_commands_use_accepted_frame_and_discard_gaps(lib):
    from tools.launch.streamer_motion import frame_commands,timed,motion_error
    rows=[dict(wave=4,tick=i,frame=3*i,accepted_frame=3*i+1,next_frame=3*i+3,
               published_ms=50*i,next_ms=50*(i+1),physics_hz=60,action=int(i>0)*4,
               sequence=i,dx=15 if i==1 else 22.5,dy=0) for i in range(22)]
    held,real=frame_commands(rows,[1,2,3],60)
    assert list(held[0])==[0]+[4]*59 and list(real[0])==[442.5,0]
    assert np.all(held[2]==-1) and np.isnan(real[2]).all()
    with pytest.raises(ValueError):
        timed(lib,sample(),held[2:],(12,))
    actions=np.full((24,1),4,np.int32)
    errors=motion_error(lib,sample(),actions,held[:1],real[:1])
    assert errors[0,1]<.001
    rows[9]['sequence']+=1
    invalid,_=frame_commands(rows,[1],60)
    assert (invalid==-1).all()


def test_replay_separates_new_drops_from_old_pickups_and_interest(lib):
    from tools.launch.streamer_motion import timed
    r=sample()
    r[0,15]=1
    r[0,180:183]=(10,0,2)
    commands=np.zeros((1,60),np.int32)
    stationary,drops=np.zeros(1),np.zeros(1)
    p=timed(lib,r,commands,[37,38],income=stationary,drops=drops)
    assert p[0,3]==5 and stationary[0]==3 and drops[0]==0
    r[0,13]=r[0,16]=1
    r[0,24:32]=(110,0,0,0,1,16,4,0)
    p=timed(lib,r,commands,range(32),drops=drops)
    assert p[0,2]==1 and 0<drops[0]<=2
    np.testing.assert_array_equal(p,timed(lib,r,commands,range(32)))


def test_piercing_stays_on_the_incoming_line(lib):
    from tools.launch.streamer_snapshot import EFFECTS
    r=sim.native_rows(lib,sample())
    r[0,13]=r[0,16]=3
    for i in range(3):
        r[0,24+8*i:32+8*i]=(80+80*i,0,0,0,1,16,5,0)
    r[0,193]=1
    assert play(lib,r,[0])[6]==2
    r[0,EFFECTS+1]=1
    assert play(lib,r,[0])[6]==3
    r[0,41]=70
    assert play(lib,r,[0])[6]==2


def test_slow_only_after_shop_exit_and_caps_at_twenty_percent(lib):
    from tools.launch.streamer_snapshot import EFFECTS,slow_at_exit
    exit_row=dict(phase='shop',selected_role='next_wave',wave=dict(number=9),
                  build=dict(items=[dict(effects=[dict(key='remove_speed',value=5)])]))
    assert slow_at_exit([dict(exit_row,selected_role='buy')])=={}
    assert slow_at_exit([exit_row])=={10:5}
    r=sim.native_rows(lib,sample())
    r[0,13]=r[0,16]=1
    r[0,21]=1
    r[0,24:32]=(180,0,-249,0,1000,16,5,0)
    r[0,EFFECTS]=5
    world=sim.initialize(lib,r,23)
    for _ in range(12):
        lib.step_batch(world,1,np.zeros(1,np.int32))
    assert sim.observe(lib,world)[0,34]==pytest.approx(-.8*249/1000,abs=.0001)


def test_buffer_cannot_repeat_and_sources_sum_to_total_lost(lib):
    r=np.repeat(sample(),64,axis=0)
    r[:,0]=19
    r[:,5:7]=500
    r[:,13]=r[:,16]=2
    r[:,23]=500
    r[:,24:32]=(0,0,0,0,619,26,32,2)
    r[:,32:40]=(590,0,-150,0,104,22,17,0)
    world=sim.initialize(lib,r,123)
    a=np.zeros(len(r),np.int32)
    for _ in range(48):
        lib.step_batch(world,len(r),a)
    hits=sim.observe(lib,world)[:,388]*2000
    assert set(np.round(hits))=={32,40}
    out=np.zeros((len(r),11),np.float32)
    lib.damage_sources(world,len(r),out)
    assert (out[:,2]>0).all()
    np.testing.assert_allclose(out.sum(1),sim.results(lib,world,48)[:,3])


def test_bruiser_in_mid_dash_keeps_moving_after_six_ticks(lib):
    r=sample()
    r[0,0]=8
    r[0,13]=r[0,16]=1
    r[0,23]=60
    r[0,24:32]=(455,0,-1000,0,136,27,11,4)
    world=sim.initialize(lib,r,63)
    for _ in range(8):
        lib.step_batch(world,1,np.zeros(1,np.int32))
    assert sim.observe(lib,world)[0,34]==pytest.approx(-1.)
    assert sim.observe(lib,world)[0,39]==1


def test_late_croc_releases_ten_stationary_pillars_at_cast_position(lib):
    from tools.launch.streamer_elites import extend
    v=np.pad(sample()[0],(0,3))
    v[0]=14
    v[13]=v[16]=1
    v[19]=36
    v[23]=60
    v[24:32]=350,0,0,0,4000,40,29,4
    boss=[1,1,13651,1,9,0,-350,0,0,-1,.1,.2]
    world=sim.initialize(lib,extend({'_elite':[boss]},v)[None,:],121)
    for _ in range(6):
        lib.step_batch(world,1,np.array([2],np.int32))
        o=sim.observe(lib,world)[0]
        rings=o[732:832].reshape(10,10)
        player=(o[:2]+1)*v[1:3]/2
        xy=rings[:,1:3]*v[1:3]+player-v[3:5]
        np.testing.assert_allclose(np.linalg.norm(xy,axis=1),250,atol=.001)
        np.testing.assert_allclose(xy.mean(0),0,atol=.001)
        np.testing.assert_allclose(rings[:,5]*v[1],46,atol=.001)


def test_only_past_turret_contacts_can_identify_a_healer():
    from tools.launch.streamer_snapshot import healing_positions
    data=[dict(tick=i,time=i*1000,wave=9,x=0,y=0,tower_offsets=[[980,0],[150,0]]) for i in range(4)]
    contact=dict(wave=9,tick=2,start_ms=1800,contacts=[dict(id='bullet_turret_healing.tscn')])
    healing_positions(data,[contact])
    assert all('_healing_positions' not in r for r in data[:2])
    assert data[2]['_healing_positions']==data[3]['_healing_positions']==[[150,0]]


def test_healing_turret_requires_ownership_and_range(lib):
    from tools.launch.streamer_snapshot import EFFECTS,TOWERS
    rows=sim.native_rows(lib,np.repeat(sample(),4,axis=0))
    rows[:,5]=[15,15,15,24]
    rows[:,EFFECTS+2]=[0,1,1,1]
    rows[:,TOWERS]=1
    rows[:,TOWERS+1]=[100,100,720,100]
    w=sim.initialize(lib,rows,13)
    for _ in range(60):
        lib.step_batch(w,len(rows),np.zeros(len(rows),np.int32))
    assert list(sim.results(lib,w,60)[:,4])==[0,3,0,1]


def test_bootstrap_keeps_game_pairs_together_and_weights_windows():
    from tools.launch.streamer_replay import uncertainty
    def game(n,old,new):
        return dict(all=dict(n=n,before=dict(mae=[old]),after=dict(mae=[new])))
    assert uncertainty({'a':game(90,3,2)})=={}
    result=uncertainty({'a':game(90,3,2),'b':game(10,1,2)})['all']
    assert result['reduction']==[.8]
    assert result['reduced_error_games']==[1]
    assert result['interval95']==[[-1.],[1.]]
