from encounters import Encounters, targets, retry_action

def state(wave, boss=None, dead=False):
    enemies = [] if boss is None else [dict(id="butcher", **boss)]
    return dict(phase="game_over" if dead else "combat", wave={"number":wave},
                enemies=enemies, dead=dead, victory=False)

class FakeGame:
    def __init__(self, script):
        self.script = iter(script)
        self.moves = []
        self.resets = 0

    def reset(self):
        self.resets += 1
        self.last_state = next(self.script)
        return self.last_state, {}

    def step(self, a):
        self.moves.append(a)
        self.last_state = s = next(self.script)
        return s, float(a), s["dead"], False, {}

class Frozen:
    def predict(self, obs, deterministic):
        assert not targets(obs)
        return 7, None

def build(script):
    game = FakeGame(script)
    session = Encounters(game, Frozen(), lambda *args: None, lambda: None)
    return game, session

def test_training_excludes_early_game_and_horde_waves():
    game, env = build([state(3),state(11,{"is_elite":False}),state(12,{"is_elite":True}),
                        state(12,{"is_elite":True}),state(12),state(15,{"is_boss":True})])
    obs, _ = env.reset()
    assert obs["wave"]["number"] == 12 and game.moves == [7,7]
    assert env.step(2)[1:4] == (2.,False,False)
    assert env.step(3)[1:4] == (3.,True,False)
    assert env.reset()[0]["wave"]["number"] == 15
    assert game.resets == 1 and game.moves == [7,7,2,3,7]
    assert env.steps == 2 and env.frozen_steps == 3

def test_retries_and_wave_transitions():
    game, env = build([state(11,{"boss_roster":True}), state(11,dead=True),
                        state(11), state(11,{"is_elite":True}), state(12,{"is_elite":True})])
    env.reset()
    assert env.step(1)[2]
    env.reset()
    assert game.resets == 2 and game.moves == [1,7]
    assert env.step(4)[2]
    assert env.reset()[0]["wave"]["number"] == 12 and game.resets == 2

def test_never_use_the_specialist_for_ordinary_enemy_or_dead_elite():
    assert not targets(state(11,{"is_elite":True,"dead":True}))
    assert not targets(state(20,{}))
    assert targets(state(20,{"is_boss":True})) == ["butcher"]
    assert not targets(state(20,{"is_boss":True},True))

def test_retry_only_enabled_game_over_action():
    bridge=dict(id="bridge://restart_wave",name="BridgeRestartWave",enabled=True,role="restart")
    retry=dict(id="/Main/RetryWave/yes",name="ConfirmButton",enabled=True,role="restart")
    s=state(11,dead=True)
    s["ui"]={"actions":[bridge,retry]}
    assert retry_action(s) is retry
    retry["enabled"]=False
    assert retry_action(s) is bridge
    s["phase"]="shop"
    assert retry_action(s) is None

def test_budget_checked_between_nonboss_moves():
    game, env = build([state(4),state(4)])
    def finish():
        raise TimeoutError
    env.check = finish
    try:
        env.reset()
    except TimeoutError:
        assert game.moves==[]
    else:
        raise AssertionError("Budget was not enforced")
