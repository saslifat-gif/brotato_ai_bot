import json, time, hashlib, shutil
from datetime import datetime
from tempfile import mkdtemp
from v4.reward import ApiRewardEngine
from pathlib import Path
import torch
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from brotato_ai.training.checkpoints import load_temporal_checkpoint
from brotato_ai.training.callbacks import GracefulStopCallback
from v4.config import load_config
from v4.env.brotato_api_env import BrotatoApiEnv
from v4.combat_policy import HierarchicalCombatVectorizer

TRAINING_BUDGET = 10000000
DURATION_SECONDS = 7200


def create_run_dir(parent: Path) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now().strftime("online-learning-%Y%m%d-%H%M%S-two-hours-")
    return Path(mkdtemp(prefix=prefix, dir=parent))


def runtime_metadata(cfg):
    reward = ApiRewardEngine.MATERIAL_REWARD
    return {
        "safety": cfg.safety_shield,
        "build_profile": cfg.ui_build_profile,
        "material_reward": reward,
        "material_reward_multiplier": reward / 0.015,
    }


def main():
    source = Path(
        r"C:\ml\brotato\models\online-learning-20260905-03-coins3x-metrics\candidate_final.zip"
    )
    cfg = load_config()
    out = create_run_dir(source.parent.parent)
    print(f"[learning] output={out}", flush=True)
    shutil.copy2(source, out / "baseline.zip")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from coin_telemetry import CoinTelemetry
    from torch.utils.tensorboard import SummaryWriter

    coin_tracker = CoinTelemetry()
    coin_writer = SummaryWriter(str(out / "tensorboard-live" / "two-hours-coins"))
    coin_steps = 0

    class MeasuredEnv(BrotatoApiEnv):
        def step(self, action):
            nonlocal coin_steps
            before = self.last_state or {}
            result = super().step(action)
            metrics = coin_tracker.update(before, self.last_state or {})
            coin_steps += 1
            if metrics and coin_steps % 24 == 0:
                for key, value in metrics.items():
                    coin_writer.add_scalar(key, value, coin_steps)
                coin_writer.flush()
                with (out / "coin-metrics.jsonl").open("a") as f:
                    f.write(json.dumps({"step": coin_steps, **metrics}) + "\n")
            return result

    env = Monitor(
        MeasuredEnv(cfg, vectorizer=HierarchicalCombatVectorizer(), state_hz=24)
    )
    model = load_temporal_checkpoint(
        str(out / "baseline.zip"),
        env=env,
        device="cpu",
        n_steps=512,
        batch_size=128,
        n_epochs=4,
    )
    model.learning_rate = 2e-5
    model.lr_schedule = lambda _: 2e-5
    for group in model.policy.optimizer.param_groups:
        group["lr"] = 2e-5
    model.ent_coef = 0.001
    model.bc_coefficient = 0.0
    model.bc_final_coefficient = 0.0
    model.bc_batches = 0
    model.set_logger(configure(str(out / "logs"), ["stdout", "csv"]))
    from stable_baselines3.common.logger import TensorBoardOutputFormat

    model.logger.output_formats.append(
        TensorBoardOutputFormat(str(out / "tensorboard-live" / "two-hours-training"))
    )
    initial_updates = model._n_updates
    started = time.monotonic()

    def weight_hash():
        h = hashlib.sha256()
        for name, value in model.policy.state_dict().items():
            h.update(name.encode())
            h.update(value.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    initial_policy_hash = weight_hash()
    metadata = {
        "source": str(source),
        "source_sha256": source_hash,
        "initial_policy_sha256": initial_policy_hash,
        "total_timesteps": TRAINING_BUDGET,
        "duration_seconds": DURATION_SECONDS,
        "learning_rate": 2e-5,
        "rollout_steps": 512,
        "batch_size": 128,
        "epochs": 4,
        "state_hz": 24,
        **runtime_metadata(cfg),
        "new_demonstrations": False,
        "behavior_cloning": False,
    }
    (out / "settings.json").write_text(json.dumps(metadata, indent=2))

    class Progress(BaseCallback):
        def __init__(self):
            super().__init__()
            self.cycles = 0
            self.latest = None
            self.saved_updates = 0

        def write(self, running):
            (out / "status.json").write_text(
                json.dumps(
                    {
                        "running": running,
                        "steps": self.num_timesteps,
                        "gradient_epochs_completed": model._n_updates - initial_updates,
                        "update_cycles_observed": self.cycles,
                        "weights_changed": self.cycles > 0,
                        "latest_checkpoint": self.latest,
                        "seconds": time.monotonic() - started,
                        "duration_seconds": DURATION_SECONDS,
                        "remaining_seconds": max(
                            0, DURATION_SECONDS - (time.monotonic() - started)
                        ),
                        "last_wave": self.locals.get("infos", [{}])[0].get("wave"),
                    },
                    default=str,
                )
            )

        def check_update(self):
            updates = model._n_updates - initial_updates
            if updates > self.saved_updates:
                changed = weight_hash() != initial_policy_hash
                if not changed:
                    raise RuntimeError(
                        "PPO reported updates without changing policy tensors"
                    )
                self.cycles += 1
                self.saved_updates = updates
                if self.cycles == 1 or self.cycles % 4 == 0:
                    target = out / f"candidate_{self.num_timesteps:06d}"
                    model.save(str(target))
                    self.latest = str(target.with_suffix(".zip"))
                print(
                    f"[learning] steps={self.num_timesteps} update_cycles={self.cycles} gradient_epochs={updates} weights_changed=True checkpoint={self.latest}",
                    flush=True,
                )

        def _on_rollout_start(self):
            self.check_update()
            self.write(True)

        def _on_step(self):
            if self.num_timesteps % 128 == 0:
                self.write(True)
            if time.monotonic() - started >= DURATION_SECONDS:
                print(
                    "[learning] Two-hour limit reached; saving final model.", flush=True
                )
                return False
            return True

        def _on_training_end(self):
            self.check_update()

    progress = Progress()
    print("[learning] build_profile=" + cfg.ui_build_profile, flush=True)
    print(
        "[learning] beginning online PPO; source checkpoint preserved; output="
        + str(out),
        flush=True,
    )
    try:
        model.learn(
            total_timesteps=TRAINING_BUDGET,
            callback=CallbackList(
                [progress, GracefulStopCallback(out / "stop.request")]
            ),
            reset_num_timesteps=True,
        )
        model.save(str(out / "candidate_final"))
        progress.latest = str(out / "candidate_final.zip")
    except BaseException:
        model.save(str(out / "candidate_interrupted"))
        progress.latest = str(out / "candidate_interrupted.zip")
        raise
    finally:
        progress.write(False)
        env.close()
        coin_writer.close()
        (out / "baseline-integrity.json").write_text(
            json.dumps(
                {
                    "before": source_hash,
                    "after": hashlib.sha256(source.read_bytes()).hexdigest(),
                }
            )
        )


if __name__ == "__main__":
    main()
