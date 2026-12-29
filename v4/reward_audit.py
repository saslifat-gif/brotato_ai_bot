"""Separate rewards included in completed updates from live play totals."""


class RewardAudit:
    def __init__(self, rollout):
        self.rollout = rollout
        self.frozen = self.pending = 0
        self.pending_u = self.pending_c = 0.
        self.trained_u = self.trained_c = 0.
        self.batches = 0
        self.last = None

    def record(self, trainable, universal, character):
        if not trainable:
            self.frozen += 1
            self.last = "inference"
            return
        self.pending += 1
        self.pending_u += universal
        self.pending_c += character
        self.last = "partial"
        if self.pending == self.rollout:
            self.trained_u += self.pending_u
            self.trained_c += self.pending_c
            self.pending = 0
            self.pending_u = self.pending_c = 0.
            self.batches += 1
            self.last = "trained"

    def finish(self, steps, updates, inference_only):
        # Only call after joining the final background update.
        if (self.batches, self.frozen, self.pending) != (
                updates, inference_only, steps - updates * self.rollout):
            return {"error": "reward counts disagree with learner"}
        return dict(trained_steps=updates*self.rollout, inference_steps=self.frozen,
                    partial_steps=self.pending, last_decision=self.last,
                    trained_universal=self.trained_u, trained_character=self.trained_c,
                    partial_universal=self.pending_u, partial_character=self.pending_c)
