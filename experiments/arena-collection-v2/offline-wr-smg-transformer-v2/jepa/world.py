"""Action-conditioned joint embedding prediction with a frozen trajectory encoder."""

from small_net import HERE, BASE, torch, nn, F
import numpy as np, json, time


class World(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(
            nn.Linear(712, 235), nn.SiLU(), nn.Linear(235, 192), nn.SiLU()
        )
        self.predictor = nn.Sequential(
            nn.Linear(225, 128),
            nn.SiLU(),
            nn.Linear(128, 92),
            nn.SiLU(),
            nn.Linear(92, 24),
        )
        self.readout = nn.Linear(24, 1)
        self.register_buffer("actions", torch.eye(9))

    def predict(self, x, history, near):
        c = self.context(torch.cat((x, history[:, 1], history[:, 3], near), -1))
        a = torch.cat(
            (
                c[:, None].expand(-1, 9, -1),
                x.reshape(-1, 9, 24),
                self.actions.expand(len(x), -1, -1),
            ),
            -1,
        )
        return self.predictor(a)

    def forward(self, x, history, near):
        return self.readout(self.predict(x, history, near)).squeeze(-1).sigmoid()


def restore():
    net = World()
    net.load_state_dict(
        torch.load(HERE / "jepa.pt", map_location="cpu", weights_only=True)
    )
    return net.eval()
