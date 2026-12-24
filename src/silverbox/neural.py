"""Neural ODE второго порядка и механическая порт-гамильтонова модель."""
import argparse
import math
from pathlib import Path

import torch
from torch import nn

from .data import INIT, MAT_SHA256, load
from .initialization import V1_OFFSET_V, velocity_weights
from .integration import potential_force, rollout
from .training import TrainConfig, train_windows


class Oscillator(nn.Module):
    def __init__(self, kind, *, warmup=False, feedthrough=False, width=16,
                 scale=.1, input_offset=V1_OFFSET_V, output_offset=.0008,
                 substeps=2, period=9.):
        super().__init__()
        if kind not in ("free", "ph"):
            raise ValueError("Ожидается free или ph")
        self.kind = kind
        self.warmup = warmup
        self.substeps = substeps
        self.scale = scale
        self.input_offset = input_offset
        self.output_offset = output_offset
        self.register_buffer("weights", torch.from_numpy(velocity_weights(4, 3, 1.)))
        if feedthrough:
            self.D = nn.Parameter(torch.zeros(()))
        else:
            self.register_buffer("D", torch.zeros(()))
        self.net = nn.Sequential(
            nn.Linear(1 if kind == "ph" else 3, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, 1, bias=kind == "free"),
        )
        if kind == "ph":
            self.gamma = nn.Parameter(torch.tensor(math.log(math.expm1(.1))))
            self.b = nn.Parameter(torch.tensor(1.))
        self._initialize(period)
        self.weights = self.weights.to(self.net[0].weight)

    @torch.no_grad()
    def _initialize(self, period):
        """Приблизить линейный старт на синтетической сетке только последним слоем."""
        k = (2 * math.pi / period)**2
        grid = torch.linspace(-1., 1., 9, device=self.D.device, dtype=self.D.dtype)
        if self.kind == "ph":
            # Меньший наклон снижает насыщение tanh на краях сетки.
            self.net[0].weight.mul_(.4)
            x = torch.linspace(-4., 4., 81, device=grid.device, dtype=grid.dtype)[:, None]
            # Производные скрытых признаков по Q для инициализации U'(Q).
            _, features = torch.func.jvp(self.net[:-1], (x,), (torch.ones_like(x),))
            target = k * x[:, 0]
        else:
            x = torch.cartesian_prod(1.5 * grid, grid, .5 * grid)
            q, p, w = x.unbind(-1)
            target = -k*q - .1*p + w
            self.net[-1].bias.zero_()
            features = self.net[:-1](x)
        features = features.double()
        ridge = torch.eye(features.size(1), device=x.device, dtype=torch.float64) * 1e-4
        coeff = torch.linalg.solve(features.T @ features + ridge, features.T @ target.double())
        self.net[-1].weight.copy_(coeff[None])

    def potential(self, q):
        if self.kind != "ph":
            raise ValueError("Свободная модель не задаёт потенциал")
        return self.net(q.unsqueeze(-1)).squeeze(-1)

    def rhs(self, state, w):
        q, p = state.unbind(-1)
        if self.kind == "ph":
            acc = potential_force(self.potential, q) - nn.functional.softplus(self.gamma)*p + self.b*w
        else:
            acc = self.net(torch.stack((q, p, w), -1)).squeeze(-1)
        return torch.stack((p, acc), -1)

    def integrate(self, state, w):
        return rollout(self.rhs, state, w, 1., interpolation="linear", substeps=self.substeps)

    def initial_state(self, past, w_history):
        q = (past - self.output_offset)/self.scale - self.D*w_history
        if self.warmup:
            initial = torch.stack((q[..., 3], q[..., :4] @ self.weights), -1)
            p = self.integrate(initial, w_history[..., 3:])[..., -1, 1]
        else:
            p = q[..., -4:] @ self.weights
        return torch.stack((q[..., -1], p), -1)

    def forward(self, inputs, past):
        n = past.size(-1)
        if n < 4 or inputs.size(-1) <= n or inputs.shape[:-1] != past.shape[:-1]:
            raise ValueError("Нужны минимум четыре наблюдения и один шаг прогноза")
        w = (inputs - self.input_offset)/self.scale
        initial = self.initial_state(past, w[..., :n])
        q = self.integrate(initial, w[..., n-1:])[..., 1:, 0]
        return self.output_offset + self.scale * (q + self.D*w[..., n:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("free", "ph"))
    parser.add_argument("output", type=Path)
    for name in ("warmup", "feedthrough", "track"):
        parser.add_argument("--" + name, action="store_true")
    for name, default in dict(seed=42, epochs=1, batches=10, horizon=100, batch_size=256).items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    parser.add_argument("--lr", type=float, default=.001)
    args = parser.parse_args()
    settings = dict(kind=args.kind, warmup=args.warmup, feedthrough=args.feedthrough,
                    width=16, scale=.1, input_offset=V1_OFFSET_V, output_offset=.0008,
                    substeps=2, period=9.)
    config = TrainConfig(args.seed, INIT, args.horizon, args.batch_size,
                         args.epochs, args.batches, args.lr)
    result = train_windows(lambda: Oscillator(**settings), load()[0], config, args.output,
                           model_name=args.kind, model_config=settings, data_sha256=MAT_SHA256,
                           track=args.track)
    print(args.kind, result["history"], result["fit_seconds"], flush=True)


if __name__ == "__main__":
    main()
