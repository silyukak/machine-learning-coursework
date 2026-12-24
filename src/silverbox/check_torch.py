"""Проверка PyTorch и производных RK4 без чтения данных и обучения моделей."""
import argparse

import torch

from .integration import potential_force, rollout


def check(device: str) -> None:
    options = dict(device=device, dtype=torch.float64)
    # Единичный гармонический осциллятор с точным решением q(t) = cos(sqrt(a)t).
    a = torch.tensor(1., requires_grad=True, **options)
    initial = torch.tensor([[1., 0.], [0., 1.]], **options)
    controls = torch.zeros(2, 33, **options)

    def rhs(state, control):
        q, p = state.unbind(-1)
        force = potential_force(lambda z: .5 * a * z.square(), q)
        return torch.stack((p, force + control), -1)

    result = rollout(rhs, initial, controls, 1/32, interpolation="hold")
    position = result[0, -1, 0]
    derivative, = torch.autograd.grad(position, a)
    torch.testing.assert_close(position, a.cos(), atol=1e-7, rtol=0)
    torch.testing.assert_close(derivative, -.5 * a.sin(), atol=1e-7, rtol=0)
    with torch.no_grad():
        simulated = rollout(rhs, initial, controls, 1/32, interpolation="hold")
    torch.testing.assert_close(simulated, result)
    print(f"PyTorch {torch.__version__}, {device}, q(1)={position.item():.9f}, "
          f"dq(1)/da={derivative.item():.9f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    check(parser.parse_args().device)
