"""Дифференцируемая симуляция при дискретно измеренном скалярном входе."""
from collections.abc import Callable
import math
from typing import Literal

import torch
from torch import Tensor

Dynamics = Callable[[Tensor, Tensor], Tensor]


def potential_force(potential: Callable[[Tensor], Tensor], q: Tensor) -> Tensor:
    """Сила для независимых точек q. Поддерживает обучение и torch.no_grad()."""
    training_graph = torch.is_grad_enabled()
    with torch.enable_grad():
        position = q if training_graph and q.requires_grad else q.detach().requires_grad_()
        energy = potential(position)
        gradient, = torch.autograd.grad(energy.sum(), position, create_graph=training_graph)
    return -gradient


def rollout(
    rhs: Dynamics,
    initial: Tensor,
    u: Tensor,
    dt: float,
    *,
    interpolation: Literal["hold", "linear"],
    substeps: int = 1,
) -> Tensor:
    """RK4. Из (..., state) и (..., time) получить (..., time, state), включая x0.

    rhs(x, u_k) принимает вход без последней оси времени. На каждом интервале
    hold удерживает левое значение, linear интерполирует между двумя отсчётами.
    """
    if initial.ndim < 1 or u.ndim < 1 or u.size(-1) < 1 or initial.shape[:-1] != u.shape[:-1]:
        raise ValueError("Несовместимые размеры состояния и входа")
    if not initial.is_floating_point() or initial.dtype != u.dtype or initial.device != u.device:
        raise ValueError("Состояние и вход должны иметь общий вещественный тип и устройство")
    if not math.isfinite(dt) or dt <= 0 or not isinstance(substeps, int) or substeps < 1:
        raise ValueError("Недопустимый шаг или число подшагов")
    if interpolation not in ("hold", "linear"):
        raise ValueError("Ожидается hold или linear")

    h = dt / substeps
    x = initial
    states = [x]
    for i in range(u.size(-1) - 1):
        left = u[..., i]
        if interpolation == "linear":
            delta = u[..., i + 1] - left
        for j in range(substeps):
            if interpolation == "linear":
                a = left + delta * (j / substeps)
                mid = left + delta * ((j + 0.5) / substeps)
                b = left + delta * ((j + 1) / substeps)
            else:
                a = mid = b = left
            k1 = rhs(x, a)
            k2 = rhs(x + h/2 * k1, mid)
            k3 = rhs(x + h/2 * k2, mid)
            k4 = rhs(x + h * k3, b)
            x = x + (h/6) * (k1 + 2*k2 + 2*k3 + k4)
        states.append(x)
    return torch.stack(states, dim=-2)
