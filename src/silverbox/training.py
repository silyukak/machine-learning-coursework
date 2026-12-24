"""Общий цикл подгонки по окнам и проверки на непрерывной записи Silverbox."""
from collections.abc import Callable
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from torch import Tensor, nn

from .data import Record, validation_split
from .evaluation import evaluate


@dataclass(frozen=True)
class TrainConfig:
    seed: int
    history: int
    horizon: int
    batch_size: int
    epochs: int
    batches_per_epoch: int
    learning_rate: float
    device: str = "cpu"
    dtype: str = "float32"
    physical_lr: float | None = None

    def __post_init__(self):
        if not 0 <= self.seed < 2**32:
            raise ValueError("Нужен 32-битный неотрицательный seed")
        if min(self.history, self.horizon, self.batch_size, self.epochs, self.batches_per_epoch) < 1:
            raise ValueError("Длины, размер батча и количество итераций должны быть положительными")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Некорректная скорость обучения")
        if self.physical_lr is not None and not (0 < self.physical_lr < math.inf):
            raise ValueError("Некорректный шаг для b и gamma")
        if self.dtype not in ("float32", "float64"):
            raise ValueError("Ожидается float32 или float64")


def seed_everything(seed: int) -> None:
    """Вызывать до создания модели и первого обращения к CUDA."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def windows(u: Tensor, y: Tensor, starts: Tensor, history: int, horizon: int):
    """Каждое окно содержит известный вход, копию истории V2 и отдельную цель."""
    length = history + horizon
    if u.ndim != 1 or u.shape != y.shape or min(history, horizon) < 1 or length > len(u):
        raise ValueError("Некорректная запись или длина окна")
    inputs = u.unfold(0, length, 1).index_select(0, starts)
    outputs = y.unfold(0, length, 1).index_select(0, starts)
    return inputs, outputs[:, :history].clone(), outputs[:, history:]


def _predict(model: nn.Module, inputs: Tensor, past: Tensor) -> Tensor:
    prediction = model(inputs, past)
    if prediction.shape != (len(inputs), inputs.size(1) - past.size(1)):
        raise ValueError("Модель должна вернуть только будущий V2 для каждого окна")
    if not torch.isfinite(prediction).all():
        raise FloatingPointError("Неконечный прогноз")
    return prediction


def load_best(model: nn.Module, directory: Path) -> nn.Module:
    """Загрузить веса в экземпляр той же архитектуры, шкалы и точности."""
    state = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def make_optimizer(model, config):
    if config.physical_lr is None:
        return torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    named = dict(model.named_parameters())
    physical = [named.pop(key) for key in ("b", "gamma")]
    return torch.optim.Adam([{"params": list(named.values()), "lr": config.learning_rate},
                             {"params": physical, "lr": config.physical_lr}])


def train_windows(
    build_model: Callable[[], nn.Module],
    train: Record,
    config: TrainConfig,
    directory: Path,
    *,
    model_name: str,
    model_config: dict,
    data_sha256: str,
    track: bool = False,
) -> dict:
    """Принимает только официальный train. Модель получает и возвращает вольты.

    build_model вызывается после установки seed. Масштабирование и способ
    инициализации принадлежат модели. Валидация всегда использует полный прогон.
    """
    fit, val = validation_split(train)
    n = val.state_initialization_window_length
    count = len(fit) - config.history - config.horizon + 1
    if config.history > n or count < 1:
        raise ValueError("История длиннее разрешённой или окно длиннее части подгонки")
    seed_everything(config.seed)
    dtype = getattr(torch, config.dtype)
    device = torch.device(config.device)
    model = build_model().to(device=device, dtype=dtype)
    optimizer = make_optimizer(model, config)
    # Отдельный генератор сохраняет одинаковую выборку при смене архитектуры.
    rng = torch.Generator(device=device).manual_seed(config.seed)

    def tensor(values):
        return torch.as_tensor(values, device=device, dtype=dtype)

    u, y = tensor(fit.u), tensor(fit.y)

    @torch.no_grad()
    def predict(inputs, past):
        future = _predict(model, tensor(inputs)[None, :], tensor(past)[None, :])
        predict.future = future[0].cpu().numpy()
        return np.concatenate([past, predict.future])

    settings = {
        "model": model_name, "stage": "validation", "mat_sha256": data_sha256,
        "train_samples": len(fit), "validation_samples": len(val),
        "initialization_samples": n, "training": asdict(config), "model_config": model_config,
        "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "config.json").write_text(json.dumps(settings, indent=2, allow_nan=False))
    if track:
        from .tracking import start_run
        client, run_id = start_run(f"{model_name}-{directory.parent.name}-{directory.name}",
                                   {"model": model_name, "stage": "validation",
                                    "series": directory.parent.name, "trial": directory.name})
    try:
        if track:
            (directory / "run_id.txt").write_text(run_id)
            for key, value in settings.items():
                if key in ("model_config", "training"):
                    for k, v in value.items():
                        name = "model." + k if key == "model_config" else k
                        client.log_param(run_id, name, json.dumps(v) if key == "model_config" else v)
                else:
                    client.log_param(run_id, key, value)
            client.log_artifact(run_id, str(directory / "config.json"))
            if (directory.parent / "plan.json").exists():
                client.log_artifact(run_id, str(directory.parent / "plan.json"))
        return fit_epochs(model, optimizer, config, directory, settings, rng, device, count,
                          u, y, val, predict, (client, run_id) if track else None)
    except BaseException as exc:
        if track:
            client.set_tag(run_id, "error", str(exc)[:1000])
            client.set_terminated(run_id, status="FAILED")
        raise


def fit_epochs(model, optimizer, config, directory, settings, rng, device, count,
               u, y, val, predict, tracking):
    if tracking:
        client, run_id = tracking

    def snapshot(index):
        path = directory / f"step-{index:05}.pt"
        torch.save(model.state_dict(), path)
        if tracking:
            client.log_artifact(run_id, str(path))

    def record(step, metrics):
        with (directory / "steps.jsonl").open("a") as out:
            print(json.dumps(dict(step=step, **metrics), allow_nan=False), file=out)
        if tracking:
            for name, value in metrics.items():
                client.log_metric(run_id, name, value, step=step)

    def coefficients():
        if hasattr(model, "gamma"):
            return dict(b=model.b.item(), c=nn.functional.softplus(model.gamma).item(),
                        D=model.D.item())
        return {"D": model.D.item()} if hasattr(model, "D") else {}

    snapshot(0)
    record(0, coefficients())
    step = 0
    best = math.inf
    history = []
    start = perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        losses = []
        for _ in range(config.batches_per_epoch):
            starts = torch.randint(count, (config.batch_size,), generator=rng, device=device)
            inputs, past, target = windows(u, y, starts, config.history, config.horizon)
            optimizer.zero_grad(set_to_none=True)
            loss = (_predict(model, inputs, past) - target).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Неконечная ошибка обучения")
            loss.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            if not grads:
                raise RuntimeError("Ошибка не зависит от параметров модели")
            if not torch.stack([g.isfinite().all() for g in grads]).all():
                raise FloatingPointError("Неконечный градиент")
            optimizer.step()
            losses.append(loss.item())
            step += 1
            if len(losses) % 10 == 0 or len(losses) == config.batches_per_epoch:
                recent = losses[-((len(losses)-1) % 10 + 1):]
                record(step, dict(window_rmse_mv=1000*math.sqrt(sum(recent)/len(recent)),
                                  gradient_norm=torch.linalg.vector_norm(torch.stack(
                                      [torch.linalg.vector_norm(g) for g in grads])).item(),
                                  **coefficients()))

        model.eval()
        score = evaluate(predict, val)
        if not math.isfinite(score):
            raise FloatingPointError("Неконечная ошибка валидации")
        row = {"epoch": epoch, "train_mse_v2": sum(losses)/len(losses), "rmse_mv_validation": score}
        history.append(row)
        snapshot(step)
        prediction = directory / f"validation-{step:05}.npy"
        np.save(prediction, predict.future)
        if tracking:
            client.log_artifact(run_id, str(prediction))
            for key in ("train_mse_v2", "rmse_mv_validation"):
                client.log_metric(run_id, "epoch_" + key, row[key], step=step)
        with (directory / "history.jsonl").open("a") as stream:
            print(json.dumps(row, allow_nan=False), file=stream)
        if score < best:
            best, best_epoch = score, epoch
            torch.save(model.state_dict(), directory / "best.tmp")
            (directory / "best.tmp").replace(directory / "best.pt")

    result = dict(settings, best_epoch=best_epoch, fit_seconds=perf_counter()-start,
                  rmse_mv={"validation": best}, history=history)
    path = directory / "result.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False))
    if tracking:
        client.log_param(run_id, "best_epoch", best_epoch)
        client.log_metric(run_id, "fit_seconds", result["fit_seconds"])
        client.log_metric(run_id, "rmse_mv_validation", best)
        for file in ("best.pt", "steps.jsonl", "history.jsonl", "result.json"):
            client.log_artifact(run_id, str(directory / file))
        client.set_terminated(run_id)
    return result
