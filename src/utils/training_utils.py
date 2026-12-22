"""Successful-update and safe-boundary resume machinery for the frozen head.

Training data must be a pure deterministic index -> token tensor mapping (the
existing PairwiseORMDataset). Worker RNGs are seeded; stochastic transforms are
not supported by this resume contract. Prefetch advances a private cursor only.
"""
from __future__ import annotations

import copy
import math
import random
import platform
from contextlib import nullcontext

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import LambdaLR

from src.losses.pairwise_loss import pairwise_logistic_loss
from src.utils.checkpoint import read_checkpoint, save_checkpoint, validate_model_head


class PairCursor:
    def __init__(self, size, seed, epoch=0, offset=0):
        if type(size) is not int or size <= 0 or type(seed) is not int or seed < 0:
            raise ValueError("Nonempty dataset and nonnegative integer seed required")
        if type(epoch) is not int or epoch < 0 or type(offset) is not int or not 0 <= offset < size:
            raise ValueError("Invalid sampler epoch/cursor")
        self.size, self.seed, self.epoch, self.offset = size, seed, epoch, offset
        self._order, self._order_epoch = None, None

    def take(self, count):
        result = []
        while len(result) < count:
            if self._order_epoch != self.epoch:
                generator = torch.Generator().manual_seed((self.seed + self.epoch) % (2**63 - 1))
                self._order = torch.randperm(self.size, generator=generator).tolist()
                self._order_epoch = self.epoch
            n = min(count - len(result), self.size - self.offset)
            result.extend(self._order[self.offset:self.offset + n])
            self.offset += n
            if self.offset == self.size:
                self.epoch += 1
                self.offset = 0
        return result

    def state_dict(self):
        return {"policy": "epoch-randperm-v1", "size": self.size, "seed": self.seed,
                "epoch": self.epoch, "offset": self.offset}

    @classmethod
    def from_state(cls, state):
        if (not isinstance(state, dict) or set(state) != {"policy", "size", "seed", "epoch", "offset"}
                or state["policy"] != "epoch-randperm-v1"):
            raise ValueError("Incompatible sampler state")
        return cls(state["size"], state["seed"], state["epoch"], state["offset"])


class _IndexDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return index, self.dataset[index]


class _Microbatches:
    def __init__(self, cursor, microbatch_size, effective_pairs):
        self.cursor = PairCursor.from_state(cursor.state_dict())
        self.microbatch_size, self.effective_pairs = microbatch_size, effective_pairs

    def __iter__(self):
        while True:
            indices = self.cursor.take(self.effective_pairs)
            for start in range(0, self.effective_pairs, self.microbatch_size):
                yield indices[start:start + self.microbatch_size]


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def set_seed(seed, device="cpu"):
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if torch.device(device).type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def capture_rng(device):
    n = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": [n[0], torch.tensor(n[1].astype(np.int64)), n[2], n[3], n[4]],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.device(device).type == "cuda" else None}


def _numpy_rng(state):
    return (state[0], state[1].cpu().numpy().astype(np.uint32), state[2], state[3], state[4])


def validate_rng(state, device):
    if not isinstance(state, dict) or set(state) != {"python", "numpy", "torch", "cuda"}:
        raise ValueError("Missing RNG state")
    try:
        random.Random().setstate(state["python"])
        np.random.RandomState().set_state(_numpy_rng(state["numpy"]))
        torch.Generator().set_state(state["torch"])
    except Exception as error:
        raise ValueError("Corrupt RNG state") from error
    if torch.device(device).type == "cpu" and state["cuda"] is not None:
        raise ValueError("Cannot resume CUDA RNG state in CPU run")
    if torch.device(device).type == "cuda":
        if not isinstance(state["cuda"], list) or len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("CUDA RNG device count mismatch")
        for value in state["cuda"]:
            if value.dtype != torch.uint8 or value.ndim != 1:
                raise ValueError("Invalid CUDA RNG state")


def restore_rng(state, device):
    validate_rng(state, device)
    random.setstate(state["python"])
    np.random.set_state(_numpy_rng(state["numpy"]))
    torch.set_rng_state(state["torch"])
    if torch.device(device).type == "cuda":
        torch.cuda.set_rng_state_all(state["cuda"])


def warmup_factor(step, warmup_steps):
    return min(step / max(1, warmup_steps), 1.0) if warmup_steps else 1.0


def make_scheduler(optimizer, warmup_steps):
    return LambdaLR(optimizer, lambda step: warmup_factor(step, warmup_steps))


def optimizer_update(model, optimizer, microbatches, *, effective_pairs=8, scaler=None,
                     device="cpu", precision="float32"):
    """Weight each mean loss by n/N; observe real optimizer.step invocation.

    A GradScaler returns None both on success and overflow. A post-step hook
    observes whether AdamW actually ran, including the first zero-LR warmup step.
    """
    count = sum(batch["chosen_input_ids"].shape[0] for batch in microbatches)
    if count != effective_pairs or count <= 0:
        raise ValueError("Incomplete effective batch; never flush a smaller update")
    calls = []
    handle = optimizer.register_step_post_hook(lambda *args, **kwargs: calls.append(True))
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.0
    try:
        model.train()
        model.encoder.eval()
        for batch in microbatches:
            batch = {key: value.to(device) for key, value in batch.items()}
            n = batch["chosen_input_ids"].shape[0]
            amp = (torch.autocast(device_type="cuda", dtype=torch.float16)
                   if precision == "float16" else nullcontext())
            with amp:
                pos = model(batch["chosen_input_ids"], batch["chosen_attention_mask"])
                neg = model(batch["rejected_input_ids"], batch["rejected_attention_mask"])
            loss = pairwise_logistic_loss(pos.float(), neg.float())
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            contribution = loss * (n / count)
            loss_sum += float(contribution.detach())
            (scaler.scale(contribution) if scaler is not None else contribution).backward()
        if scaler is not None:
            scaler.unscale_(optimizer)
        finite = all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.score.parameters())
        if finite:
            norm = float(torch.nn.utils.clip_grad_norm_(model.score.parameters(), max_norm=1.0,
                                                       error_if_nonfinite=True))
        elif scaler is None:
            raise ValueError("Nonfinite head gradients without AMP scaler")
        else:
            norm = None  # scaler's recorded found_inf decides skip; do not clip NaNs.
        if scaler is None:
            optimizer.step()
        else:
            scaler.step(optimizer)
            scaler.update()
        if len(calls) > 1 or (not finite and calls):
            raise RuntimeError("Optimizer/scaler violated update contract")
        return bool(calls), loss_sum, norm
    finally:
        handle.remove()
        optimizer.zero_grad(set_to_none=True)


class TrainingEngine:
    """Single-process fixed-successful-step trainer; checkpoints only after callbacks."""
    def __init__(self, model, dataset, *, seed, horizon=800, warmup_steps=40,
                 microbatch_size=8, effective_pairs=8, device="cpu", precision="float32",
                  num_workers=0, validation_steps=(200, 400, 600, 800), scaler=None,
                  max_consecutive_skips=8):
        validate_model_head(model)
        trainable = {id(p) for p in model.parameters() if p.requires_grad}
        if trainable != {id(p) for p in model.score.parameters()}:
            raise ValueError("Only the scalar head may be trainable")
        if (type(horizon) is not int or horizon <= 0 or type(warmup_steps) is not int or warmup_steps < 0 or
                type(microbatch_size) is not int or not 1 <= microbatch_size <= effective_pairs or
                effective_pairs != 8 or type(num_workers) is not int or num_workers < 0):
            raise ValueError("Invalid fixed-step training configuration")
        if device not in {"cpu", "cuda"} or precision not in {"float32", "float16"}:
            raise ValueError("Explicit CPU/CUDA device and float32/float16 precision required")
        if precision == "float16" and (device != "cuda" or scaler is None):
            raise ValueError("FP16 requires CUDA and an AMP scaler")
        if type(max_consecutive_skips) is not int or not 1 <= max_consecutive_skips <= 128:
            raise ValueError("Consecutive skipped-update safety budget must be in [1,128]")
        torch.use_deterministic_algorithms(True)
        self.max_consecutive_skips, self.consecutive_skips = max_consecutive_skips, 0
        self.model, self.dataset, self.device = model, dataset, device
        self.seed, self.horizon, self.warmup_steps = seed, horizon, warmup_steps
        self.microbatch_size, self.effective_pairs = microbatch_size, effective_pairs
        self.precision, self.num_workers, self.scaler = precision, num_workers, scaler
        self.validation_steps = tuple(validation_steps)
        if (tuple(sorted(set(self.validation_steps))) != self.validation_steps or
                any(type(s) is not int or not 0 < s <= horizon for s in self.validation_steps)):
            raise ValueError("Invalid validation schedule")
        self.cursor = PairCursor(len(dataset), seed)
        self.optimizer = torch.optim.AdamW(model.score.parameters(), lr=2e-5, weight_decay=0.01)
        self.scheduler = make_scheduler(self.optimizer, warmup_steps)
        self.global_step, self.attempted_updates = 0, 0
        self.validated_steps, self.events = [], []
        self.safe_boundary = True
        self.model.encoder.eval()

    def contract(self):
        return {"seed": self.seed, "horizon": self.horizon, "warmup_steps": self.warmup_steps,
                "microbatch_size": self.microbatch_size, "effective_pairs": self.effective_pairs,
                "device": self.device, "precision": self.precision, "num_workers": self.num_workers,
                "validation_steps": list(self.validation_steps), "dataset_size": len(self.dataset),
                             "max_consecutive_skips": self.max_consecutive_skips,
                "worker_policy": "seeded-pure-index-dataset-v1", "scaler": self.scaler is not None,
                "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                            "torch": str(torch.__version__), "cpu_threads": torch.get_num_threads(),
                            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}}

    def run_until(self, target_step=None, *, validate=None, on_event=None):
        target = self.horizon if target_step is None else target_step
        if type(target) is not int or not self.global_step <= target <= self.horizon or not self.safe_boundary:
            raise ValueError("Invalid stopping boundary")
        if self.validation_steps and validate is None:
            raise ValueError("Full validation callback required")
        if self.consecutive_skips >= self.max_consecutive_skips:
            raise RuntimeError("Consecutive AMP skipped-update budget exhausted; explicit review required")
        loader = DataLoader(_IndexDataset(self.dataset),
            batch_sampler=_Microbatches(self.cursor, self.microbatch_size, self.effective_pairs),
            num_workers=self.num_workers, persistent_workers=self.num_workers > 0,
            worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(self.seed),
            pin_memory=self.device == "cuda")
        iterator = iter(loader)
        try:
            while self.global_step < target:
                self.safe_boundary = False
                expected = self.cursor.take(self.effective_pairs)
                batches, indices = [], []
                for _ in range(0, self.effective_pairs, self.microbatch_size):
                    index, batch = next(iterator)
                    indices.extend(index.tolist())
                    batches.append(batch)
                if indices != expected:
                    raise RuntimeError("DataLoader order/cursor divergence")
                success, loss, norm = optimizer_update(self.model, self.optimizer, batches,
                    effective_pairs=self.effective_pairs, scaler=self.scaler,
                    device=self.device, precision=self.precision)
                self.attempted_updates += 1
                self.consecutive_skips = 0 if success else self.consecutive_skips + 1
                if success:
                    self.global_step += 1
                    self.scheduler.step()
                    if self.global_step in self.validation_steps:
                        validate(self.global_step)
                        self.validated_steps.append(self.global_step)
                event = {"attempt": self.attempted_updates, "success": success,
                         "successful_step": self.global_step, "pair_indices": indices,
                         "loss": loss, "gradient_norm": norm,
                         "lr": self.optimizer.param_groups[0]["lr"]}
                self.events.append(event)
                if on_event is not None:
                    on_event(event)
                self.model.encoder.eval()
                self.safe_boundary = True
                if self.consecutive_skips >= self.max_consecutive_skips:
                    raise RuntimeError(
                        f"Consecutive AMP skipped-update budget exhausted: "
                        f"{self.consecutive_skips}/{self.max_consecutive_skips} skips, "
                        f"{self.attempted_updates} attempts, "
                        f"{self.global_step} successful optimizer updates; "
                        "no automatic retry or scientific step advance"
                    )
        finally:
            # Prefetch is speculative. Discard it; only self.cursor is durable.
            del iterator
            del loader
        return self.events

    def state_dict(self):
        if (not self.safe_boundary or any(p.grad is not None for p in self.model.parameters()) or
                any(module.training for module in self.model.encoder.modules())):
            raise ValueError("Checkpoint only after an entire update/validation/log boundary")
        return copy.deepcopy({"boundary": "post-update-validation-log-v1", "contract": self.contract(),
            "global_step": self.global_step, "attempted_updates": self.attempted_updates,
            "validated_steps": self.validated_steps, "events": self.events,
            "optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict() if self.scaler is not None else None,
            "sampler": self.cursor.state_dict(), "rng": capture_rng(self.device)})

    def save(self, path, identity):
        return save_checkpoint(path, self.model, identity=identity, training_state=self.state_dict())

    def _validate_resume(self, state):
        required = {"boundary", "contract", "global_step", "attempted_updates", "validated_steps", "events",
                    "optimizer", "scheduler", "scaler", "sampler", "rng"}
        if not isinstance(state, dict) or set(state) != required:
            raise ValueError("Missing/incompatible resumable state")
        if state["boundary"] != "post-update-validation-log-v1" or state["contract"] != self.contract():
            raise ValueError("Unsafe boundary or incompatible resume configuration")
        step, attempts = state["global_step"], state["attempted_updates"]
        if type(step) is not int or not 0 <= step <= self.horizon or type(attempts) is not int or attempts < step:
            raise ValueError("Inconsistent successful/attempted updates")
        if state["validated_steps"] != [s for s in self.validation_steps if s <= step]:
            raise ValueError("Missing/duplicate full validation event")
        cursor = PairCursor.from_state(state["sampler"])
        if (cursor.size != len(self.dataset) or cursor.seed != self.seed or
                cursor.epoch * cursor.size + cursor.offset != attempts * self.effective_pairs):
            raise ValueError("Inconsistent sampler data cursor")
        events = state["events"]
        if not isinstance(events, list) or len(events) != attempts:
            raise ValueError("Missing attempt log")
        check_cursor, successes = PairCursor(len(self.dataset), self.seed), 0
        for number, event in enumerate(events, 1):
            if type(event.get("success")) is not bool:
                raise ValueError("Invalid success event")
            if (set(event) != {"attempt", "success", "successful_step", "pair_indices", "loss", "gradient_norm", "lr"} or
                    not isinstance(event["loss"], (int, float)) or not math.isfinite(event["loss"]) or
                    (event["gradient_norm"] is not None and
                     (not isinstance(event["gradient_norm"], (int, float)) or
                      not math.isfinite(event["gradient_norm"]) or event["gradient_norm"] < 0))):
                raise ValueError("Invalid/nonfinite attempt log")
            successes += int(event["success"])
            if event["lr"] != 2e-5 * warmup_factor(successes, self.warmup_steps):
                raise ValueError("Attempt log scheduler mismatch")
            if (event.get("attempt") != number or event.get("successful_step") != successes or
                    event.get("pair_indices") != check_cursor.take(self.effective_pairs)):
                raise ValueError("Inconsistent sample/order/step log")
        if successes != step:
            raise ValueError("Inconsistent successful step log")
        validate_rng(state["rng"], self.device)
        if (state["scaler"] is None) != (self.scaler is None):
            raise ValueError("Missing/incompatible AMP scaler")
        if self.scaler is not None:
            saved_scaler = state["scaler"]
            current_scaler = self.scaler.state_dict()
            if (not isinstance(saved_scaler, dict) or set(saved_scaler) != set(current_scaler) or
                    not {"scale", "growth_factor", "backoff_factor", "growth_interval", "_growth_tracker"} <= set(saved_scaler)):
                raise ValueError("Invalid AMP scaler schema")
            for key in ("growth_factor", "backoff_factor", "growth_interval"):
                if saved_scaler[key] != current_scaler[key]:
                    raise ValueError("AMP scaler policy mismatch")
            if (not isinstance(saved_scaler["scale"], (float, int)) or
                    not math.isfinite(saved_scaler["scale"]) or saved_scaler["scale"] <= 0 or
                    type(saved_scaler["_growth_tracker"]) is not int or
                    not 0 <= saved_scaler["_growth_tracker"] < saved_scaler["growth_interval"]):
                raise ValueError("Invalid AMP scale/growth state")
            probe = copy.deepcopy(self.scaler)
            try:
                probe.load_state_dict(state["scaler"])
            except Exception as error:
                raise ValueError("Invalid AMP scaler state") from error
        # Validate optimizer/scheduler against fresh contracts, before any live mutation.
        opt, sched = state["optimizer"], state["scheduler"]
        reference = self.optimizer.state_dict()
        if not isinstance(opt, dict) or set(opt) != {"state", "param_groups"} or len(opt["param_groups"]) != 1:
            raise ValueError("Invalid optimizer state")
        group, original = opt["param_groups"][0], reference["param_groups"][0]
        if set(group) != set(original) or any(group[k] != original[k] for k in group if k != "lr"):
            raise ValueError("Optimizer parameters/hyperparameters mismatch")
        lr = 2e-5 * warmup_factor(step, self.warmup_steps)
        if group["lr"] != lr or set(opt["state"]) != ({0, 1} if step else set()):
            raise ValueError("Optimizer step/LR mismatch")
        for index, param in enumerate(self.model.score.parameters()):
            if not step:
                continue
            value = opt["state"][index]
            if set(value) != {"step", "exp_avg", "exp_avg_sq"} or value["step"].item() != step:
                raise ValueError("Optimizer successful-step mismatch")
            for name in ["exp_avg", "exp_avg_sq"]:
                tensor = value[name]
                if tensor.shape != param.shape or tensor.dtype != param.dtype or not torch.isfinite(tensor).all():
                    raise ValueError("Invalid optimizer moment")
            if (value["exp_avg_sq"] < 0).any():
                raise ValueError("Negative Adam second moment")
        expected_scheduler = self.scheduler.state_dict()
        expected_scheduler.update(last_epoch=step, _step_count=step + 1, _last_lr=[lr])
        if sched != expected_scheduler:
            raise ValueError("Scheduler/successful-step mismatch")

    def resume(self, path, *, expected_identity, expected_manifest_sha256):
        if self.global_step or self.attempted_updates or not self.safe_boundary:
            raise ValueError("Resume requires a fresh engine")
        payload = read_checkpoint(path, expected_identity=expected_identity,
                                  expected_manifest_sha256=expected_manifest_sha256)
        state = payload["training_state"]
        try:
            self._validate_resume(state)
        except (KeyError, TypeError, AttributeError, RuntimeError, IndexError) as error:
            raise ValueError("Corrupt/inconsistent resume state") from error
        # All refusal checks above happen before applying any live state.
        self.model.score.load_state_dict(payload["head"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        if self.scaler is not None:
            self.scaler.load_state_dict(state["scaler"])
        self.global_step, self.attempted_updates = state["global_step"], state["attempted_updates"]
        self.validated_steps, self.events = state["validated_steps"], state["events"]
        self.consecutive_skips = 0
        for event in reversed(self.events):
            if event["success"]:
                break
            self.consecutive_skips += 1
        self.cursor = PairCursor.from_state(state["sampler"])
        restore_rng(state["rng"], self.device)
        self.model.encoder.eval()
