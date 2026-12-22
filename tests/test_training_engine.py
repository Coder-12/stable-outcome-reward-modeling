"""Declared CPU tolerances: FP32 accumulated gradients/updates atol=2e-7,
rtol=2e-6; identical execution resumed at a safe boundary is bit-exact.
No pretrained weights, corpus content, CUDA queries or research training.
"""
import copy
import json
import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, default_collate

from src.models.orm_scorer import ORMScorer
from src.losses.pairwise_loss import pairwise_logistic_loss
from src.utils.checkpoint import canonical, file_sha256, source_identity
from src.utils.training_utils import (PairCursor, TrainingEngine, capture_rng, optimizer_update,
                                      restore_rng, set_seed)
from src.utils.revision_pin import OPT_MODEL_ID, OPT_REVISION
from test_checkpoint import identity, rewrite

ATOL, RTOL = 2e-7, 2e-6


@pytest.fixture(autouse=True)
def single_cpu_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


class SyntheticEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=2048)
        self.table = nn.Parameter(torch.randn(32, 2048, generator=torch.Generator().manual_seed(123)) * 0.1)
        self.dropout = nn.Dropout(0.9)

    def forward(self, input_ids, attention_mask):
        assert not self.training, "Frozen encoder entered training/dropout mode"
        return SimpleNamespace(last_hidden_state=self.dropout(self.table[input_ids]))


def make_model():
    with patch("src.models.orm_scorer.AutoModel.from_pretrained", return_value=SyntheticEncoder()):
        m = ORMScorer(OPT_MODEL_ID, revision=OPT_REVISION)
    m.encoder.requires_grad_(False)
    m.encoder.eval()
    return m


class Pairs(Dataset):
    def __init__(self, size=13):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, i):
        return {"chosen_input_ids": torch.tensor([0, 1 + i % 23]),
                "chosen_attention_mask": torch.tensor([0, 1]),
                "rejected_input_ids": torch.tensor([0, 1 + (i + 5) % 23]),
                "rejected_attention_mask": torch.tensor([0, 1])}


def engine(*, horizon=6, micro=3, workers=0, scaler=None, validation_steps=(2, 4, 6)):
    return TrainingEngine(make_model(), Pairs(), seed=42, horizon=horizon, warmup_steps=2,
                          microbatch_size=micro, num_workers=workers,
                          validation_steps=validation_steps, scaler=scaler)


def assert_tree_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_tree_equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert type(a) == type(b) and len(a) == len(b)
        for x, y in zip(a, b):
            assert_tree_equal(x, y)
    else:
        assert a == b


@pytest.mark.parametrize("micro", [1, 2, 3, 5])
def test_accumulation_matches_independent_full_batch_gradient_and_update(micro):
    set_seed(42)
    full = make_model()
    accumulated = copy.deepcopy(full)
    dataset = Pairs(8)
    batch = default_collate([dataset[i] for i in range(8)])
    ref_opt = torch.optim.AdamW(full.score.parameters(), lr=2e-5, weight_decay=0.01)
    opt = torch.optim.AdamW(accumulated.score.parameters(), lr=2e-5, weight_decay=0.01)
    # Independent reference: one mean over the whole effective pair batch.
    full.train()
    full.encoder.eval()
    loss = pairwise_logistic_loss(full(batch["chosen_input_ids"], batch["chosen_attention_mask"]),
                                  full(batch["rejected_input_ids"], batch["rejected_attention_mask"]))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(full.score.parameters(), 1.0)
    reference_grad = [p.grad.clone() for p in full.score.parameters()]
    observed = []
    handle = opt.register_step_pre_hook(lambda *args, **kwargs: observed.extend(
        [p.grad.clone() for p in accumulated.score.parameters()]))
    pieces = [default_collate([dataset[i] for i in range(start, min(start + micro, 8))])
              for start in range(0, 8, micro)]
    success, value, _ = optimizer_update(accumulated, opt, pieces)
    ref_opt.step()
    handle.remove()
    assert success and value == pytest.approx(float(loss.detach()), abs=ATOL, rel=RTOL)
    for a, b in zip(observed, reference_grad):
        torch.testing.assert_close(a, b, atol=ATOL, rtol=RTOL)
    for a, b in zip(full.score.parameters(), accumulated.score.parameters()):
        torch.testing.assert_close(a, b, atol=ATOL, rtol=RTOL)
    assert all(p.grad is None for p in accumulated.parameters())


def test_real_cpu_gradscaler_overflow_does_not_advance_step_scheduler_or_validation():
    set_seed(42)
    scaler = torch.amp.GradScaler("cpu", init_scale=256.0, growth_interval=2)
    e = engine(horizon=2, validation_steps=(1, 2), scaler=scaler)
    force = [True]
    before = copy.deepcopy(e.model.score.state_dict())
    initial_sched = copy.deepcopy(e.scheduler.state_dict())
    hook = e.model.score.weight.register_hook(lambda grad: torch.full_like(grad, float("inf")) if force[0] else grad)
    stages, valid = [], []
    # Observe ordering around real CPU GradScaler; no mocked step return values.
    unscale, step, update = scaler.unscale_, scaler.step, scaler.update
    scaler.unscale_ = lambda opt: (stages.append("unscale"), unscale(opt))[1]
    scaler.step = lambda opt: (stages.append("step"), step(opt))[1]
    scaler.update = lambda: (stages.append("update"), update())[1]

    def event(row):
        if row["attempt"] == 1:
            assert not row["success"] and e.global_step == 0 and not valid
            assert_tree_equal(e.scheduler.state_dict(), initial_sched)
            assert_tree_equal(e.model.score.state_dict(), before)
            assert scaler.get_scale() == 128.0
            assert all(p.grad is None for p in e.model.parameters())
            force[0] = False
    e.run_until(validate=valid.append, on_event=event)
    hook.remove()
    assert e.global_step == 2 and e.attempted_updates == 3
    assert valid == [1, 2]
    assert [x["successful_step"] for x in e.events] == [0, 1, 2]
    assert stages == ["unscale", "step", "update"] * 3
    assert e.scheduler.last_epoch == 2
    assert e.cursor.epoch * 13 + e.cursor.offset == 24


def test_locked_800_successful_updates_and_full_validation_schedule():
    set_seed(42)
    e = engine(horizon=800, micro=8, validation_steps=(200, 400, 600, 800))
    validations = []
    e.run_until(validate=validations.append)
    assert e.global_step == e.attempted_updates == 800
    assert e.scheduler.last_epoch == 800
    assert validations == [200, 400, 600, 800]
    assert [x["successful_step"] for x in e.events] == list(range(1, 801))
    old = copy.deepcopy(e.model.state_dict())
    e.run_until(800, validate=validations.append)
    assert_tree_equal(old, e.model.state_dict())
    with pytest.raises(ValueError):
        e.run_until(801, validate=validations.append)


@pytest.mark.parametrize("workers", [0, 2])
def test_interrupted_resume_is_bit_exact_including_prefetch_order_rng_and_logs(tmp_path, workers):
    def run(e, stop=None, draws=None):
        def event(row):
            draws.append((random.random(), float(np.random.random()), float(torch.rand(()))))
        e.run_until(stop, validate=lambda step: None, on_event=event)
    set_seed(42)
    whole = engine(workers=workers)
    whole_draws = []
    run(whole, draws=whole_draws)
    expected_rng = capture_rng("cpu")
    set_seed(42)
    interrupted = engine(workers=workers)
    resumed_draws = []
    run(interrupted, 3, resumed_draws)
    digest = interrupted.save(tmp_path / "boundary", identity())
    # Deliberately disturb every RNG and model initialization before restoration.
    random.random(); np.random.random(); torch.rand(100)
    resumed = engine(workers=workers)
    resumed.resume(tmp_path / "boundary", expected_identity=identity(), expected_manifest_sha256=digest)
    run(resumed, draws=resumed_draws)
    assert_tree_equal(whole.model.state_dict(), resumed.model.state_dict())
    assert_tree_equal(whole.state_dict(), resumed.state_dict())
    assert_tree_equal(expected_rng, capture_rng("cpu"))
    assert whole_draws == resumed_draws
    assert whole.events == resumed.events
    # Full epochs have no duplication/omission; repeats begin only in next epoch.
    presentations = [i for event in whole.events for i in event["pair_indices"]]
    for start in range(0, len(presentations) - 12, 13):
        assert sorted(presentations[start:start + 13]) == list(range(13))


def test_real_scaler_resume_after_overflow_is_exact(tmp_path):
    def make():
        return engine(scaler=torch.amp.GradScaler("cpu", init_scale=256, growth_interval=2))
    def first_skip(e, target):
        force = [True]
        hook = e.model.score.weight.register_hook(lambda grad: grad * float("inf") if force[0] else grad)
        e.run_until(target, validate=lambda step: None, on_event=lambda row: force.__setitem__(0, False))
        hook.remove()
    set_seed(42)
    full = make()
    first_skip(full, 6)
    set_seed(42)
    part = make()
    first_skip(part, 3)
    digest = part.save(tmp_path / "scaled", identity())
    resumed = make()
    resumed.resume(tmp_path / "scaled", expected_identity=identity(), expected_manifest_sha256=digest)
    resumed.run_until(validate=lambda step: None)
    assert_tree_equal(full.state_dict(), resumed.state_dict())
    assert_tree_equal(full.model.state_dict(), resumed.model.state_dict())


@pytest.mark.parametrize("change", [
    lambda s: s.update(global_step=99),
    lambda s: s.update(attempted_updates=0),
    lambda s: s["sampler"].update(offset=0),
    lambda s: s.update(validated_steps=[]),
    lambda s: s["scheduler"].update(last_epoch=0),
    lambda s: s["optimizer"]["param_groups"][0].update(lr=9.0),
    lambda s: s["optimizer"]["state"][0]["step"].fill_(0),
    lambda s: s["optimizer"]["state"][0]["exp_avg_sq"].fill_(-1),
    lambda s: s["contract"].update(microbatch_size=2),
    lambda s: s.update(boundary="mid-accumulation"),
    lambda s: s.pop("rng"),
    lambda s: s["events"][0].update(pair_indices=[0] * 8),
    lambda s: s.update(scaler={"scale": 1.0}),
])
def test_inconsistent_resume_refused_before_live_mutation(tmp_path, change):
    e = engine()
    e.run_until(2, validate=lambda step: None)
    path = tmp_path / "resume"
    e.save(path, identity())
    digest = rewrite(path, state_change=lambda payload: change(payload["training_state"]))
    fresh = engine()
    before = copy.deepcopy(fresh.model.state_dict())
    with pytest.raises(ValueError):
        fresh.resume(path, expected_identity=identity(), expected_manifest_sha256=digest)
    assert_tree_equal(before, fresh.model.state_dict())
    assert fresh.global_step == 0 and fresh.attempted_updates == 0


def test_safe_boundary_frozen_encoder_and_optimizer_membership(tmp_path):
    set_seed(42)
    e = engine()
    frozen = copy.deepcopy(e.model.encoder.state_dict())
    e.run_until(2, validate=lambda step: None)
    assert_tree_equal(frozen, e.model.encoder.state_dict())
    assert not e.model.encoder.training
    assert all(p.grad is None and not p.requires_grad for p in e.model.encoder.parameters())
    assert {id(p) for group in e.optimizer.param_groups for p in group["params"]} == {id(p) for p in e.model.score.parameters()}
    e.safe_boundary = False
    with pytest.raises(ValueError, match="boundary"):
        e.save(tmp_path / "unsafe", identity())
    m = make_model()
    m.encoder.requires_grad_(True)
    with pytest.raises(ValueError):
        TrainingEngine(m, Pairs(), seed=42)


def test_partial_effective_batch_and_missing_validation_rejected():
    m = make_model()
    opt = torch.optim.AdamW(m.score.parameters())
    with pytest.raises(ValueError, match="Incomplete"):
        optimizer_update(m, opt, [default_collate([Pairs()[0]])])
    with pytest.raises(ValueError, match="validation callback"):
        engine().run_until()


def test_full_validation_weighted_by_pairs_and_uncapped():
    from src.training.train_pairwise_orm import evaluate_pairwise
    m = make_model()
    dataset = Pairs(19)
    result = evaluate_pairwise(m, DataLoader(dataset, batch_size=7), "cpu")
    batch = default_collate([dataset[i] for i in range(len(dataset))])
    with torch.no_grad():
        margins = m(batch["chosen_input_ids"], batch["chosen_attention_mask"]) - m(batch["rejected_input_ids"], batch["rejected_attention_mask"])
    assert result[0] == int((margins > 0).sum()) / 19
    assert result[1] == pytest.approx(float(margins.double().mean()), abs=ATOL, rel=RTOL)
    with pytest.raises(ValueError, match="entire split"):
        evaluate_pairwise(m, DataLoader(dataset), "cpu", max_batches=10)


class SyntheticTokenizer:
    def __call__(self, text, **kwargs):
        assert kwargs["max_length"] == 512 and kwargs["padding"] == "max_length"
        return {"input_ids": torch.tensor([[0, int(text)]]), "attention_mask": torch.tensor([[0, 1]])}


def test_production_train_entrypoint_roundtrip_and_resumed_run(tmp_path):
    from src.training import train_pairwise_orm as module
    from src.utils.config_loader import load_config
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(str(root / "configs/pairwise_orm.yaml"))
    cfg["device"] = "cpu"
    cfg["data"]["num_workers"] = 0
    cfg["train"].update(max_steps=3, precision="float32", microbatch_size=2)
    cfg["train"]["save_dir"] = str(tmp_path / "full")
    for split, key in [("train", "train_path"), ("validation", "val_path")]:
        path = tmp_path / f"{split}.jsonl"
        path.write_text("".join(json.dumps({"chosen": str(1+i), "rejected": str(2+i)}) + "\n" for i in range(13)))
        cfg["data"][key] = str(path)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg))
    expected = identity()
    expected.update(source_sha256=source_identity(root), run_config=module.run_config(cfg),
        dataset_sha256={"train": file_sha256(cfg["data"]["train_path"]), "validation": file_sha256(cfg["data"]["val_path"])})
    provenance = tmp_path / "identity.json"
    provenance.write_bytes(canonical(expected))
    with patch.object(module.AutoTokenizer, "from_pretrained", return_value=SyntheticTokenizer()), patch.object(
            module, "ORMScorer", side_effect=lambda *a, **kw: make_model()):
        full = module.train(str(config), provenance=str(provenance))
        set_seed(42)
        part = TrainingEngine(make_model(), module.PairwiseORMDataset(cfg["data"]["train_path"], SyntheticTokenizer(), 512),
            seed=42, horizon=3, warmup_steps=40, microbatch_size=2, validation_steps=[])
        part.run_until(2)
        digest = part.save(tmp_path / "partial", expected)
        resumed = module.train(str(config), provenance=str(provenance), resume=str(tmp_path / "partial"),
            checkpoint_sha256=digest, run_dir=str(tmp_path / "resumed"))
    assert_tree_equal(full.model.state_dict(), resumed.model.state_dict())
    assert_tree_equal(full.state_dict(), resumed.state_dict())
    assert (tmp_path / "full/updates.jsonl").read_bytes() == (tmp_path / "resumed/updates.jsonl").read_bytes()
    assert {p.name for p in (tmp_path / "full/step_0003").iterdir()} == {"manifest.json", "state.pt"}


def test_confirmatory_loader_and_all_legacy_callers_refuse(tmp_path):
    from src.eval.utils_load_orm import load_orm
    from src.utils.checkpoint import save_checkpoint
    root = Path(__file__).resolve().parents[1]
    expected = identity()
    expected["source_sha256"] = source_identity(root)
    provenance = tmp_path / "identity.json"
    provenance.write_bytes(canonical(expected))
    m = make_model()
    digest = save_checkpoint(tmp_path / "head", m, identity=expected)
    kwargs = dict(base_model_revision=OPT_REVISION, tokenizer_revision=OPT_REVISION,
                  provenance=str(provenance), checkpoint_sha256=digest)
    with patch("src.eval.utils_load_orm.ORMScorer") as factory:
        with pytest.raises(ValueError, match="Confirmatory loading NO-GO"):
            load_orm(tmp_path / "head", OPT_MODEL_ID, "cpu", **kwargs)
        factory.assert_not_called()
    with patch("src.eval.utils_load_orm.ORMScorer", return_value=make_model()):
        loaded = load_orm(tmp_path / "head", OPT_MODEL_ID, "cpu", engineering_only=True, **kwargs)
    assert_tree_equal(m.score.state_dict(), loaded.score.state_dict())
    torch.save(m.state_dict(), tmp_path / "legacy.pt")
    with patch("src.eval.utils_load_orm.ORMScorer") as factory:
        with pytest.raises(ValueError, match="legacy/full-state"):
            load_orm(tmp_path / "legacy.pt", OPT_MODEL_ID, "cpu", engineering_only=True, **kwargs)
        factory.assert_not_called()


def test_unscale_clip_step_update_order_with_real_scaler_and_clipped_norm():
    from src.utils import training_utils as module
    m = make_model()
    opt = torch.optim.AdamW(m.score.parameters(), lr=2e-5, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cpu", init_scale=256)
    order = []
    unscale, step, update = scaler.unscale_, scaler.step, scaler.update
    scaler.unscale_ = lambda optimizer: (order.append("unscale"), unscale(optimizer))[1]
    scaler.step = lambda optimizer: (order.append("step"), step(optimizer))[1]
    scaler.update = lambda: (order.append("update"), update())[1]
    original_clip = torch.nn.utils.clip_grad_norm_
    def clip(*args, **kwargs):
        order.append("clip")
        assert kwargs["max_norm"] == 1.0
        return original_clip(*args, **kwargs)
    def before_step(*args, **kwargs):
        norm = torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in m.score.parameters()]))
        assert float(norm) <= 1.0 + 1e-6
    hook = opt.register_step_pre_hook(before_step)
    with patch.object(module.torch.nn.utils, "clip_grad_norm_", side_effect=clip):
        success, _, _ = optimizer_update(m, opt, [default_collate([Pairs()[i] for i in range(8)])], scaler=scaler)
    hook.remove()
    assert success and order == ["unscale", "clip", "step", "update"]


def test_engine_rejects_evaluation_only_head_for_resume(tmp_path):
    from src.utils.checkpoint import save_checkpoint
    e = engine()
    digest = save_checkpoint(tmp_path / "head", e.model, identity=identity())
    with pytest.raises(ValueError, match="resumable state"):
        e.resume(tmp_path / "head", expected_identity=identity(), expected_manifest_sha256=digest)


def test_wrong_source_identity_refused_by_production_loader_before_factory(tmp_path):
    from src.eval.utils_load_orm import load_orm
    from src.utils.checkpoint import save_checkpoint
    expected = identity()
    provenance = tmp_path / "identity.json"
    provenance.write_bytes(canonical(expected))
    digest = save_checkpoint(tmp_path / "head", make_model(), identity=expected)
    with patch("src.eval.utils_load_orm.ORMScorer") as factory:
        with pytest.raises(ValueError, match="executing source"):
            load_orm(tmp_path / "head", OPT_MODEL_ID, "cpu", base_model_revision=OPT_REVISION,
                     tokenizer_revision=OPT_REVISION, provenance=provenance,
                     checkpoint_sha256=digest, engineering_only=True)
        factory.assert_not_called()


def test_packager_preserves_digest_and_refuses_legacy(tmp_path):
    from src.utils import package_pairwise_orm as module
    from src.training.train_pairwise_orm import run_config
    from src.utils.config_loader import load_config
    from src.utils.checkpoint import save_checkpoint
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(str(root / "configs/pairwise_orm.yaml"))
    expected = identity()
    expected.update(source_sha256=source_identity(root), run_config=run_config(cfg))
    provenance = tmp_path / "identity.json"
    provenance.write_bytes(canonical(expected))
    path = tmp_path / "head"
    digest = save_checkpoint(path, make_model(), identity=expected)
    args = SimpleNamespace(config=str(root / "configs/pairwise_orm.yaml"), checkpoint=str(path),
        checkpoint_sha256=digest, provenance=str(provenance), output=str(tmp_path / "package"))
    assert module.main(args) == digest
    for name in ("manifest.json", "state.pt"):
        assert (path / name).read_bytes() == (tmp_path / "package" / name).read_bytes()
    with pytest.raises(FileExistsError):
        module.main(args)
    torch.save(make_model().state_dict(), tmp_path / "legacy.pt")
    args.checkpoint, args.output = str(tmp_path / "legacy.pt"), str(tmp_path / "legacy_package")
    with pytest.raises(ValueError, match="legacy/full-state"):
        module.main(args)
    assert not Path(args.output).exists()


def test_no_production_full_state_load_or_save_bypasses():
    import ast
    root = Path(__file__).resolve().parents[1]
    for path in (root / "src").rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr == "load_state_dict" and isinstance(node.func.value, ast.Name):
                assert node.func.value.id != "model", path
            if node.func.attr == "state_dict" and isinstance(node.func.value, ast.Name):
                assert node.func.value.id != "model", path
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "torch" and node.func.attr == "load":
                assert path.name == "checkpoint.py"
                assert any(kw.arg == "weights_only" and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in node.keywords)


@pytest.mark.parametrize("field,value", [
    ("lr", 3e-5), ("weight_decay", 0.1), ("effective_pairs", 7),
    ("microbatch_size", 3), ("warmup_steps", 50), ("max_steps", 0), ("max_steps", 801),
])
def test_locked_config_deviations_refused(field, value):
    from src.training.train_pairwise_orm import validate_config
    from src.utils.config_loader import load_config
    cfg = load_config(str(Path(__file__).resolve().parents[1] / "configs/pairwise_orm.yaml"))
    cfg["train"][field] = value
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_locked_config_rejects_old_partial_validation_and_early_stop():
    from src.training.train_pairwise_orm import validate_config
    from src.utils.config_loader import load_config
    cfg = load_config(str(Path(__file__).resolve().parents[1] / "configs/pairwise_orm.yaml"))
    cfg["eval"] = {"max_val_batches": 10, "early_stop_margin": 0.7}
    with pytest.raises(ValueError):
        validate_config(cfg)


@pytest.mark.parametrize("field,value", [("scale", float("nan")), ("scale", 0.0),
    ("growth_interval", 999), ("_growth_tracker", -1)])
def test_corrupt_amp_resume_state_fails_closed(tmp_path, field, value):
    def make():
        return engine(scaler=torch.amp.GradScaler("cpu", init_scale=256, growth_interval=2))
    original = make()
    original.run_until(2, validate=lambda step: None)
    path = tmp_path / "head"
    original.save(path, identity())
    digest = rewrite(path, state_change=lambda p: p["training_state"]["scaler"].update({field: value}))
    with pytest.raises(ValueError, match="AMP"):
        make().resume(path, expected_identity=identity(), expected_manifest_sha256=digest)


def test_checkpoint_refuses_encoder_dropout_mode(tmp_path):
    e = engine()
    e.model.train()
    with pytest.raises(ValueError, match="boundary"):
        e.save(tmp_path / "unsafe", identity())
    # Production engine repairs the conventional model.train() transition.
    e.run_until(2, validate=lambda step: None)
    assert not any(module.training for module in e.model.encoder.modules())
    e.save(tmp_path / "safe", identity())


def test_nonfinite_resume_logs_refused(tmp_path):
    e = engine()
    e.run_until(2, validate=lambda step: None)
    path = tmp_path / "head"
    e.save(path, identity())
    digest = rewrite(path, state_change=lambda p: p["training_state"]["events"][0].update(loss=float("nan")))
    with pytest.raises(ValueError, match="nonfinite attempt log"):
        engine().resume(path, expected_identity=identity(), expected_manifest_sha256=digest)
