"""Post-Codex R1/R2 regression: macOS/Linux no-clobber and bounded AMP failures.

Offline, independent synthetic models/temporary paths; no OPT weights or research data.
"""
import copy
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from src.utils.checkpoint import (rename_directory_no_replace, save_checkpoint,
                                  read_checkpoint)
from src.utils.training_utils import TrainingEngine, set_seed
from test_checkpoint import identity, model
from test_training_engine import Pairs, make_model


def test_r1_existing_empty_directory_refused_without_mutation(tmp_path):
    m = model()
    destination = tmp_path / "existing-empty"
    destination.mkdir()
    with pytest.raises(FileExistsError):
        save_checkpoint(destination, m, identity=identity())
    assert destination.is_dir() and list(destination.iterdir()) == []
    assert not list(tmp_path.glob(".existing-empty-*"))


def test_r1_existing_directory_with_contents_refused_unchanged(tmp_path):
    destination = tmp_path / "existing-nonempty"
    destination.mkdir()
    (destination / "sentinel").write_text("DO NOT TOUCH")
    with pytest.raises(FileExistsError):
        save_checkpoint(destination, model(), identity=identity())
    assert (destination / "sentinel").read_text() == "DO NOT TOUCH"
    assert not list(tmp_path.glob(".existing-nonempty-*"))


@pytest.mark.parametrize("kind", ["file", "symlink"])
def test_r1_file_and_symlink_destination_never_overwritten(tmp_path, kind):
    destination = tmp_path / "occupied"
    if kind == "file":
        destination.write_text("DO NOT TOUCH")
    else:
        (tmp_path / "actual").mkdir()
        destination.symlink_to(tmp_path / "actual", target_is_directory=True)
    with pytest.raises(FileExistsError):
        save_checkpoint(destination, model(), identity=identity())
    if kind == "file":
        assert destination.read_text() == "DO NOT TOUCH"
    else:
        assert destination.is_symlink() and destination.resolve() == tmp_path / "actual"
    assert not list(tmp_path.glob(".occupied-*"))


def test_r1_created_exactly_at_publish_time_is_refused_without_clobber(tmp_path):
    destination = tmp_path / "race"
    real_publish = rename_directory_no_replace
    def conflict(source, target):
        assert Path(target) == destination
        destination.mkdir()  # after save_checkpoint checked its absence
        return real_publish(source, target)
    with patch("src.utils.checkpoint.rename_directory_no_replace", side_effect=conflict):
        with pytest.raises(FileExistsError):
            save_checkpoint(destination, model(), identity=identity())
    assert destination.exists() and list(destination.iterdir()) == []
    assert not list(tmp_path.glob(".race-*"))


def test_r1_normal_head_bundle_publishes_and_reloads_exactly(tmp_path):
    source = model()
    dest = tmp_path / "normal"
    digest = save_checkpoint(dest, source, identity=identity())
    state = read_checkpoint(dest, expected_identity=identity(), expected_manifest_sha256=digest)
    assert list(sorted(p.name for p in dest.iterdir())) == ["manifest.json", "state.pt"]
    assert set(state["head"]) == {"weight", "bias"}
    assert torch.equal(state["head"]["weight"], source.score.weight)
    with pytest.raises(FileExistsError):
        save_checkpoint(dest, source, identity=identity())


def test_r1_packaging_collision_during_publish_is_refused_without_clobber(tmp_path):
    from src.utils import package_pairwise_orm as package
    from src.utils.checkpoint import canonical, source_identity
    from src.utils.config_loader import load_config
    from src.training.train_pairwise_orm import run_config
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(str(root / "configs/pairwise_orm.yaml"))
    expected = identity()
    expected.update(source_sha256=source_identity(root), run_config=run_config(cfg))
    provenance = tmp_path / "identity.json"
    provenance.write_bytes(canonical(expected))
    checkpoint = tmp_path / "bundle"
    digest = save_checkpoint(checkpoint, model(), identity=expected)
    args = SimpleNamespace(config=str(root / "configs/pairwise_orm.yaml"),
                           checkpoint=str(checkpoint),
                           checkpoint_sha256=digest, provenance=str(provenance),
                           output=str(tmp_path / "packaged"))
    real = rename_directory_no_replace
    def conflict(src, dst):
        assert Path(dst) == Path(args.output)
        Path(dst).mkdir()
        return real(src, dst)
    with patch.object(package, "rename_directory_no_replace", side_effect=conflict):
        with pytest.raises(FileExistsError):
            package.main(args)
    assert Path(args.output).is_dir() and not list(Path(args.output).iterdir())
    assert not list(tmp_path.glob(".packaged-*"))


@pytest.mark.parametrize("invalid", [0, -1, 129, True, 1.5, None])
def test_r2_invalid_retry_cap_is_rejected(invalid):
    with pytest.raises(ValueError, match="skipped-update safety budget"):
        TrainingEngine(make_model(), Pairs(), seed=42, horizon=1, validation_steps=(1,),
                       max_consecutive_skips=invalid)


def test_r2_eight_persistent_real_amp_skips_abort_at_safe_boundary(tmp_path):
    set_seed(42)
    scaler = torch.amp.GradScaler("cpu", init_scale=256.0, growth_interval=2)
    e = TrainingEngine(make_model(), Pairs(), seed=42, horizon=1,
                       validation_steps=(1,), scaler=scaler, max_consecutive_skips=8)
    before = copy.deepcopy(e.model.score.state_dict())
    scheduler_before = copy.deepcopy(e.scheduler.state_dict())
    hook = e.model.score.weight.register_hook(lambda grad: torch.full_like(grad, float("inf")))
    validations = []
    try:
        with pytest.raises(RuntimeError, match="8/8 skips, 8 attempts, 0 successful"):
            e.run_until(validate=validations.append)
    finally:
        hook.remove()
    assert e.global_step == 0 and e.attempted_updates == e.consecutive_skips == 8
    assert not validations and e.validated_steps == []
    assert all(row["success"] is False and row["successful_step"] == 0 for row in e.events)
    assert e.safe_boundary is True and not e.model.encoder.training
    assert all(p.grad is None for p in e.model.parameters())
    assert e.scheduler.state_dict() == scheduler_before
    for name,tensor in before.items():
        torch.testing.assert_close(e.model.score.state_dict()[name],tensor,rtol=0,atol=0)
    with pytest.raises(RuntimeError,match="budget exhausted"):
        e.run_until(validate=validations.append)
    assert e.attempted_updates == 8
    # The forensic checkpoint is still valid at a *safe* boundary; resuming
    # from it cannot reset or bypass the exhausted budget.
    saved = tmp_path/"exhausted"
    digest = e.save(saved, identity())
    resumed = TrainingEngine(make_model(), Pairs(), seed=42, horizon=1,
                             validation_steps=(1,), scaler=torch.amp.GradScaler("cpu", init_scale=256.0, growth_interval=2),
                             max_consecutive_skips=8)
    resumed.resume(saved,expected_identity=identity(),expected_manifest_sha256=digest)
    assert resumed.consecutive_skips==8 and resumed.attempted_updates==8
    with pytest.raises(RuntimeError,match="budget exhausted"):
        resumed.run_until(validate=validations.append)


def test_r2_success_resets_skip_streak_and_preserves_successful_step_semantics():
    set_seed(42)
    scaler = torch.amp.GradScaler("cpu", init_scale=256.0, growth_interval=2)
    e = TrainingEngine(make_model(), Pairs(), seed=42, horizon=2,
                       validation_steps=(1,2), scaler=scaler, max_consecutive_skips=4)
    force=[True]
    hook=e.model.score.weight.register_hook(
        lambda grad: torch.full_like(grad, float("inf")) if force[0] else grad
    )
    validated=[]
    try:
        def after_event(event):
            if event["attempt"] in (3,7):
                force[0]=False
            elif event["attempt"]==4:
                force[0]=True
        e.run_until(validate=validated.append, on_event=after_event)
    finally:
        hook.remove()
    assert e.global_step==2 and e.attempted_updates==8 and e.consecutive_skips==0
    assert [row["success"] for row in e.events]==[False,False,False,True,False,False,False,True]
    assert validated==[1,2] and e.scheduler.last_epoch==2


def test_r2_production_config_explicit_provisional_budget():
    from src.utils.config_loader import load_config
    from src.training.train_pairwise_orm import validate_config
    root=Path(__file__).resolve().parents[1]
    cfg=load_config(str(root/"configs/pairwise_orm.yaml"))
    assert cfg["train"]["max_consecutive_skips"]==8
    validate_config(cfg)
    cfg["train"]["max_consecutive_skips"]=0
    with pytest.raises(ValueError,match="skipped-update safety budget"):
        validate_config(cfg)
