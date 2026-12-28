from dataclasses import replace

import pytest
import torch

from fixed_noise_diffusion.matched_tail import matched_tail_config, matched_tail_protocol
from fixed_noise_diffusion.persistence_noise import MATCHED_TAIL, ExposurePlan, ScheduledNoiseSampler, tensor_hash
from fixed_noise_diffusion.persistence_protocol import frozen_config, protocol


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_paired_prefix_tail_and_rng(seed):
    plan = ExposurePlan(MATCHED_TAIL, seed, epochs=100, draws_per_epoch=16, pool_size=4, image_shape=(1, 2, 2))
    global_rng = torch.get_rng_state()
    original = replace(plan, condition="refresh_10").sequence()
    sampler = ScheduledNoiseSampler(plan, torch.device("cpu"))
    split = 90 * plan.draws_per_epoch
    permutation = torch.randperm(split, generator=torch.Generator().manual_seed(300_000 + seed))
    assert torch.equal(sampler.sequence[:split], original[permutation])
    assert torch.equal(sampler.sequence[split:], original[split:])
    assert not torch.equal(sampler.sequence[:split], original[:split])
    assert torch.equal(sampler.sequence.bincount(), original.bincount())
    assert sampler.fingerprint()["refresh_sequence_sha256"] == tensor_hash(original)
    assert sampler.fingerprint()["tail_sha256"] == tensor_hash(original[split:])
    assert torch.equal(torch.get_rng_state(), global_rng)


def test_phase_support_and_boundary_recovery():
    plan = ExposurePlan(MATCHED_TAIL, 1, epochs=30, draws_per_epoch=16, pool_size=4, image_shape=(1, 2, 2))
    device = torch.device("cpu")
    sampler = ScheduledNoiseSampler(plan, device)
    for epoch in range(1, 21):
        sampler.begin_epoch(epoch)
        sampler.sample(16)
    assert sampler.fingerprint()["active_blocks"] == [0, 1]
    assert torch.equal(sampler.evaluation_sampler("current", 19).pool, sampler.bank[:8])
    assert sampler.evaluation_sampler("unseen", 19).pool.shape[0] == 8
    resumed = ScheduledNoiseSampler(plan, device)
    resumed.load_state_dict(sampler.state_dict())
    for epoch in range(21, 31):
        resumed.begin_epoch(epoch)
        sampler.begin_epoch(epoch)
        assert torch.equal(sampler.sample(16), resumed.sample(16))
    assert resumed.fingerprint()["active_blocks"] == [2]
    assert resumed.fingerprint() == sampler.fingerprint()
    assert torch.equal(resumed.evaluation_sampler("current", 19).pool, sampler.bank[8:12])
    assert resumed.evaluation_sampler("unseen", 19).pool.shape[0] == 4
    other = ScheduledNoiseSampler(replace(plan, condition="refresh_10"), device)
    with pytest.raises(ValueError, match="identity"):
        other.load_state_dict(sampler.state_dict())


def test_confirmation_config_matches_archived_training_settings():
    spec = protocol()
    original = frozen_config(spec, "refresh_10", 2, "/data", "cuda")
    hybrid = matched_tail_config(2, "/data")
    assert hybrid["data"] == original["data"]
    assert hybrid["diffusion"] == original["diffusion"]
    assert hybrid["model"] == original["model"]
    assert hybrid["training"] == {**original["training"], "checkpoint_epochs": sorted(spec["curve_epochs"] + [90, 91, 95, 99])}
    assert hybrid["persistence"]["condition"] == MATCHED_TAIL
    assert matched_tail_protocol()["endpoint_draws"] == spec["endpoint_draws"]
    assert hybrid["persistence"]["protocol"]["timestep_epochs"] == spec["timestep_epochs"]
    assert ExposurePlan(MATCHED_TAIL, 2).tail_start == 4_492_800
    with pytest.raises(ValueError):
        matched_tail_config(0, "/data")
    with pytest.raises(ValueError):
        frozen_config(spec, MATCHED_TAIL, 2, "/data", "cuda")


def test_resumed_smoke_is_identical_at_confirmation_endpoint(tmp_path):
    from fixed_noise_diffusion.matched_tail import run
    from fixed_noise_diffusion.persistence_train import train_run

    config = matched_tail_config(1, "unused", "cpu", smoke=True)
    full = train_run(config, tmp_path / "full")
    assert train_run(config, tmp_path / "resumed", stop_after_epoch=20) is None
    resumed = train_run(config, tmp_path / "resumed", resume=True)
    for key in ("fresh_losses", "current_losses", "initial_model_sha256", "noise", "evaluation_sha256"):
        assert full[key] == resumed[key]
    assert full["partition"] == "confirmation"
    assert len(full["fresh_losses"]) == 4
    run(config, tmp_path / "resumed", resume=True)
    assert (tmp_path / "resumed/endpoint.sha256.json").exists()
    run(config, tmp_path / "resumed")
    (tmp_path / "resumed/evaluation.csv").write_text("truncated")
    with pytest.raises(ValueError, match="evaluation"):
        run(config, tmp_path / "resumed")
