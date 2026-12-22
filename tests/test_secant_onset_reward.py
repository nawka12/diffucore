"""secant_onset_reward: the secant_anneal best-of-k pick on the onset-expanded grid."""
from __future__ import annotations

import pytest
import torch

from diffucore.sampling import samplers as K
from diffucore.sampling import schedules as S

from test_cogent3_reward import _Bb, _bundle, _gen, _model, _problem  # noqa: F401  (test helpers)

NAME = "secant_onset_reward"


def _setup(**over):
    target, x0 = _problem(7)
    kw = dict(model_type="flow", shift=3.0, eta_max=1.0, curvature=0.25)
    kw.update(over)
    return _model(target), x0, S.flow_table_schedule("beta_mix", 3.0, 24), kw


def _plain(model, x0, sigmas, kw, seed, callback=None):
    return K.sample_secant_onset(model, x0.clone(), sigmas, generator=torch.Generator().manual_seed(seed),
                                 callback=callback, **kw)


def _scorer_for(j):
    calls = []

    def score_fn(x, sigma):
        calls.append(sigma)
        return 5.0 if len(calls) - 1 == j else float(len(calls) % 3) * 0.1
    return score_fn


def test_registry_and_reward_samplers():
    fn = K.get_sampler(NAME)
    assert fn.func is K.sample_secant_onset_reward and fn.keywords == {"k": 6}
    assert K.REWARD_SAMPLERS[NAME] == 6
    assert "sample_secant_onset_reward" in K.__all__
    from diffucore.sampling import sample_secant_onset_reward
    assert sample_secant_onset_reward is K.sample_secant_onset_reward


@pytest.mark.parametrize("override", [dict(score_fn=None), dict(score_fn=lambda x, s: 1.0, k=1)])
def test_without_score_fn_it_is_plain_secant_onset(override):
    model, x0, sigmas, kw = _setup()
    override = {"k": 6, **override}
    info, idx = {}, []
    out = K.sample_secant_onset_reward(model, x0.clone(), sigmas, generator=torch.Generator().manual_seed(3),
                                       info=info, callback=lambda i, *a: idx.append(i), **override, **kw)
    ref = []
    plain = _plain(model, x0, sigmas, kw, 3, callback=lambda i, *a: ref.append(i))
    assert torch.equal(out, plain) and info == {} and idx == ref == list(range(len(sigmas) - 1))
    reg = K.get_sampler("secant_onset")
    assert torch.equal(plain, reg(model, x0.clone(), sigmas, generator=torch.Generator().manual_seed(3), **kw))


@pytest.mark.parametrize("j", [0, 2, 5])
def test_winner_equals_that_particle_run_alone_on_the_fine_grid(j):
    model, x0, sigmas, kw = _setup()
    seed, info = 1234, {}
    out = K.sample_secant_onset_reward(model, x0.clone(), sigmas, k=6, score_fn=_scorer_for(j),
                                       generator=torch.Generator().manual_seed(seed), info=info, **kw)
    assert info["pick"] == j and len(info["scores"]) == 6
    assert torch.equal(out, _plain(model, x0, sigmas, kw, K.reward_particle_seed(seed, j)))


def test_score_step_lands_on_an_original_grid_point_of_the_fine_grid():
    model, x0, sigmas, kw = _setup()
    fine, outer = K._expand_onset_sigmas(sigmas, 2, K.ONSET_SIGMA)
    info, seen = {}, []
    K.sample_secant_onset_reward(model, x0.clone(), sigmas, k=3, score_fn=lambda x, s: seen.append(s) or 0.0,
                                 generator=torch.Generator().manual_seed(1), info=info, **kw)
    i, i_fine = K.reward_score_index(sigmas), K.reward_score_index(fine)
    assert i_fine > i and info["score_step"] == i_fine
    assert fine[i_fine].item() == sigmas[i].item()
    assert outer[i_fine] == i and all(s == pytest.approx(float(sigmas[i])) for s in seen)


def test_callback_fires_once_per_original_step_per_particle():
    model, x0, sigmas, kw = _setup()
    idx = []
    K.sample_secant_onset_reward(model, x0.clone(), sigmas, k=4, score_fn=lambda x, s: 0.0,
                                 generator=torch.Generator().manual_seed(4),
                                 callback=lambda i, *a: idx.append(i), **kw)
    n, i = len(sigmas) - 1, K.reward_score_index(sigmas)
    assert idx == list(range(i)) * 4 + list(range(i, n))


# ── pipeline wiring (fake backbone, CPU) ───────────────────────────────

def test_pipeline_forces_the_band_scores_k_particles_and_counts_progress_exactly(monkeypatch):
    from diffucore.pipelines import _anima
    from diffucore.pipelines._anima import _ANIMA_SAMPLERS, _FLOW_AWARE_SAMPLERS, _onset_lowres_sigma
    assert NAME in _ANIMA_SAMPLERS and NAME in _FLOW_AWARE_SAMPLERS
    assert _onset_lowres_sigma(NAME, 0.0, True) == 0.9 and _onset_lowres_sigma(NAME, 0.0, False) == 0.9
    scores = []

    def reward(img):
        scores.append(float(img.mean()))
        return torch.tensor([scores[-1]])

    seen = []
    bb, _, info = _gen(monkeypatch, NAME, reward, progress_callback=lambda n, t: seen.append((n, t)))
    sig = _anima.flow_table_schedule("pump_taper", 3.0, 12, device="cpu", dtype=torch.float32)
    i = K.reward_score_index(sig)
    assert len(scores) == 6 and len(set(scores)) > 1
    assert info.reward["k"] == 6 and info.reward["scores"] == scores
    assert info.reward["pick"] == max(range(6), key=lambda j: (scores[j], -j))
    sizes = [hw for _, hw, _ in bb.calls]
    assert sizes[0] == (8, 8) and sizes[-1] == (16, 16) and sizes == sorted(sizes)
    steps = [n for n, _ in seen]
    assert steps == sorted(steps) and seen[-1] == (6 * i + 12 - i,) * 2 and len({t for _, t in seen}) == 1


def test_pipeline_winner_zero_matches_plain_secant_onset(monkeypatch):
    _, plain, _ = _gen(monkeypatch, "secant_onset")
    vals = iter([10.0] + [0.0] * 20)
    _, out, info = _gen(monkeypatch, NAME, lambda img: torch.tensor([next(vals)]))
    assert info.reward["pick"] == 0 and torch.equal(out, plain)


def test_pipeline_without_reward_fn_is_plain_secant_onset_with_its_band(monkeypatch):
    bb, out, info = _gen(monkeypatch, NAME)
    bb2, out2, _ = _gen(monkeypatch, "secant_onset")
    assert info.reward is None and torch.equal(out, out2)
    assert [c[:2] for c in bb.calls] == [c[:2] for c in bb2.calls]
    assert (8, 8) in {hw for _, hw, _ in bb.calls}
    _, out3, info3 = _gen(monkeypatch, NAME, lambda img: torch.tensor([0.0]), forecast_ratio=0.3)
    assert info3.reward["k"] == 6 and torch.isfinite(out3).all()


def test_pipeline_curvature_and_eta_max_reach_the_sampler(monkeypatch):
    got = {}
    real = K.get_sampler

    def spy(name):
        fn = real(name)
        return lambda *a, **kw: got.update(kw) or fn(*a, **kw)
    monkeypatch.setattr("diffucore.pipelines._anima.get_sampler", spy)
    _gen(monkeypatch, NAME, lambda img: torch.tensor([0.0]), curvature=0.7, eta_max=0.4)
    assert got["curvature"] == 0.7 and got["eta_max"] == 0.4 and "gate_reduce" not in got
    assert got["model_type"] == "flow" and "score_fn" in got and "info" in got
