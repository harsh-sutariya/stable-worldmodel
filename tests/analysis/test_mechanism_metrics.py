import importlib.util
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    'mechanism_metrics',
    Path(__file__).resolve().parents[2]
    / 'scripts'
    / 'analysis'
    / 'mechanism_metrics.py',
)
mm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mm)


def _pusht_states(n, t, rng):
    s = np.zeros((n, t, 7))
    s[..., 0:2] = rng.uniform(0, 512, (n, t, 2))
    s[..., 4] = rng.uniform(-np.pi, np.pi, (n, t))
    return s


def test_pusht_error_success_threshold():
    a = np.zeros(7)
    b = np.zeros(7)
    b[0] = 19.0
    assert mm.physical_error('pusht', a, b) < 1
    b[0] = 21.0
    assert mm.physical_error('pusht', a, b) > 1


def test_pusht_angle_wraps():
    a, b = np.zeros(7), np.zeros(7)
    a[4], b[4] = np.pi - 0.01, -np.pi + 0.01
    assert mm.physical_error('pusht', a, b) < 0.2 / (np.pi / 9)


def test_latent_equal_to_state_gives_perfect_rank_correlation():
    rng = np.random.default_rng(0)
    S = np.cumsum(rng.normal(size=(30, 8, 7)), axis=1)
    Z = S[
        ..., [0, 1]
    ]  # latent is the state position, so distances rank like pos error
    S[..., 4] = 0
    out = mm.mechanism_metrics(Z, S, 'pusht')
    assert out['goal_spearman'] > 0.9


def test_random_latents_are_uncorrelated():
    rng = np.random.default_rng(0)
    S = _pusht_states(40, 8, rng)
    Z = rng.normal(size=(40, 8, 16))
    out = mm.mechanism_metrics(Z, S, 'pusht')
    assert abs(out['pair_spearman']) < 0.1


def test_straightness_line_vs_zigzag():
    line = np.cumsum(np.ones((5, 6, 3)), axis=1)
    assert mm.straightness(line) == pytest.approx(1.0)
    zig = line.copy()
    zig[:, 1::2] += 5
    assert mm.straightness(zig) < 0.6


def test_unknown_env():
    with pytest.raises(ValueError):
        mm.physical_error('nope', np.zeros(3), np.zeros(3))
