#!/usr/bin/env python3
"""Mechanism metrics for the AGIR paper: does latent distance track physical distance?

Offline metrics on encoded dataset windows. Pure functions on arrays (testable without a model),
plus a CLI that encodes windows from a pixel dataset with a checkpoint.

Metrics (Z: (N, T, D) latents, S: (N, T, d) physical states)
- ``goal_spearman``: Spearman between latent distance ||z_i - z_goal|| and physical error to the
  goal, over frames of one window. This is the offline form of "cost vs physical error": the cost
  CEM minimises is exactly the latent distance to the goal latent. Reported as the mean over windows.
- ``pair_spearman``: the same over random frame pairs from different windows (global geometry).
- ``straightness``: chord / path length per window (1 is a straight line).
- ``step_cv``: coefficient of variation of the latent step size ||z_{t+1} - z_t||.
- ``step_ratio``: median step size over the median distance between random frames. Scale free, so
  it compares models whose latents have different norms.

Physical error per env (``physical_error``): PushT is max(block position error / 20 px,
block angle error / (pi/9)), so error < 1 is the success condition. The other envs use the
Euclidean distance on the goal-relevant coordinates.

The online metrics (normalised regret over sampled action sequences executed in the env) need the
env and are in a separate script.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats as sp_stats

ROOT = Path(__file__).resolve().parents[2]

# State column layouts: which columns hold the goal-relevant coordinates.
PUSHT_BLOCK_XY = (0, 1)
PUSHT_BLOCK_ANGLE = 4
CUBE_BLOCK_XYZ = slice(
    0, 3
)  # privileged block position columns when stored separately
TWOROOM_AGENT_XY = slice(0, 2)


def physical_error(env, s_a, s_b):
    """Physical distance between states, shape (..., d) -> (...). Units are env specific."""
    s_a, s_b = (
        np.asarray(s_a, dtype=np.float64),
        np.asarray(s_b, dtype=np.float64),
    )
    if env == 'pusht':
        pos = np.linalg.norm(
            s_a[..., list(PUSHT_BLOCK_XY)] - s_b[..., list(PUSHT_BLOCK_XY)],
            axis=-1,
        )
        ang = np.abs(s_a[..., PUSHT_BLOCK_ANGLE] - s_b[..., PUSHT_BLOCK_ANGLE])
        ang = np.minimum(ang, 2 * np.pi - ang)  # wrap to [0, pi]
        return np.maximum(pos / 20.0, ang / (np.pi / 9.0))
    if env == 'tworoom':
        return np.linalg.norm(
            s_a[..., TWOROOM_AGENT_XY] - s_b[..., TWOROOM_AGENT_XY], axis=-1
        )
    if env == 'cube':
        return np.linalg.norm(
            s_a[..., CUBE_BLOCK_XYZ] - s_b[..., CUBE_BLOCK_XYZ], axis=-1
        )
    raise ValueError(f'unknown env {env!r}')


def _spearman(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(sp_stats.spearmanr(x, y).statistic)


def goal_spearman(Z, S, env):
    """Mean over windows of Spearman(latent distance to last frame, physical error to last frame)."""
    vals = []
    for z, s in zip(Z, S):
        d_lat = np.linalg.norm(z[:-1] - z[-1], axis=-1)
        d_phys = physical_error(env, s[:-1], s[-1])
        vals.append(_spearman(d_lat, d_phys))
    vals = np.array(vals)
    return float(np.nanmean(vals)), float(
        np.nanstd(vals) / np.sqrt(np.isfinite(vals).sum())
    )


def pair_spearman(Z, S, env, num_pairs=20000, seed=0):
    """Spearman over random frame pairs drawn from different windows."""
    rng = np.random.default_rng(seed)
    n, t = Z.shape[:2]
    i, j = rng.integers(0, n, num_pairs), rng.integers(0, n, num_pairs)
    ti, tj = rng.integers(0, t, num_pairs), rng.integers(0, t, num_pairs)
    keep = i != j
    i, j, ti, tj = i[keep], j[keep], ti[keep], tj[keep]
    d_lat = np.linalg.norm(Z[i, ti] - Z[j, tj], axis=-1)
    return _spearman(d_lat, physical_error(env, S[i, ti], S[j, tj]))


def straightness(Z):
    """Per-window chord / path length, averaged. 1 is straight."""
    step = np.linalg.norm(np.diff(Z, axis=1), axis=-1)
    chord = np.linalg.norm(Z[:, -1] - Z[:, 0], axis=-1)
    return float(np.mean(chord / (step.sum(axis=1) + 1e-12)))


def step_stats(Z, num_pairs=20000, seed=0):
    step = np.linalg.norm(np.diff(Z, axis=1), axis=-1).ravel()
    rng = np.random.default_rng(seed)
    n, t = Z.shape[:2]
    i, j = rng.integers(0, n, num_pairs), rng.integers(0, n, num_pairs)
    ti, tj = rng.integers(0, t, num_pairs), rng.integers(0, t, num_pairs)
    far = np.linalg.norm(Z[i, ti] - Z[j, tj], axis=-1)
    return {
        'step_cv': float(step.std() / (step.mean() + 1e-12)),
        'step_ratio': float(np.median(step) / (np.median(far) + 1e-12)),
    }


def mechanism_metrics(Z, S, env, seed=0):
    Z, S = np.asarray(Z, dtype=np.float64), np.asarray(S, dtype=np.float64)
    gs, gs_se = goal_spearman(Z, S, env)
    return {
        'goal_spearman': gs,
        'goal_spearman_se': gs_se,
        'pair_spearman': pair_spearman(Z, S, env, seed=seed),
        'straightness': straightness(Z),
        **step_stats(Z, seed=seed),
        'num_windows': int(len(Z)),
    }


def heldout_episodes(episode_ids, train_frac, seed):
    """The episodes ``scripts/train/lewm.py`` holds out under ``split_by_episode=true``.

    Same permutation as there and in ``scripts/plan/eval_wm.py``; ``tests/plan/test_heldout_eval.py`` pins them.
    """
    uniq = np.unique(episode_ids)
    perm = np.random.default_rng(seed).permutation(uniq)
    return np.sort(perm[int(len(uniq) * train_frac) :])


# CLI: encode windows from a pixel dataset and report the metrics.


def encode_windows(
    ckpt,
    dataset,
    img_size,
    num_windows,
    window,
    frameskip,
    device,
    batch_size=32,
    render=None,
    heldout=None,
):
    """Encode dataset windows. ``render``: a render yaml (state-only dataset, frames drawn from the
    state rows as in training). ``heldout``: (train_split, split_seed), use only held-out episodes."""
    import stable_pretraining as spt
    import torch

    import stable_worldmodel as swm
    from stable_worldmodel.wm.utils import load_pretrained

    model = load_pretrained(ckpt).to(device).eval()
    stats = spt.data.dataset_stats.ImageNet
    ds = swm.data.load_dataset(
        dataset,
        num_steps=window,
        frameskip=frameskip,
        keys_to_load=['state'] if render else ['pixels', 'state'],
    )
    draw = None
    if render:
        from omegaconf import OmegaConf

        from stable_worldmodel.data.state_render import StatePixels

        rc = OmegaConf.to_container(
            OmegaConf.load(render).render, resolve=True
        )
        draw = StatePixels(
            rc['env'],
            img_size,
            stats['mean'],
            stats['std'],
            rc.get('size', 224),
        )
    else:
        ds.transform = spt.data.transforms.Compose(
            spt.data.transforms.ToImage(
                **stats, source='pixels', target='pixels'
            ),
            spt.data.transforms.Resize(
                img_size, source='pixels', target='pixels'
            ),
        )
    if heldout:
        eps = np.array([e for e, _ in ds.clip_indices])
        held = set(heldout_episodes(eps, *heldout).tolist())
        keep = [i for i, e in enumerate(eps.tolist()) if e in held]
        ds = torch.utils.data.Subset(ds, keep)
    gen = torch.Generator().manual_seed(
        0
    )  # fixed windows so models are compared on the same ones
    loader = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=True, generator=gen
    )
    zs, ss, n = [], [], 0
    with torch.no_grad():
        for batch in loader:
            px = (
                draw(batch['state'].to(device))
                if draw
                else batch['pixels'].to(device)
            )
            b, t = px.shape[:2]
            z = model.encode({'pixels': px})[
                'emb'
            ]  # projector output, what planning uses
            zs.append(z.float().cpu().numpy())
            ss.append(batch['state'].float().numpy())
            n += b
            if n >= num_windows:
                break
    return np.concatenate(zs)[:num_windows], np.concatenate(ss)[:num_windows]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--ckpt', required=True)
    p.add_argument('--dataset', required=True)
    p.add_argument(
        '--env', required=True, choices=['pusht', 'tworoom', 'cube']
    )
    p.add_argument('--img-size', type=int, default=56)
    p.add_argument('--num-windows', type=int, default=400)
    p.add_argument('--window', type=int, default=6)
    p.add_argument('--frameskip', type=int, default=5)
    p.add_argument('--device', default='cpu')
    p.add_argument('--out', type=Path)
    p.add_argument(
        '--render',
        type=Path,
        help='render yaml (scripts/train/config/render/*.yaml) for a state-only dataset',
    )
    p.add_argument(
        '--heldout',
        type=float,
        nargs=2,
        metavar=('TRAIN_SPLIT', 'SPLIT_SEED'),
        help='use only episodes held out of training',
    )
    a = p.parse_args()
    Z, S = encode_windows(
        a.ckpt,
        a.dataset,
        a.img_size,
        a.num_windows,
        a.window,
        a.frameskip,
        a.device,
        render=a.render,
        heldout=(a.heldout[0], int(a.heldout[1])) if a.heldout else None,
    )
    res = {
        'ckpt': a.ckpt,
        'dataset': a.dataset,
        'env': a.env,
        **mechanism_metrics(Z, S, a.env),
    }
    print(json.dumps(res, indent=2))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2))


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
    main()
