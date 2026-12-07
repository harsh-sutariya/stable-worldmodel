"""Distribution of the AGIR gate on a state-only HDF5 dataset.

The gate is ``exp(-||a_{t+1} - a_t||_2 / sigma_act)`` between consecutive
frame-skip action blocks, with actions z-scored per raw column. If the gate is
near zero almost everywhere, the gated speed penalty is effectively off in that
environment, whatever ``loss.agir.weight`` says.

Assumption: blocks are ``frameskip`` raw actions concatenated, z-scored per raw
column before blocking. Check this against the training pipeline before relying
on the numbers.

Example:
    uv run python scripts/analysis/gate_stats.py ~/.stable_worldmodel/datasets/pusht_state.h5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


def gate_stats(
    path: Path,
    frameskip: int = 5,
    num_steps: int = 4,
    sigma_act: float = 1.0,
    num_episodes: int = 2000,
    seed: int = 0,
) -> dict:
    with h5py.File(path, 'r') as f:
        action = f['action'][:]
        ep_len = f['ep_len'][:]
        ep_offset = f['ep_offset'][:]
    action = np.nan_to_num(action.reshape(len(action), -1).astype(np.float64))
    z = (action - action.mean(0)) / (action.std(0) + 1e-8)

    rng = np.random.default_rng(seed)
    span = frameskip * num_steps
    diffs = []
    for ep in rng.choice(
        len(ep_len), size=min(num_episodes, len(ep_len)), replace=False
    ):
        start, length = int(ep_offset[ep]), int(ep_len[ep])
        if length < span:
            continue
        s = start + int(rng.integers(0, length - span + 1))
        blocks = z[s : s + span].reshape(num_steps, -1)
        diffs.append(np.linalg.norm(blocks[1:] - blocks[:-1], axis=-1))
    d = np.concatenate(diffs)
    gate = np.exp(-d / sigma_act)
    pct = (5, 25, 50, 75, 95)
    return {
        'action_dim': int(action.shape[1]),
        'block_dim': int(frameskip * action.shape[1]),
        'n_diffs': int(len(d)),
        'delta_a_pct': dict(zip(pct, np.percentile(d, pct).round(3).tolist())),
        'gate_mean': round(float(gate.mean()), 4),
        'gate_pct': dict(
            zip(
                (5, 50, 95), np.percentile(gate, (5, 50, 95)).round(4).tolist()
            )
        ),
        'frac_gate_above_0.1': round(float((gate > 0.1).mean()), 3),
        'median_delta_a': round(float(np.median(d)), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('path', type=Path, help='state-only HDF5 dataset')
    parser.add_argument('--frameskip', type=int, default=5)
    parser.add_argument('--num-steps', type=int, default=4)
    parser.add_argument('--sigma-act', type=float, default=1.0)
    parser.add_argument('--num-episodes', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    stats = gate_stats(
        args.path.expanduser(),
        args.frameskip,
        args.num_steps,
        args.sigma_act,
        args.num_episodes,
        args.seed,
    )
    print(args.path.name)
    for key, value in stats.items():
        print(f'  {key}: {value}')


if __name__ == '__main__':
    main()
