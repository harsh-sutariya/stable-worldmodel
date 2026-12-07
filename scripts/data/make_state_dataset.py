"""Make a state-only HDF5 dataset from a stable-worldmodel dataset (HDF5 or Lance): every column except the pixels.

Frames are then drawn from the state rows by stable-envs (`render=stable_envs_*`), so the dataset keeps no
pixels (TwoRoom: 12 GB -> about 80 MB). Optionally concatenates columns into one `state` column, which is what
the renderer's `render.state_column` reads.

    uv run python scripts/data/make_state_dataset.py ~/.stable_worldmodel/datasets/tworoom.h5 \
        ~/.stable_worldmodel/datasets/tworoom_state.h5 --state pos_agent pos_target

A Lance source needs `--keep` (the columns to copy; string and binary columns are never copied):

    uv run python scripts/data/make_state_dataset.py <ogb_cube_single.lance> cube_state.h5 \
        --keep action observation qpos qvel privileged_block_0_pos privileged_block_0_quat --state qpos
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  registers the compression filters of the source file
import numpy as np
import pyarrow as pa


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('src')
    p.add_argument('dst')
    p.add_argument(
        '--state',
        nargs='+',
        default=None,
        help='columns to concatenate (in order) into a new `state` column',
    )
    p.add_argument(
        '--drop', nargs='*', default=[], help='extra columns to leave out'
    )
    p.add_argument(
        '--keep', nargs='*', default=None, help='columns to copy (Lance)'
    )
    a = p.parse_args()
    src, dst = Path(a.src).expanduser(), Path(a.dst).expanduser()
    if src.suffix == '.lance':
        return from_lance(src, dst, a)
    with h5py.File(src, 'r') as fi, h5py.File(dst, 'w') as fo:
        rows = int(fi['ep_len'][:].sum())
        for key in fi.keys():
            if key.startswith('pixels') or key in a.drop:
                continue
            if key in ('ep_len', 'ep_offset'):
                fo.create_dataset(key, data=fi[key][:])
                continue
            s = fi[key]
            d = fo.create_dataset(
                key, shape=(rows, *s.shape[1:]), dtype=s.dtype
            )
            for i in range(0, rows, 1 << 16):
                d[i : i + (1 << 16)] = s[i : min(rows, i + (1 << 16))]
        if a.state:
            cols = [
                np.asarray(fi[k][:rows]).reshape(rows, -1) for k in a.state
            ]
            fo.create_dataset(
                'state', data=np.concatenate(cols, 1).astype(np.float32)
            )
        print(f'wrote {rows} rows, columns {sorted(fo.keys())} to {dst}')


def from_lance(src: Path, dst: Path, a) -> None:
    import lance

    ds = lance.dataset(str(src))
    keep = list(a.keep or [])
    if not keep:
        raise SystemExit('a Lance source needs --keep COLUMN [COLUMN ...]')
    ep_col = next(c for c in ('episode_idx', 'ep_idx') if c in ds.schema.names)
    rows = ds.count_rows()
    cols = {k: [] for k in keep}
    eps = []
    for batch in ds.scanner(
        columns=[ep_col, *keep], batch_size=1 << 16
    ).to_batches():
        eps.append(
            np.asarray(
                batch.column(ep_col).to_numpy(zero_copy_only=False)
            ).reshape(-1)
        )
        for k in keep:
            v = batch.column(k)
            if pa.types.is_fixed_size_list(v.type):  # (rows, list_size)
                cols[k].append(v.values.to_numpy().reshape(len(v), -1))
            else:
                cols[k].append(v.to_numpy(zero_copy_only=False))
    eps = np.concatenate(eps)
    if (np.diff(eps) < 0).any():
        raise SystemExit(
            f'{ep_col} is not sorted: rows are not grouped by episode'
        )
    _, ep_len = np.unique(eps, return_counts=True)
    with h5py.File(dst, 'w') as fo:
        fo.create_dataset('ep_len', data=ep_len.astype(np.int32))
        fo.create_dataset(
            'ep_offset',
            data=np.concatenate([[0], np.cumsum(ep_len)[:-1]]).astype(
                np.int64
            ),
        )
        # The loader indexes episodes by these two columns.
        fo.create_dataset('ep_idx', data=eps.astype(np.int32))
        offsets = np.concatenate([[0], np.cumsum(ep_len)[:-1]])
        fo.create_dataset(
            'step_idx',
            data=(np.arange(rows) - np.repeat(offsets, ep_len)).astype(
                np.int64
            ),
        )
        arrays = {}
        for k in keep:
            arr = np.concatenate(cols[k])
            arrays[k] = arr
            fo.create_dataset(k, data=arr)
        if a.state:
            parts = [np.asarray(arrays[k]).reshape(rows, -1) for k in a.state]
            fo.create_dataset(
                'state', data=np.concatenate(parts, 1).astype(np.float32)
            )
        print(
            f'wrote {rows} rows, {len(ep_len)} episodes, columns {sorted(fo.keys())} to {dst}'
        )


if __name__ == '__main__':
    main()
