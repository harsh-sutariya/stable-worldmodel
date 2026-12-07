import importlib.util
import sys
from pathlib import Path

import numpy as np

_root = Path(__file__).resolve().parents[2] / 'scripts'


def _load(name, path):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


lewm = _load('lewm_train', _root / 'train' / 'lewm.py')
evalwm = _load('eval_wm', _root / 'plan' / 'eval_wm.py')


class _Fake:
    def __init__(self, n_eps=50, per_ep=7):
        self.clip_indices = [
            (e, s) for e in range(n_eps) for s in range(per_ep)
        ]

    def __len__(self):
        return len(self.clip_indices)

    def __getitem__(self, i):
        return self.clip_indices[i]


def test_eval_heldout_matches_training_split():
    ds = _Fake(n_eps=137)
    _, val = lewm.split_by_episode(ds, 0.9, 0)
    train_val_eps = {ds.clip_indices[i][0] for i in val.indices}
    ids = np.repeat(np.arange(137), 11)  # an episode column with repeats
    held = evalwm.heldout_episodes(ids, 0.9, 0)
    assert set(held.tolist()) == train_val_eps


def test_heldout_depends_on_split_seed_only():
    ids = np.arange(100)
    a = evalwm.heldout_episodes(ids, 0.9, 0)
    assert len(a) == 10
    assert not np.array_equal(a, evalwm.heldout_episodes(ids, 0.9, 1))
