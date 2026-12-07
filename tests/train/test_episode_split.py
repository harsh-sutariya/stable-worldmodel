import importlib.util
import sys
from pathlib import Path


_train = Path(__file__).resolve().parents[2] / 'scripts' / 'train'
sys.path.insert(0, str(_train))
_spec = importlib.util.spec_from_file_location(
    'lewm_train', _train / 'lewm.py'
)
lewm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lewm)


class _Fake:
    def __init__(self, n_eps=50, per_ep=7):
        self.clip_indices = [
            (e, s) for e in range(n_eps) for s in range(per_ep)
        ]

    def __len__(self):
        return len(self.clip_indices)

    def __getitem__(self, i):
        return self.clip_indices[i]


def test_no_episode_in_both_sets_and_sizes():
    ds = _Fake()
    tr, va = lewm.split_by_episode(ds, 0.9, 0)
    tr_eps = {ds.clip_indices[i][0] for i in tr.indices}
    va_eps = {ds.clip_indices[i][0] for i in va.indices}
    assert not tr_eps & va_eps
    assert len(va_eps) == 5 and len(tr_eps) == 45
    assert len(tr) + len(va) == len(ds)


def test_split_depends_only_on_split_seed():
    ds = _Fake()
    a = lewm.split_by_episode(ds, 0.9, 0)[1].indices
    b = lewm.split_by_episode(ds, 0.9, 0)[1].indices
    c = lewm.split_by_episode(ds, 0.9, 1)[1].indices
    assert a == b and a != c
