"""Draw frames from stored state rows with stable-envs, instead of reading stored pixels.

An opt-in alternative to the ``pixels`` column: a dataset keeps only states and actions (about 160 MB for
PushT instead of 46 GB), and frames are drawn on the training device from the state rows. The stored-pixel
path is unchanged and stays the default; ``stable-envs`` is imported only when this module is used.

The state-row to State-field mapping is a config (``render.env`` in ``scripts/train/config/render/``), so a new
environment needs a new config and no new code. Adapted from the stable-envs ``examples/lewm`` recipe
(MIT licence, https://github.com/galilai-group/stable-envs).

Install: ``uv pip install -e path/to/stable-envs[pusht]`` (a stable-envs release that has ``get_field``).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch

__all__ = ['StateRenderer', 'StatePixels']


def _import_snv():
    try:
        import stable_envs as snv
        from stable_envs import get_field
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError(
            'render.mode=online needs stable-envs with get_field. Install it with '
            '`uv pip install -e path/to/stable-envs[pusht]`; use render=stored to read the pixels column instead.'
        ) from e
    return snv, get_field


def _to_arrays(value):
    """Config mappings and lists as dicts of arrays (``None`` stays ``None``)."""
    if value is None:
        return None
    if isinstance(value, Mapping):
        return {k: _to_arrays(v) for k, v in value.items()}
    return np.asarray(value, dtype=np.float64)


class StateRenderer:
    """Write dataset state rows into full stable-envs States and draw them with ``env.render(state)``.

    ``leaves`` holds ``(field, start, stop)``: a dotted State field name and the ``[start, stop)`` columns of a
    state row that hold it. Fields in ``zero`` are set to zero; every other field keeps its value from
    ``env.reset(seed)``.
    """

    def __init__(
        self,
        env_id,
        leaves,
        zero=(),
        *,
        device='cpu',
        size=None,
        env_kwargs=None,
        reset_options=None,
        seed=0,
    ):
        snv, self._get_field = _import_snv()
        self.env = snv.make(
            env_id, num_envs=1, device=device, **dict(env_kwargs or {})
        )
        # Reset options fix what the State keeps and a frame shows, for example variation_values for an
        # opaque arm. Lists become arrays, as the environments expect.
        self.env.reset(seed=seed, options=_to_arrays(reset_options))
        self.size = size
        self.leaves = [(k, int(a), int(b)) for k, a, b in leaves]
        self.zero = list(zero)
        self._template = self.env.get_state()
        self._batch = None

    @property
    def device(self) -> torch.device:
        return self.env.device

    def states(self, rows: torch.Tensor):
        """Full State with one environment per row of ``(N, D)`` state rows."""
        rows = torch.as_tensor(rows, device=self.env.device)
        n = int(rows.shape[0])
        if self._batch is None or self._batch.batch_size[0] != n:
            self._batch = self._template.expand(n).clone()
        state = self._batch
        for key, start, stop in self.leaves:
            field = self._get_field(state, key)
            field.copy_(
                rows[:, start:stop].reshape(field.shape).to(field.dtype)
            )
        for key in self.zero:
            self._get_field(state, key).zero_()
        return state

    @torch.no_grad()
    def __call__(self, rows) -> torch.Tensor:
        """``(*lead, H, W, 3)`` uint8 frames for ``(*lead, D)`` state rows."""
        rows = torch.as_tensor(rows)
        lead = tuple(rows.shape[:-1])
        kwargs = {} if self.size is None else {'size': self.size}
        frames = self.env.render(
            self.states(rows.reshape(-1, rows.shape[-1])), **kwargs
        )
        return frames.reshape(*lead, *frames.shape[-3:])

    def close(self) -> None:
        self.env.close()

    @classmethod
    def from_config(cls, env_cfg, *, device='cpu', size=None) -> StateRenderer:
        """Build from the ``render.env`` mapping (``id``, ``kwargs``, ``leaves``, ``zero``)."""
        leaves = [(i['leaf'], *i['columns']) for i in env_cfg['leaves']]
        return cls(
            env_cfg['id'],
            leaves,
            list(env_cfg.get('zero', [])),
            device=device,
            size=size,
            env_kwargs=dict(env_cfg.get('kwargs') or {}),
            reset_options=env_cfg.get('reset_options'),
        )


class StatePixels:
    """``(B, T, 3, H, W)`` ImageNet-normalised frames from ``(B, T, D)`` state rows.

    Rows may sit on any device. stable-envs draws on CUDA or the CPU; on other devices (for example MPS) the
    frames are drawn on the CPU and moved back.
    """

    def __init__(self, env_cfg, size, mean, std, render_size=224):
        self.env_cfg = dict(env_cfg)
        self.size = int(size)  # model input size
        # Frames are drawn at the size the stored datasets use and then resized, exactly as the stored-pixel
        # path does. Drawing directly at a small size differs from it (about 2.7/255 at 56 px).
        self.render_size = int(render_size)
        self.mean = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
        self.renderer = None

    @torch.no_grad()
    def __call__(self, rows: torch.Tensor) -> torch.Tensor:
        target = rows.device
        draw_device = 'cuda' if target.type == 'cuda' else 'cpu'
        if self.renderer is None:
            self.renderer = StateRenderer.from_config(
                self.env_cfg, device=draw_device, size=self.render_size
            )
        b, n = rows.shape[:2]
        x = self.renderer(rows.float().to(draw_device))
        x = x.reshape(b * n, self.render_size, self.render_size, 3).to(target)
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        if self.size != self.render_size:
            x = torch.nn.functional.interpolate(
                x,
                size=(self.size, self.size),
                mode='bilinear',
                antialias=True,
                align_corners=False,
            )
        mean, std = self.mean.to(target), self.std.to(target)
        return ((x - mean) / std).reshape(b, n, 3, self.size, self.size)
