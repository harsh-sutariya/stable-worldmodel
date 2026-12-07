"""A stable-envs environment behind the stable-worldmodel task interface, for dataset-driven eval.

``World.evaluate(dataset=...)`` resets each environment to a start state from the dataset and sets the goal
from a later step of the same episode. This gym env wraps one stable-envs environment so that both come from
the dataset's *state rows*: the observations and the goal image are drawn by stable-envs, so the dataset needs
no ``pixels`` column.

It is the eval-side counterpart of ``render.mode=online`` in ``scripts/train/lewm.py`` and uses the same
state-row mapping (``env_cfg``). Adapted from the stable-envs ``examples/lewm`` recipe (MIT licence,
https://github.com/galilai-group/stable-envs). ``stable_envs`` is imported only when the env is built.

Use it through ``scripts/plan/config/pusht_state.yaml``; the id is ``swm/StableEnvsTask-v0``.
"""

from __future__ import annotations

from collections.abc import Mapping

import gymnasium as gym
import numpy as np
import torch

from stable_worldmodel.data.state_render import StateRenderer, _import_snv


class StableEnvsTask(gym.Env):
    """One stable-envs environment with the stable-worldmodel task interface.

    Args:
        env_cfg: the ``render.env`` mapping (``id``, ``kwargs``, ``leaves``, ``zero``) plus
            ``state_column``, the dataset column that holds the state rows.
        eval_cfg: ``observation_leaf`` (State leaf with the task observation), ``proprio_columns``
            (columns of it that are proprioception) and ``reset_options`` (reset option -> dataset column).
        device: device of the stable-envs environment.
        size: frame size in pixels.
    """

    metadata = {'render_modes': ['rgb_array']}

    def __init__(
        self,
        env_cfg,
        eval_cfg,
        device='cpu',
        size=224,
        render_mode='rgb_array',
    ):
        self.render_mode = render_mode
        self.renderer = StateRenderer.from_config(
            env_cfg, device=device, size=size
        )
        self.env = self.renderer.env
        self.state_column = env_cfg['state_column']
        # A State packs its leaves by dtype, so they are read with get_field, not state.get(...).
        self._get_field = _import_snv()[1]
        leaf = eval_cfg['observation_leaf']
        # One State leaf, or several whose values are joined (the 'state' observation must be as wide as the
        # dataset's state column, which the evaluation compares it with).
        self.observation_leaves = (
            [str(leaf)] if isinstance(leaf, str) else [str(k) for k in leaf]
        )
        self.proprio = list(eval_cfg['proprio_columns'])
        self.reset_columns = dict(eval_cfg['reset_options'])
        # Fixed entries of a dict option, such as Cube's task_name (a string, so not a dataset column).
        self.reset_constants = {
            k: dict(v)
            for k, v in dict(eval_cfg.get('reset_constants') or {}).items()
        }

        spec = self.env.action_spec
        low, high = (
            np.broadcast_to(np.asarray(v, np.float32), spec.shape)
            for v in (spec.low, spec.high)
        )
        self.action_space = gym.spaces.Box(low, high, dtype=np.float32)
        dim = int(self._observation_tensor(self.env.get_state()).shape[-1])

        def box(n):
            return gym.spaces.Box(-np.inf, np.inf, (n,), np.float64)

        self.observation_space = gym.spaces.Dict(
            {'proprio': box(len(self.proprio)), 'state': box(dim)}
        )
        self._goal_row = None
        self._goal = None

    def reset_options_from_dataset(self, init_row, goal_row):
        """Map dataset columns to reset options; ``World`` calls this before ``reset``."""
        self._goal_row = np.asarray(
            goal_row[f'goal_{self.state_column}'], np.float32
        )
        rows = {**init_row, **goal_row}

        def value(col):
            # A mapping builds a dict option (for example Cube's task_info) from several columns.
            if isinstance(col, Mapping):
                return {k: value(c) for k, c in col.items()}
            return np.atleast_1d(np.asarray(rows[col], np.float64))

        options = {}
        for name, col in self.reset_columns.items():
            options[name] = value(col)
            if isinstance(col, Mapping):  # dict leaves are batched rows
                options[name] = {
                    k: np.atleast_2d(v) for k, v in options[name].items()
                }
        for name, const in self.reset_constants.items():
            options.setdefault(name, {}).update(const)
        return options

    def _observation_tensor(self, state):
        return torch.cat(
            [
                self._get_field(state, k).reshape(len(state), -1)
                for k in self.observation_leaves
            ],
            -1,
        )

    def _observation(self, state):
        obs = (
            self._observation_tensor(state)[0]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        return {'proprio': obs[self.proprio], 'state': obs}

    def _info(self):
        return {'goal': self._goal}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        state = self.env.reset(seed=seed, options=options)
        if self._goal_row is not None:
            self._goal = (
                self.renderer(torch.as_tensor(self._goal_row)[None])[0]
                .cpu()
                .numpy()
            )
        else:
            self._goal = self.render()
        return self._observation(state), self._info()

    def step(self, action):
        act = torch.as_tensor(
            np.asarray(action),
            dtype=self.env.action_spec.dtype,
            device=self.env.device,
        )
        out = self.env.step(act.reshape(1, -1), frames=None)
        return (
            self._observation(out['state']),
            float(out['reward'][0]),
            bool(out['terminated'][0]),
            bool(out['truncated'][0]),
            self._info(),
        )

    def render_states(self, rows):
        """Frames for ``(T, D)`` state rows of the dataset, for the eval video's dataset panel."""
        rows = torch.as_tensor(np.asarray(rows), dtype=torch.float32)
        return self.renderer(rows).cpu().numpy()

    def render(self):
        size = self.renderer.size
        kwargs = {} if size is None else {'size': size}
        return self.env.render(**kwargs)[0].cpu().numpy()

    def close(self):
        self.renderer.close()
