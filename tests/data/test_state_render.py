"""Tests for drawing frames from stored state rows with stable-envs (opt-in render.mode=online)."""

import numpy as np
import pytest
import torch

pytest.importorskip('stable_envs')
from stable_envs import get_field  # noqa: E402,F401

from stable_worldmodel.data.state_render import (  # noqa: E402
    StatePixels,
    StateRenderer,
)

PUSHT_ENV = {
    'id': 'PushT',
    'kwargs': {},
    'leaves': [
        {'leaf': 'current.body.agent.position', 'columns': [0, 2]},
        {'leaf': 'current.body.block.position', 'columns': [2, 4]},
        {'leaf': 'current.body.block.angle', 'columns': [4, 5]},
    ],
    'zero': ['current.render_segments', 'current.render_segment_count'],
}

# agent x, y, block x, y, block angle, agent vx, vy
ROWS = torch.tensor(
    [
        [341.0, 99.0, 250.0, 300.0, 1.5, 0.0, 0.0],
        [100.0, 400.0, 150.0, 120.0, -2.0, 0.0, 0.0],
        # block past the start range that stable-envs allows for a reset (100..400)
        [300.0, 300.0, 404.0, 338.0, 0.3, 0.0, 0.0],
    ]
)


@pytest.fixture(scope='module')
def renderer():
    r = StateRenderer.from_config(PUSHT_ENV, device='cpu', size=224)
    yield r
    r.close()


def test_renders_uint8_frames_for_every_row(renderer):
    frames = renderer(ROWS)
    assert frames.shape == (3, 224, 224, 3)
    assert frames.dtype == torch.uint8


def test_rendering_is_deterministic_and_depends_on_the_state(renderer):
    a, b = renderer(ROWS), renderer(ROWS)
    assert torch.equal(a, b)
    assert not torch.equal(a[0], a[1])


def test_leading_dimensions_are_kept(renderer):
    frames = renderer(ROWS[:2].reshape(1, 2, 7))
    assert frames.shape == (1, 2, 224, 224, 3)


def test_out_of_reset_range_state_is_drawn(renderer):
    # The third row has its block outside what a reset can sample; it must still render.
    frames = renderer(ROWS)
    assert frames[2].float().std() > 1.0


def test_state_pixels_shape_and_normalisation():
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    sp = StatePixels(PUSHT_ENV, 56, mean, std)
    out = sp(ROWS.reshape(1, 3, 7))
    assert out.shape == (1, 3, 3, 56, 56)
    assert out.dtype == torch.float32
    # a white background maps to (1 - mean) / std
    expected = (1 - torch.tensor(mean)) / torch.tensor(std)
    corner = out[0, 0, :, 8, 8]
    assert torch.allclose(corner, expected, atol=0.2)
    assert np.isfinite(out.numpy()).all()


ENV_CFG = {**PUSHT_ENV, 'state_column': 'state'}
EVAL_CFG = {
    'observation_leaf': 'current.observation',
    'proprio_columns': [0, 1, 5, 6],
    'reset_options': {'state': 'state', 'goal_state': 'goal_state'},
}


@pytest.fixture(scope='module')
def task():
    from stable_worldmodel.envs.stable_envs_task import StableEnvsTask

    t = StableEnvsTask(ENV_CFG, EVAL_CFG, device='cpu', size=224)
    yield t
    t.close()


def test_task_env_resets_from_dataset_rows_and_exposes_the_goal(task):
    init = {'state': ROWS[0].numpy()}
    goal = {'goal_state': ROWS[1].numpy()}
    options = task.reset_options_from_dataset(init, goal)
    assert set(options) == {'state', 'goal_state'}
    obs, info = task.reset(seed=0, options=options)
    assert obs['state'].shape == (7,) and obs['proprio'].shape == (4,)
    # the observation is the dataset row the env was reset to
    assert np.allclose(obs['state'][:5], ROWS[0].numpy()[:5], atol=1.0)
    assert (
        info['goal'].shape == (224, 224, 3) and info['goal'].dtype == np.uint8
    )


def test_task_env_steps(task):
    task.reset(
        seed=0,
        options=task.reset_options_from_dataset(
            {'state': ROWS[0].numpy()}, {'goal_state': ROWS[1].numpy()}
        ),
    )
    obs, reward, terminated, truncated, info = task.step(
        np.zeros(2, np.float32)
    )
    assert obs['state'].shape == (7,)
    assert isinstance(terminated, bool) and isinstance(truncated, bool)


def test_task_env_renders_dataset_states_for_the_video(task):
    frames = task.render_states(ROWS.numpy())
    assert frames.shape == (3, 224, 224, 3) and frames.dtype == np.uint8


# --- TwoRoom: a state row is the agent and target positions -------------------------------------------

TWOROOM_ENV = {
    'id': 'TwoRoom',
    'kwargs': {},
    'state_column': 'state',
    'leaves': [
        {'leaf': 'agent.position', 'columns': [0, 2]},
        {'leaf': 'target.position', 'columns': [2, 4]},
    ],
    'zero': [],
}
TWOROOM_ROWS = np.array(
    [[60.0, 112.0, 164.0, 112.0], [160.0, 60.0, 30.0, 180.0]], np.float32
)


def test_tworoom_renders_the_agent_where_the_row_says():
    r = StateRenderer.from_config(TWOROOM_ENV, device='cpu', size=224)
    try:
        frames = r(torch.as_tensor(TWOROOM_ROWS))
        assert frames.shape == (2, 224, 224, 3)
        assert not torch.equal(frames[0], frames[1])
        # the agent is the red disc: its centre of mass sits at the row's position
        red = (
            (frames[..., 0] > 200)
            & (frames[..., 1] < 60)
            & (frames[..., 2] < 60)
        )
        for i in range(2):
            ys, xs = torch.nonzero(red[i], as_tuple=True)
            assert abs(xs.float().mean() - TWOROOM_ROWS[i, 0]) < 2
            assert abs(ys.float().mean() - TWOROOM_ROWS[i, 1]) < 2
    finally:
        r.close()


def test_tworoom_task_env_joins_leaves_and_reads_dataset_options():
    from stable_worldmodel.envs.stable_envs_task import StableEnvsTask

    eval_cfg = {
        'observation_leaf': ['agent.position', 'target.position'],
        'proprio_columns': [0, 1],
        'reset_options': {'state': 'proprio', 'target_state': 'goal_proprio'},
    }
    t = StableEnvsTask(TWOROOM_ENV, eval_cfg, device='cpu', size=224)
    try:
        options = t.reset_options_from_dataset(
            {'proprio': TWOROOM_ROWS[0, :2]},
            {
                'goal_proprio': TWOROOM_ROWS[1, :2],
                'goal_state': TWOROOM_ROWS[1],
            },
        )
        obs, info = t.reset(seed=0, options=options)
        # the state observation is as wide as the dataset's state column
        assert obs['state'].shape == (4,) and obs['proprio'].shape == (2,)
        assert np.allclose(obs['state'][:2], TWOROOM_ROWS[0, :2], atol=1e-3)
        assert np.allclose(obs['state'][2:], TWOROOM_ROWS[1, :2], atol=1e-3)
        assert info['goal'].shape == (224, 224, 3)
    finally:
        t.close()


def test_dict_reset_options_are_built_from_columns_and_constants():
    from stable_worldmodel.envs.stable_envs_task import StableEnvsTask

    t = object.__new__(StableEnvsTask)  # only the option mapping is under test
    t.state_column = 'state'
    t.reset_columns = {
        'qpos': 'qpos',
        'task_info': {'init_xyzs': 'pos', 'goal_xyzs': 'goal_pos'},
    }
    t.reset_constants = {'task_info': {'task_name': 'custom'}}
    out = t.reset_options_from_dataset(
        {'qpos': np.zeros(21), 'pos': np.array([0.4, 0.1, 0.02])},
        {'goal_state': np.zeros(21), 'goal_pos': np.array([0.5, 0.0, 0.02])},
    )
    assert out['qpos'].shape == (21,)
    assert out['task_info']['goal_xyzs'].shape == (1, 3)
    assert out['task_info']['init_xyzs'].shape == (1, 3)
    assert out['task_info']['task_name'] == 'custom'
