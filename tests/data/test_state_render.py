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
