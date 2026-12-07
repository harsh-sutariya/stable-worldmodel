# State-only datasets: frames drawn by stable-envs

Train and evaluate from a dataset of states and actions instead of stored pixels. [stable-envs](https://github.com/galilai-group/stable-envs) draws each frame from its state row on the training device. The stored-pixel path is unchanged and stays the default (`render=stored`).

| Env | Data config | Render config | Eval config | State row | Size (pixels → states) |
|---|---|---|---|---|---|
| PushT | `pusht_state` | `stable_envs_pusht` | `pusht_state` | agent xy, block xy, block angle, agent velocity | 46 GB → 0.15 GB |
| TwoRoom | `tworoom_state` | `stable_envs_tworoom` | `tworoom_state` | agent xy, target xy | 12 GB → 0.15 GB |
| OGBench Cube | `ogb_cube_state` | `stable_envs_cube` | `cube_state` | the 21 MuJoCo joint positions | 19 GB → 0.8 GB |

```bash
uv pip install -e path/to/stable-envs[pusht]             # TwoRoom needs no extra
uv pip install -e "path/to/stable-envs[ogbench-manipulation]"   # Cube (pins ogbench 1.2.1, mujoco 3.17)

cd scripts/train
uv run python lewm.py data=tworoom_state render=stable_envs_tworoom
cd ../plan
uv run python eval_wm.py --config-name tworoom_state policy=<run>/weights_epoch_0010.pt
```

## Make the dataset

`scripts/data/make_state_dataset.py` copies every column except the pixels and can add a `state` column:

```bash
python scripts/data/make_state_dataset.py tworoom.h5 tworoom_state.h5 --state pos_agent pos_target
python scripts/data/make_state_dataset.py ogb_cube_single.lance ogb_cube_state.h5 \
    --keep action observation qpos qvel privileged_block_0_pos privileged_block_0_quat --state qpos
```

PushT: `examples/lewm/make_dataset.py --states-only` in stable-envs.

## A new environment

Add a `render/<name>.yaml` that maps columns of the state row to stable-envs State fields (`leaves`), and, for eval, a plan config for `swm/StableEnvsTask-v0` that maps reset options to dataset columns (`reset_options`; a mapping builds a dict option, `reset_constants` adds fixed entries). No new code.

## How close is it to the stored pixels

Measured on this machine (MPS for the model, CPU for the renderer), 50 episodes, same starts, per-episode paired comparison.

| Env | Frame difference to stored pixels (mean, 0-255) | Eval success, stable-envs vs stored (official LeWM / AGIR) |
|---|---|---|
| PushT | 0.43 | 74 vs 76 / 92 vs 92 |
| TwoRoom | 0.06 | 38 vs 40 / 66 vs 66 |
| Cube | 1.2 | 50 vs 58 / 64 vs 72 |

Cube eval is lower on stable-envs for both checkpoints (paired McNemar p = 0.29 and 0.39, not significant alone). Treat Cube numbers from the two paths as not interchangeable until that gap is explained.

## Limits

- The probe and the stored-pixel eval need the pixel datasets (`post_training.run_probe` is off in the `*_state` configs). Restore them as in the workspace note on legacy data.
- Cube draws on the CPU here: about 1 training step/s on an M-series laptop at batch 128. A CUDA machine draws on the GPU.
- PushT frames show no contact markers; TwoRoom frames are for the fixed wall and doors of the released dataset.
