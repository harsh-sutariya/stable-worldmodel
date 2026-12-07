import os
import sys
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from loguru import logger as logging
from omegaconf import OmegaConf, open_dict

from stable_worldmodel.data import column_normalizer as get_column_normalizer
from stable_worldmodel.wm.loss import SIGReg

from utils import (
    SaveCkptCallback,
    build_logger,
    get_img_preprocessor,
    log_metrics,
    setup_run_dir,
)

# Make scripts/plan importable for eval_model
sys.path.insert(0, str(Path(__file__).parent.parent / 'plan'))


def lejepa_forward(self, batch, stage, cfg, pixels=None):
    """Encode observations, predict next states, compute losses.

    ``pixels`` (render.mode=online) draws the frames from the state rows on the
    batch's device; ``None`` keeps the stored ``pixels`` column.
    """
    if pixels is not None:
        batch['pixels'] = pixels(batch[cfg.render.state_column])
    ctx_len = cfg.wm.history_size
    n_preds = cfg.wm.num_preds
    lambd = cfg.loss.sigreg.weight
    lambd_curv = cfg.loss.get('curv', {}).get('weight', 0.0)
    lambd_speed = cfg.loss.get('speed', {}).get('weight', 0.0)
    lambd_agir = cfg.loss.get('agir', {}).get('weight', 0.0)
    sigma_act = cfg.loss.get('agir', {}).get('sigma_act', 1.0)

    batch['action'] = torch.nan_to_num(batch['action'], 0.0)

    output = self.model.encode(batch)
    emb = output['emb']  # (B, T, D)
    act_emb = output['act_emb']

    ctx_emb = emb[:, :ctx_len]
    ctx_act = act_emb[:, :ctx_len]
    tgt_emb = emb[:, n_preds:]
    pred_emb = self.model.predict(ctx_emb, ctx_act)

    output['pred_loss'] = (pred_emb - tgt_emb).pow(2).mean()
    output['sigreg_loss'] = self.sigreg(emb.transpose(0, 1))

    # Temporal straightening: penalise curvature of encoder trajectories.
    # vel: (B, T-1, D) — consecutive displacement vectors in latent space
    # curv: 1 - cos(v_t, v_{t+1}) averaged over all consecutive velocity pairs
    vel = emb[:, 1:, :] - emb[:, :-1, :]  # (B, T-1, D)
    cos_sim = F.cosine_similarity(
        vel[:, :-1, :], vel[:, 1:, :], dim=-1, eps=1e-6
    )  # (B, T-2)
    output['curv_loss'] = (1.0 - cos_sim).mean()

    # Global speed penalty (disabled when AGIR is active; kept for ablations).
    output['speed_loss'] = vel.norm(p=2, dim=-1).mean()

    # Action-Gated Isometric Representation (AGIR):
    # gate(Δa_t) = exp(-‖Δa_t‖₂ / σ_act)
    #   → 1 when actions are static (full speed penalty, kills free-space helices)
    #   → 0 when actions change sharply (gate opens, allows latent leaps at contacts)
    # This resolves the SIGReg/L_speed contradiction: the network can satisfy SIGReg
    # through high-velocity latent jumps precisely at physical events, while keeping
    # free-space trajectories tightly compressed.
    delta_act = batch['action'][:, 1:] - batch['action'][:, :-1]  # (B, T-1, A)
    act_change = delta_act.norm(p=2, dim=-1).detach()  # (B, T-1)
    gate = torch.exp(-act_change / sigma_act)  # (B, T-1) ∈ (0,1]
    lat_speed = vel.norm(p=2, dim=-1)  # (B, T-1)
    output['agir_loss'] = (gate * lat_speed).mean()

    output['loss'] = (
        output['pred_loss']
        + lambd * output['sigreg_loss']
        + lambd_curv * output['curv_loss']
        + lambd_speed * output['speed_loss']
        + lambd_agir * output['agir_loss']
    )

    self.log_dict(
        {f'{stage}/{k}': v.detach() for k, v in output.items() if 'loss' in k},
        on_step=True,
        sync_dist=True,
    )
    return output


def split_by_episode(dataset, train_frac, seed):
    """Split windows so no episode appears in both sets.

    The split depends only on ``seed`` (not the training seed), so every arm and seed
    shares the same held-out episodes. Episodes are shuffled, the first ``train_frac`` train.
    """
    eps = np.array([ep for ep, _ in dataset.clip_indices])
    uniq = np.unique(eps)
    perm = np.random.default_rng(seed).permutation(uniq)
    val_eps = set(perm[int(len(uniq) * train_frac) :].tolist())
    is_val = np.array([e in val_eps for e in eps.tolist()])
    train_idx = np.nonzero(~is_val)[0].tolist()
    val_idx = np.nonzero(is_val)[0].tolist()
    return (
        torch.utils.data.Subset(dataset, train_idx),
        torch.utils.data.Subset(dataset, val_idx),
    )


@hydra.main(version_base=None, config_path='./config', config_name='lewm')
def run(cfg):
    #########################
    ##       dataset       ##
    #########################

    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset_name = dataset_cfg.pop('name')
    cache_dir = os.environ.get('LOCAL_DATASET_DIR', None)
    logging.info(
        f'Loading dataset "{dataset_name}" from '
        f'{"local cache: " + cache_dir if cache_dir else "default location"}'
    )
    dataset = swm.data.load_dataset(
        dataset_name, transform=None, cache_dir=cache_dir, **dataset_cfg
    )

    render_cfg = cfg.get('render', {})
    online = render_cfg.get('mode', 'stored') == 'online'
    state_col = render_cfg.get('state_column', 'state')
    pixels = None
    if online:
        # Frames are drawn from raw state rows on the training device, so the
        # state column must reach the model unnormalised and no pixels are read.
        from stable_worldmodel.data.state_render import StatePixels

        if any(c.startswith('pixels') for c in cfg.data.dataset.keys_to_load):
            raise ValueError(
                'render.mode=online draws the frames itself; remove pixels '
                'from data.dataset.keys_to_load (use a state-only dataset).'
            )
        stats = spt.data.dataset_stats.ImageNet
        pixels = StatePixels(
            OmegaConf.to_container(render_cfg.env, resolve=True),
            cfg.img_size,
            stats['mean'],
            stats['std'],
            render_size=render_cfg.get('size', 224),
        )
        transforms = []
    else:
        transforms = [get_img_preprocessor('pixels', 'pixels', cfg.img_size)]

    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith('pixels') or (online and col == state_col):
                continue
            transforms.append(get_column_normalizer(dataset, col, col))

        cfg.model.action_encoder.input_dim = (
            cfg.data.dataset.frameskip * dataset.get_dim('action')
        )

    dataset.transform = spt.data.transforms.Compose(*transforms)

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    if cfg.get('split_by_episode', False):
        train_set, val_set = split_by_episode(
            dataset, cfg.train_split, cfg.get('split_seed', 0)
        )
    else:
        train_set, val_set = spt.data.random_split(
            dataset, [cfg.train_split, 1 - cfg.train_split], generator=rnd_gen
        )

    train = torch.utils.data.DataLoader(
        train_set, **cfg.loader, generator=rnd_gen
    )
    val_cfg = {**cfg.loader, 'shuffle': False, 'drop_last': False}
    val = torch.utils.data.DataLoader(val_set, **val_cfg)

    ##############################
    ##       model / optim      ##
    ##############################

    world_model = hydra.utils.instantiate(cfg.model)

    total_steps = cfg.trainer.max_epochs * len(train)
    optimizers = {
        'model_opt': {
            'modules': 'model',
            'optimizer': dict(cfg.optimizer),
            'scheduler': {
                'type': 'LinearWarmupCosineAnnealingLR',
                'warmup_steps': max(1, int(0.01 * total_steps)),
                'max_steps': total_steps,
            },
            'interval': 'epoch',
        },
    }

    data_module = spt.data.DataModule(train=train, val=val)
    world_model = spt.Module(
        model=world_model,
        sigreg=SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(lejepa_forward, cfg=cfg, pixels=pixels),
        optim=optimizers,
    )

    ##########################
    ##       training       ##
    ##########################

    run_dir = setup_run_dir(cfg)
    pl_logger = build_logger(cfg, run_dir)

    ckpt_dir = run_dir / 'lightning'
    last_ckpt = ckpt_dir / 'last.ckpt'

    pt = cfg.get('post_training', {})
    probe_cfg = None
    if pt.get('run_probe', False):
        probe_cfg = OmegaConf.to_container(pt.probe, resolve=True)
        probe_cfg['img_size'] = cfg.img_size

    callbacks = [
        # Quality checkpoints — ranked by val/loss, kept for model selection
        ModelCheckpoint(
            dirpath=ckpt_dir,
            filename='epoch={epoch:04d}',
            monitor='validate/loss',
            save_top_k=cfg.checkpointing.save_top_k,
            save_last=False,
            mode='min',
            verbose=True,
        ),
        # Resume checkpoint — overwrites last.ckpt every N steps so a
        # mid-epoch kill loses at most resume_every_n_steps of work
        ModelCheckpoint(
            dirpath=ckpt_dir,
            every_n_train_steps=cfg.checkpointing.resume_every_n_steps,
            save_top_k=0,
            save_last=True,
            enable_version_counter=False,
        ),
        LearningRateMonitor(logging_interval='step'),
        SaveCkptCallback(
            run_name=cfg.output_model_name,
            cfg=cfg,
            every_n_epochs=cfg.checkpointing.every_n_epochs,
            probe_cfg=probe_cfg,
            device=cfg.get('device', 'cpu'),
            pl_logger=pl_logger,
        ),
    ]

    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=callbacks,
        num_sanity_val_steps=1,
        logger=pl_logger,
    )

    spt.Manager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        ckpt_path=last_ckpt if last_ckpt.exists() else None,
    )()

    _run_post_training(cfg, world_model.model, pl_logger)


def _run_post_training(cfg, model, pl_logger):
    """Run CEM planning eval after training and log results."""
    pt = cfg.get('post_training', {})
    if not pt:
        return

    # ── CEM planning evaluation ─────────────────────────────────────────────
    if pt.get('run_eval', False):
        logging.info('=== Post-training: CEM planning evaluation ===')
        from omegaconf import OmegaConf as OC
        from eval_wm import eval_model

        eval_cfg_raw = OmegaConf.to_container(pt.eval, resolve=True)
        eval_cfg = OC.create(
            {
                'world': {
                    'env_name': eval_cfg_raw['env_name'],
                    'num_envs': eval_cfg_raw['num_envs'],
                    'max_episode_steps': eval_cfg_raw['max_episode_steps'],
                },
                'seed': eval_cfg_raw['seed'],
                'policy': f'{cfg.output_model_name}/weights_epoch_{cfg.trainer.max_epochs:04d}.pt',
                'objective': eval_cfg_raw['objective'],
                'solver': eval_cfg_raw['solver'],
                'plan_config': eval_cfg_raw['plan_config'],
                'dataset': {'keys_to_cache': eval_cfg_raw['keys_to_cache']},
                'eval': {
                    'num_eval': eval_cfg_raw['num_eval'],
                    'goal_offset_steps': eval_cfg_raw['goal_offset_steps'],
                    'eval_budget': eval_cfg_raw['eval_budget'],
                    'img_size': cfg.img_size,
                    'dataset_name': eval_cfg_raw['dataset_name'],
                    'callables': eval_cfg_raw['callables'],
                },
                'device': cfg.device,
                'bf16': False,
                'compile': False,
                'output': {'filename': 'eval_results.txt'},
            }
        )

        video_dir = (
            Path(swm.data.utils.get_cache_dir('checkpoints'))
            / cfg.output_model_name
        )
        eval_metrics = eval_model(eval_cfg, model=model)

        scalar_metrics = {
            'eval/success_rate': eval_metrics.get(
                'success_rate', float('nan')
            ),
            'eval/evaluation_time': eval_metrics.get(
                'evaluation_time', float('nan')
            ),
        }

        log_metrics(pl_logger, scalar_metrics)
        logging.info(scalar_metrics)
        logging.info(
            f'Eval success_rate: {eval_metrics.get("success_rate"):.1f}%'
        )

        # Rollout videos — W&B only (native video artifact support)
        from lightning.pytorch.loggers import WandbLogger

        if isinstance(pl_logger, WandbLogger):
            import wandb

            videos = sorted(video_dir.glob('env_*.mp4'))
            successes = eval_metrics.get('episode_successes', [])
            video_log = {}
            for i, vid_path in enumerate(videos[:10]):
                success = bool(successes[i]) if i < len(successes) else None
                label = (
                    'success'
                    if success
                    else 'fail'
                    if success is not None
                    else 'unknown'
                )
                video_log[f'eval/rollout_{i:02d}_{label}'] = wandb.Video(
                    str(vid_path), fps=10, format='mp4'
                )
            if video_log:
                wandb.log(video_log)
                logging.info(f'Logged {len(video_log)} rollout videos to W&B')


if __name__ == '__main__':
    run()
