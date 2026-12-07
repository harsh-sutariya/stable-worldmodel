"""Run one LeWM training job on Modal, reproducibly.

    uv run modal run --detach scripts/modal/train.py --name pusht_lewm_s0 \
        --overrides "data=pusht_state render=stable_envs_pusht loss.agir.weight=0 loss.curv.weight=0 seed=0"

Refuses to launch from a dirty working tree (the image is built from the tree, so a dirty tree
would run code that no commit describes). Every run writes ``manifest.json`` (commits, overrides,
GPU, timing, exit code) next to its outputs on the ``swm-agir`` volume.

Volume layout (STABLEWM_HOME=/vol/swm): datasets/<name>, checkpoints/<run>, runs/<name>.
Upload data once:  modal volume put swm-agir ~/.stable_worldmodel/datasets/pusht_state.h5 /swm/datasets/pusht_state.h5
"""

import json
import os
import subprocess
import time
from pathlib import Path

import modal

SWM = (
    Path(__file__).resolve().parents[2]
    if modal.is_local()
    else Path('/src/swm')
)  # projects/stable-worldmodel
ENVS = SWM.parent / 'stable-envs' if modal.is_local() else Path('/src/envs')
VOL_PATH = '/vol'
IGNORE = [
    '.venv',
    '**/__pycache__',
    '.git',
    'outputs',
    '*.mp4',
    '*.pt',
    '*.h5',
    '*.lance',
    'docs',
]

app = modal.App('swm-agir')
volume = modal.Volume.from_name('swm-agir', create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version='3.11')
    .apt_install('libgl1', 'libegl1', 'libglib2.0-0', 'git', 'ffmpeg')
    .add_local_dir(str(SWM), '/src/swm', copy=True, ignore=IGNORE)
    .add_local_dir(str(ENVS), '/src/envs', copy=True, ignore=IGNORE)
    .run_commands(
        "pip install -e '/src/swm[train,data,env,format]' -e '/src/envs[pusht]'"
    )
    .env({'STABLEWM_HOME': f'{VOL_PATH}/swm', 'MUJOCO_GL': 'egl'})
)


def _git(repo, *args):
    return subprocess.run(
        ['git', '-C', str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _guard():
    info = {}
    for name, repo in (('swm', SWM), ('envs', ENVS)):
        # The modal dependency line is the only tolerated difference, and only in `envs`.
        dirty = [
            line
            for line in _git(repo, 'status', '--porcelain').splitlines()
            if not line.endswith('pyproject.toml') or name == 'swm'
        ]
        if dirty:
            raise SystemExit(
                f'refusing to launch: {name} working tree is dirty:\n'
                + '\n'.join(dirty)
            )
        info[name] = {
            'commit': _git(repo, 'rev-parse', 'HEAD'),
            'branch': _git(repo, 'rev-parse', '--abbrev-ref', 'HEAD'),
        }
    return info


GPU = os.environ.get('SWM_MODAL_GPU', 'L40S')


@app.function(
    image=image,
    gpu=GPU,
    cpu=int(os.environ.get('SWM_MODAL_CPU', 8)),
    volumes={VOL_PATH: volume},
    timeout=60 * 60 * 6,
)
def train(name: str, overrides: list[str], git_info: dict):
    run_dir = Path(VOL_PATH) / 'swm' / 'runs' / name
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        'python',
        'lewm.py',
        f'output_model_name={name}',
        f'hydra.run.dir={run_dir}',
        'logger=csv',
        *overrides,
    ]
    manifest = {
        'name': name,
        'cmd': cmd,
        'git': git_info,
        'gpu': subprocess.run(
            ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
            capture_output=True,
            text=True,
        ).stdout.strip(),
        'start': time.time(),
    }
    (run_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    volume.commit()
    proc = subprocess.run(cmd, cwd='/src/swm/scripts/train')
    manifest.update(
        exit_code=proc.returncode,
        end=time.time(),
        minutes=(time.time() - manifest['start']) / 60,
    )
    (run_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    volume.commit()
    if proc.returncode:
        raise RuntimeError(f'{name} exited with {proc.returncode}')
    return manifest


@app.local_entrypoint()
def main(name: str, overrides: str = ''):
    git_info = _guard()
    print(json.dumps({'name': name, 'git': git_info}, indent=2))
    print(train.remote(name, overrides.split(), git_info))
