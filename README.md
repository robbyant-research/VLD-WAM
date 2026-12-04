<h1 align="center">Beyond Generative Modeling:<br>Harnessing Visual Latent Dynamics for Action Learning</h1>

<p align="center">
  <a href="https://huangjy-pku.github.io">Jiangyong Huang</a><sup>1,2,3</sup> &nbsp;
  <a href="https://scholar.google.com/citations?user=swN2J1QAAAAJ&hl=en">Yubin Hu</a><sup>1,†</sup> &nbsp;
  <a href="https://lmy1001.github.io/liumengya">Mengya Liu</a><sup>3</sup> &nbsp;
  <a href="https://zhusongchun.net">Song-Chun Zhu</a><sup>2,3</sup> &nbsp;
  <a href="https://buzz-beater.github.io">Baoxiong Jia</a><sup>3</sup> &nbsp;
  <a href="https://siyuanhuang.com">Siyuan Huang</a><sup>3,✉</sup> &nbsp;
  <a href="https://xuenan.net">Nan Xue</a><sup>1,✉</sup>
</p>

<p align="center">
  <sup>1</sup> Robbyant &nbsp; <sup>2</sup> PKU &nbsp;
  <sup>3</sup> BIGAI<br>
  <sub><sup>†</sup> Project lead &nbsp; <sup>✉</sup> Corresponding authors</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.xxxxx" target="_blank"><img src="https://img.shields.io/badge/Paper-arXiv-deepgreen" alt="Paper arXiv"></a>
  <a href="https://robbyant-research.github.io/VLD-WAM" target="_blank"><img src="https://img.shields.io/badge/Page-VLD--WAM-9cf" alt="Project Page"></a>
  <a href="https://huggingface.co/datasets/Robbyant-Research/VLD-WAM-Data" target="_blank"><img src="https://img.shields.io/badge/Data-HF 🤗-blue" alt="Data"></a>
  <a href="https://huggingface.co/Robbyant-Research/VLD-WAM" target="_blank"><img src="https://img.shields.io/badge/Model-HF 🤗-darkorange" alt="Model"></a>
</p>

**TL;DR:** Generative WAMs face **costly visual generation** and **limited visual-action synergy**. Going **beyond generative modeling**, **VLD-WAM** predicts **visual latent dynamics** (cross-frame latent differences) to guide action learning:

| Visual generative modeling | Visual latent dynamics |
| --- | --- |
| Iterative denoising | One feedforward pass: lower cost |
| Flow velocity along noise time | Visual change across physical time: relevant to actions |

<p align="center">
  <img src="docs/assets/images/teaser.webp" alt="Visual latent dynamics for robot action learning" width="100%">
</p>

## Setup

### 1. Prepare environment

Create a Python 3.10 / PyTorch 2.6 environment for training:
```bash
conda create -n vld-wam python=3.10 -y
conda activate vld-wam

pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

Simulators use separate environments; see [Evaluation](#evaluation).

### 2. Prepare data

Download the datasets into `/path/to/data`, preserving the folder layout. Set `data_root_dir` to each dataset's root directory below. Each LeRobot dataset includes `meta/modality.json`.
| Dataset | `datasets.action_data.data_root_dir` |
| --- | --- |
| [LIBERO / LIBERO-Plus](https://huggingface.co/datasets/Robbyant-Research/VLD-WAM-Data/tree/main/libero) | `/path/to/data/libero` |
| [RoboCasa-GR1](https://huggingface.co/datasets/Robbyant-Research/VLD-WAM-Data/tree/main/robocasa-gr1) | `/path/to/data/robocasa-gr1` |
| [Simpler-Env](https://huggingface.co/datasets/Robbyant-Research/VLD-WAM-Data/tree/main/simpler) | `/path/to/data/simpler` |
| [RoboTwin 2.0](https://huggingface.co/datasets/Robbyant-Research/VLD-WAM-Data/tree/main/robotwin) | `/path/to/data/robotwin` |

For RoboCasa, keep `LeRobot/` and `Replay-Correct/` side by side under `/path/to/data/robocasa-gr1/`; the loader reads both.

<details>
<summary>Details of data sources</summary>

- **LIBERO / Simpler:** [VLA-JEPA data recipe](https://github.com/ginwind/VLA-JEPA#data-preparation). LIBERO uses four suites; Simpler combines Bridge and Fractal.
- **RoboCasa-GR1:** [NVIDIA GR1 data](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-Teleop-Sim) with [DIAL](https://github.com/xpeng-robotics/DIAL#robocasa-gr1-simulation-data) wrist EEF replay sidecars. Wrist EEF augments 29D (joint) action to 47D (joint + EEF); evaluation executes the 29 joint targets.
- **RoboTwin:** [Fast-WAM data](https://huggingface.co/datasets/yuanty/robotwin2.0-fastwam), 50 clean demonstrations per task.

</details>

### 3. Prepare model

**Pretrained weights.** The default recipe uses [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) as the VLM and frozen [LingBot-Vision-Large](https://huggingface.co/robbyant/lingbot-vision-vit-large) as the visual teacher. Pretrained model loaders require existing local checkpoint paths, so make sure you have prepared them in advance.
```bash
hf download Qwen/Qwen3-VL-2B-Instruct --local-dir /path/to/weights/Qwen3-VL-2B-Instruct
hf download robbyant/lingbot-vision-vit-large --local-dir /path/to/weights/lingbot-vision-vit-large
```

**VLD-WAM weights.** We release four model weights (DiT-L) at this [model repository](https://huggingface.co/Robbyant-Research/VLD-WAM), including:

| Subdirectory | Training data |
| --- | --- |
| `vldwam_ff_robocasa_lingbot_l` | RoboCasa-GR1 (1000-demo) |
| `vldwam_ff_libero_lingbot_l` | LIBERO |
| `vldwam_ff_simpler_lingbot_l` | Fractal and Bridge |
| `vldwam_ff_robotwin_lingbot_l` | RoboTwin clean-only 50-demo |

Before evaluation, set `framework.vlm.checkpoint` and `framework.vision_teacher.checkpoint` in the checkpoint's `config.yaml` to the local directories above.

<details>
<summary>Other model recipes</summary>

For other visual teachers, download the selected teacher below and set `framework.vision_teacher.family` and `framework.vision_teacher.checkpoint`. Each checkpoint path is a local directory. Teacher adapters are included in the code.

| Teacher / `family` | Download and directory contents |
| --- | --- |
| DINOv3 / `dino` | Full [DINOv3-ViT-L](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) model and image processor |
| V-JEPA 2 / `vjepa2` | Full [V-JEPA 2 ViT-L](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) model and video processor |
| V-JEPA 2.1 / `vjepa2_1` | Download [vjepa2_1_vitl_dist_vitG_384.pt](https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt) into a checkpoint directory |
| Qwen3-VL / `qwen` | Reuse the complete Qwen3-VL-2B-Instruct directory above |
| Wan2.2 VAE / `wan` | Download only `Wan2.2_VAE.pth` from [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/main) |
| FLUX.2 VAE / `flux` | Download `vae/` from [FLUX.2-Klein-Base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B/tree/main/vae); keep `vae/diffusion_pytorch_model.safetensors` under the checkpoint directory |
| VGGT-Omega / `vggt` | Download `vggt_omega_1b_512.pt` or `vggt_omega_1b_416_reproduce.pt` from [VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega) into a checkpoint directory |

Use the matching [teacher launcher](scripts/ablations/) and override its checkpoint path, for example:

```bash
bash scripts/ablations/train_teacher_dino.sh \
  framework.vision_teacher.checkpoint=/path/to/weights/dinov3-vitl16-pretrain-lvd1689m
```

</details>

### 4. Configure

Each run combines **base + model + data**. Fill the entries with `# TBD` in the selected files:

| File | Set before training |
| --- | --- |
| [base.yaml](configs/base.yaml) | `run_root_dir` and `wandb.entity` |
| [ff.yaml](configs/model/ff.yaml) | `framework.vlm.checkpoint` and `framework.vision_teacher.checkpoint` |
| [Data YAML](configs/data/) | `datasets.action_data.data_root_dir` |


## Training

| Launcher | Training |
| --- | --- |
| [scripts/train/libero.sh](scripts/train/libero.sh) | LIBERO, 40k steps |
| [scripts/train/robocasa100.sh](scripts/train/robocasa100.sh) | GR1, first 100 demos per task, 40k steps |
| [scripts/train/robocasa.sh](scripts/train/robocasa.sh) | GR1, all 1000 demos per task, 160k steps |
| [scripts/train/simpler.sh](scripts/train/simpler.sh) | Bridge + Fractal, 40k steps |
| [scripts/train/robotwin.sh](scripts/train/robotwin.sh) | RoboTwin clean, 40k steps |

**Defaults:** DiT-B, 32 samples/GPU × 8 GPUs = 256 batch size. Use Hydra `key=value` to override configs, *e.g.*, `framework.action_model.type=DiT-L`. We use `shared_layers=-4` by default, yielding 12 shared layers followed by 4 MoT layers in DiT. It performs similarly with full MoT. `run_id` follows `vldwam_<model>_<data>_<teacher>_<size>` automatically unless specified. Outputs go to `<run_root_dir>/<run_id>/`, including resolved `config.yaml`, `dataset_statistics.json`, resumable checkpoints, and `final_model/pytorch_model.pt`. Keep config and statistics with the weights. Training resumes the latest state by default; choose a different `run_id` for each new experiment.

For example, run a RoboCasa training with DiT-L:
```bash
bash scripts/train/robocasa.sh framework.action_model.type=DiT-L
# output at <run_root_dir>/vldwam_ff_robocasa_lingbot_l
```


## Evaluation

### 1. Prepare simulator

Use the [training environment](#setup) for policy inference and a separate environment below for each simulator. Keep the editable checkouts; NVIDIA drivers supporting EGL/Vulkan are required.

<details>
<summary><a href="https://github.com/Lifelong-Robot-Learning/LIBERO">LIBERO</a> · Python 3.8</summary>

```bash
conda create -n libero python=3.8 -y
conda activate libero

git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git /path/to/LIBERO
git -C /path/to/LIBERO checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01

pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 torchaudio==0.11.0 --extra-index-url https://download.pytorch.org/whl/cu113
pip install -r /path/to/VLD-WAM/evaluation/libero/requirements.txt
pip install -e /path/to/LIBERO
```

</details>

<details>
<summary><a href="https://github.com/sylvestf/LIBERO-plus">LIBERO-Plus</a> · Python 3.8</summary>

```bash
conda create -n libero-plus python=3.8 -y
conda activate libero-plus

git clone https://github.com/sylvestf/LIBERO-plus.git /path/to/LIBERO-plus
git -C /path/to/LIBERO-plus checkout 4976dc30028e805ff8094b55501d532c48fec182

pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 torchaudio==0.11.0 --extra-index-url https://download.pytorch.org/whl/cu113
pip install -r /path/to/VLD-WAM/evaluation/libero/requirements.txt
pip install -e /path/to/LIBERO-plus
```

</details>

<details>
<summary><a href="https://github.com/robocasa/robocasa-gr1-tabletop-tasks">RoboCasa-GR1</a> · Python 3.10</summary>

```bash
conda create -n robocasa python=3.10 -y
conda activate robocasa

git clone https://github.com/robocasa/robocasa-gr1-tabletop-tasks.git /path/to/RoboCasa-GR1
git -C /path/to/RoboCasa-GR1 checkout 4840e671596f93ca03651524b9f72ffb1aadfeff

pip install -r /path/to/VLD-WAM/evaluation/robocasa/requirements.txt
pip install -e /path/to/RoboCasa-GR1 --no-deps
```

</details>

<details>
<summary><a href="https://github.com/simpler-env/SimplerEnv">Simpler-Env</a> · Python 3.10</summary>

```bash
conda create -n simpler python=3.10 -y
conda activate simpler

git clone https://github.com/simpler-env/SimplerEnv.git /path/to/SimplerEnv
git -C /path/to/SimplerEnv checkout eddb5690749a1e34267807c0f7b5eede323918d7
git -C /path/to/SimplerEnv submodule update --init --recursive

pip install -r /path/to/VLD-WAM/evaluation/simpler/requirements.txt
pip install -e /path/to/SimplerEnv/ManiSkill2_real2sim
pip install -e /path/to/SimplerEnv
```

</details>

<details>
<summary><a href="https://github.com/RoboTwin-Platform/RoboTwin">RoboTwin 2.0</a> · Python 3.10</summary>

```bash
conda create -n robotwin python=3.10 -y
conda activate robotwin

git clone https://github.com/RoboTwin-Platform/RoboTwin.git /path/to/RoboTwin
git -C /path/to/RoboTwin checkout bf44be51cf5717a5595ce59447f2cf5263d2aa95

# CUDA 12 toolkit (nvcc)
bash /path/to/VLD-WAM/evaluation/robotwin/setup_simulator.sh /path/to/RoboTwin
```

</details>

### 2. Prepare assets

LIBERO-Plus, RoboCasa-GR1, and RoboTwin 2.0 require additional assets: [libero-plus.tar.gz](https://huggingface.co/datasets/Robbyant-Research/VLD-WAM-Data/resolve/main/assets/libero-plus.tar.gz), [robocasa-gr1.tar.gz](https://huggingface.co/datasets/Robbyant-Research/VLD-WAM-Data/resolve/main/assets/robocasa-gr1.tar.gz), [robotwin.tar.gz](https://huggingface.co/datasets/Robbyant-Research/VLD-WAM-Data/resolve/main/assets/robotwin.tar.gz). Each archive contains a top-level `assets/` directory:

```bash
tar -xzf /path/to/libero-plus.tar.gz -C /path/to/LIBERO-plus/libero/libero
tar -xzf /path/to/robocasa-gr1.tar.gz -C /path/to/RoboCasa-GR1/robocasa/models
tar -xzf /path/to/robotwin.tar.gz -C /path/to/RoboTwin
```

### 3. Evaluate

| Benchmark | Launcher in `scripts/eval/` |
| --- | --- |
| LIBERO | `libero.sh` |
| LIBERO-Plus | `libero_plus.sh` |
| RoboCasa-GR1 | `robocasa.sh` |
| Simpler-Env | `simpler.sh` |
| RoboTwin 2.0 | `robotwin.sh` |

Running evaluation requires a training environment (`MODEL_PYTHON`) and a specific simulator environment (`SIM_PYTHON`). Launchers require a checkpoint path and use available GPUs by default:

```bash
cd /path/to/VLD-WAM
export MODEL_PYTHON=/path/to/vld-wam/bin/python
export SIM_PYTHON=/path/to/sim/bin/python

# E.g., evaluate the RoboCasa checkpoint with all GPUs
bash scripts/eval/robocasa.sh \
  /path/to/vldwam_ff_robocasa_lingbot_l/final_model/pytorch_model.pt
# E.g., use 4 GPUs
bash scripts/eval/robocasa.sh \
  /path/to/vldwam_ff_robocasa_lingbot_l/final_model/pytorch_model.pt 4
```

LIBERO/Plus automatically generate their path config under `results/.libero/`; no need to edit the checkout's `libero/config.yaml`. For `run/final_model/pytorch_model.pt`, keep `config.yaml` and `dataset_statistics.json` in `run/`. LIBERO shards by suite, LIBERO-Plus by category, and the other launchers by task. Each worker uses one persistent policy server.

**Results:** `results/<run_id>/<benchmark>/` contains episode JSON, logs, videos and a complete-run `summary.json`. Repeat the same command to resume; checkpoint, simulator and protocol must match. Video quotas default to two successes + two failures/folder; LIBERO/Plus apply this quota to each whole suite/category. Reprint metrics with:
```bash
# E.g., report RoboCasa performance
python evaluation/report_metrics.py results/vldwam_ff_robocasa_lingbot_l
```

<details>
<summary>Default protocols and overrides</summary>

| Benchmark | Default evaluation |
| --- | --- |
| LIBERO | 50 episodes/task, spatial/object/goal/long (`libero_10`); 250/280/300/520 steps after 10 settling steps; seed 7; equal-suite mean |
| LIBERO-Plus | 10,030 cases, one rollout/case; 520 steps after 10 settling steps, seed 7; seven categories and episode mean |
| RoboCasa-GR1 | 50 episodes × 24 tasks, 720 steps, seeds 7–56; any-step success, equal-task mean |
| Simpler-Env | Visual matching, 960 episodes; VLA-JEPA temporal ensemble and 120 steps for all four WidowX tasks; final-step success, four-task mean per embodiment |
| RoboTwin 2.0 | 100 episodes × 50 tasks/condition, seed 42, unseen instructions; clean → clean / random task means |

- **Task selection:** RoboCasa-GR1/RoboTwin accept `--tasks`; Simpler-Env `--suites google` / `--suites widowx` selects one robot; RoboTwin `--suites clean` / `--suites random` selects one condition. These launchers cap worker count by the selected tasks.
- **LIBERO/Plus:** `--suites libero_goal` or `--categories "Sensor Noise"` selects groups; `--num-trials-per-task` overrides episode count. Whole suites/categories are assigned round-robin to workers, capped at the number of selected groups. Rollout options use the same flat `--option-name` format as the other launchers.
- **Runtime:** `CUDA_VISIBLE_DEVICES` selects numeric GPU IDs; `RENDER_GPU` reserves a renderer GPU; `BASE_PORT` sets ports; `CHECKPOINT_PATH_MAP='{"/old/weights":"/new/weights"}'` relocates foundation weights. Python entry points expose further options via `--help`.

</details>


## Layout

```text
VLD-WAM/
├── configs/           # Hydra training recipes
│   ├── model/         # Feedforward, denoising, and FLUX variants
│   ├── data/          # Benchmark datasets
│   └── runtime/       # Accelerate and DeepSpeed
├── model/             # Policies, visual teachers, preprocessing
├── training/          # Training loop and data loaders
├── evaluation/        # Benchmark clients, simulators, policy server
├── scripts/
│   ├── lib/           # Shared launcher helpers
│   ├── train/         # LIBERO, RoboCasa, Simpler, RoboTwin
│   ├── eval/          # Benchmark evaluation launchers
│   └── ablations/     # Training ablations
└── docs/              # Project page
```


<!-- ## Citation
If you find this work helpful, please consider citing:
```bibtex
@article{huang2026vldwam,
  title={Beyond Generative Modeling: Harnessing Visual Latent Dynamics for Action Learning},
  author={Huang, Jiangyong and Hu, Yubin and Liu, Mengya and Zhu, Song-Chun and Jia, Baoxiong and Huang, Siyuan and Xue, Nan},
  journal={arXiv preprint arXiv:2612.xxxxx},
  year={2026}
}
``` -->


## Acknowledgements

Built on [VLA-JEPA](https://github.com/ginwind/VLA-JEPA), [starVLA](https://github.com/starVLA/starVLA), [GR00T](https://github.com/NVIDIA/Isaac-GR00T), and the visual-teacher and benchmark projects linked above. [LICENSE](LICENSE) contains the project license and third-party attributions; adapted files retain their upstream notices.
