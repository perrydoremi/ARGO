## ARGO: Agentic Reconstruction of Physics-Grounded Growing Orchards from Videos

<p align="center">
  <a href="https://arxiv.org/abs/2612.01946"><img src="https://img.shields.io/badge/Paper-arXiv-c94c4c" alt="Paper"></a>
  <a href="https://perrydoremi.github.io/ARGO/"><img src="https://img.shields.io/badge/Project-Page-3a82c9" alt="Project page"></a>
</p>

![An orchard row reconstructed by ARGO from a video and grown from dormant to bud break, bloom and harvest](docs/figures/argo_showcase_poster.jpg)

## 🎯 Overview

ARGO turns a video of an orchard row into a simulation-ready Isaac Sim scene whose trees bend under load and grow through the season. 

**Input:** the frames of a video filmed along one side of an orchard row.

**Output:** `scene.usd`, the dormant row with its trees and background. Every tree is an L-TreeSim tree, so the same row can be grown to any stage of the season and simulated in PhysX.

![The ARGO pipeline](docs/figures/pipeline.jpg)

## 🛠️ Setup

Requirements: Linux x86_64 with glibc 2.35 or newer (Ubuntu 22.04 or later), an NVIDIA RTX GPU with a driver for CUDA 12.1 or newer, git and curl. No root is needed. We tested on RTX A6000 GPUs, and the installation takes about 60 GB.

**1. Install the environments**

```bash
git clone https://github.com/perrydoremi/ARGO.git
cd ARGO
scripts/install.sh            # environments, backends and weights, then a table of what is installed
source .venv/bin/activate
```

`scripts/install.sh` builds one environment per backend, because their version pins conflict. Running it again skips what is installed, and `scripts/install.sh --verify` prints the table. The scripts accept NVIDIA's licence terms for Isaac Sim on your behalf (`OMNI_KIT_ACCEPT_EULA=YES`).

| Backend | Where | Version |
|---|---|---|
| ARGO (command line, agents, refinement, L-TreeSim) | `.venv` | Python 3.12, torch 2.3.1 for CUDA 12.1, nvdiffrast 0.4.0 |
| COLMAP | `.envs/colmap` | 3.13.0 with CUDA |
| FoundationStereo | `.envs/foundation_stereo`, `third_party/FoundationStereo` | weights `23-51-11` |
| Material Palette | `.envs/matpal`, `third_party/MaterialPalette` | with Stable Diffusion 1.5 |
| Isaac Sim | `.envs/isaac` | 6.0.1 |

**2. Set the API key**

The three agents run on Claude (Claude Opus 5.5 in the paper) and need an Anthropic API key. Use either line:

```bash
export ANTHROPIC_API_KEY=<your key>            # for this shell
echo "ANTHROPIC_API_KEY=<your key>" > .env     # or once, kept in the checkout (git-ignored)
```

`scripts/install.sh --verify` reports whether the key is found and accepted.

**3. Choose the GPUs (optional)**

ARGO uses every GPU of the machine by default. To keep all of its processes on some of them, give their ids as `nvidia-smi` lists them. Use either line:

```bash
export ARGO_GPUS=0,1                  # for this shell
echo "ARGO_GPUS=0,1" >> .env          # or once, kept in the checkout
```

`--gpus 0,1` on a command does the same for that command.

## 📊 Data

Download the data from [Box](https://cornell.box.com/s/f15dxwl7nuxrdvvtprk1ookj8364jz8g). The shared folder holds the frames of the six field rows and the original recordings:

```
orchard-video
├── frames                   # the video frames ARGO runs on (10 GB)
│   ├── o-sunny              # a commercial orchard on a sunny day: 425, 497 and 496 frames
│   │   ├── row1
│   │   │   ├── frame_00001.png
│   │   │   └── ...
│   │   ├── row2
│   │   └── row3
│   └── o-snow               # the orchard with snow on the ground: 540 frames per row
│       ├── row1
│       ├── row2
│       └── row3
└── raw-videos               # the ZED X Mini recordings behind the frames (16 GB), not needed to run ARGO
```

Open `frames`, click **Download** on `o-sunny` and on `o-snow`, and unzip them under `data/orchard/`:

```bash
mkdir -p data/orchard
unzip o-sunny.zip -d data/orchard
unzip o-snow.zip  -d data/orchard
```

The frames of a row must end up as `data/orchard/o-sunny/row1/frame_00001.png`, and so on.

## 🚀 Run

`inputs.toml` lists the rows as inputs named `<dataset>_<row>`. One command builds the scene of a row:

```bash
python -m argo.cli all --input o-sunny_row1      # -> outputs/o-sunny_row1/scenes/t0_default/scene.usd
```

`all` runs six stages. Each one reads the outputs of the stages before it and can also run on its own:

```bash
python -m argo.cli recon      --input o-sunny_row1
python -m argo.cli reason     --input o-sunny_row1
python -m argo.cli scene      --input o-sunny_row1 --init
python -m argo.cli refine     --input o-sunny_row1
python -m argo.cli background --input o-sunny_row1
python -m argo.cli tune       --input o-sunny_row1
```

| Stage | What it does |
|---|---|
| `recon` | COLMAP poses on every second frame, FoundationStereo depth on rectified pairs of frames, and fusion into one point cloud with the ground at z = 0 |
| `reason` | The foreground agent labels the trees, posts and wires, sets the metric scale from the post height, and has every tree skeletonized and completed into an initial L-TreeSim tree |
| `scene --init` | The initial trees and the trellis on a plain ground |
| `refine` | Differentiable refinement of every tree against the frames, the stereo depth and the point cloud |
| `background` | The background agent measures the terrain, the ground, the sky and the sun from the frames |
| `tune` | Material Palette extracts the bark and ground materials, then the materials-and-lighting agent tunes them and the lighting against the frames |

Results are cached, so a rerun only redoes what is missing. `--force` recomputes a stage.

> **Note:** COLMAP and the agents are not deterministic, so a rerun gives a slightly different scene. Set `ARGO_SFM_SEED=3407` (any number) to get the same camera poses on every run, at the cost of a slower COLMAP.

Open `scene.usd` in Isaac Sim, or render it from the filmed camera poses:

```bash
python -m argo.cli render --input o-sunny_row1   # -> outputs/o-sunny_row1/scenes/t0_default/renders/
```

## 🌱 Growth and physics

Both act on the finished scene:

```bash
python -m argo.cli grow    --input o-sunny_row1 --time t2 --num-apples 60   # bloom, thinned to 60 apples per tree at harvest -> scenes/t2_spring/
python -m argo.cli grow    --input o-sunny_row1 --time t3                   # harvest -> scenes/t3_autumn/
python -m argo.cli physics --input o-sunny_row1 --scene t3_autumn           # every tree a PhysX articulation, apples on stems that can release
```

Times are `t0` dormant, `t1` bud break, `t2` bloom and `t3` harvest, and any fraction between them, such as `t1.8`. The tree model is documented in [ltreesim/README.md](ltreesim/README.md).

## 📦 Outputs

Everything is written under `outputs/<input>/`:

- `recon/`: camera poses (`sfm/`), stereo depth (`stereo/`), the fused point cloud and the row layout (`fused/`)
- `trees/`: the initial and the refined trees (`initial.json`, `refine.json`) with their meshes
- `background/`, `materials/`, `appearance.json`: the background, the materials and the lighting
- `scenes/<trees>_<background>/`: `scene.usd`, its cameras, and `renders/` under it. `t0_default` is the refined dormant row
- `agents/<agent>/attempt_<k>/`: each agent's transcript, the images it saw, and its verifier's verdict

Pack up a local `scene.usd` for sharing with `tools/export_scene.py`:

```bash
python tools/export_scene.py outputs/o-sunny_row1/scenes/t0_default/scene.usd exported/t0_default --zip
```

## 🌳 Another orchard

Film your own rows following [Filming a row](docs/CAPTURE.md). Put its frames in a folder in the filming order, and add a block to `inputs.toml`:

```toml
[my_row]
input = "data/my_orchard/row1"   # the folder of frame_00001.png, frame_00002.png, ..., relative to inputs.toml
post_height_m = 2.45             # the height of your trellis posts, which sets the metric scale
```

Then run `python -m argo.cli all --input my_row`.

## 🙏 Acknowledgments

This work builds upon:

- [COLMAP](https://github.com/colmap/colmap)
- [FoundationStereo](https://github.com/NVlabs/FoundationStereo)
- [nvdiffrast](https://github.com/NVlabs/nvdiffrast)
- [Material Palette](https://github.com/astra-vision/MaterialPalette)
- [Isaac Sim](https://github.com/isaac-sim/IsaacSim)
- [Poly Haven](https://polyhaven.com)

## 📝 Citation

```bibtex
@article{du2026argo,
  title   = {ARGO: Agentic Reconstruction of Physics-Grounded Growing Orchards from Videos},
  author  = {Du, Ruiming and Lin, Yiyuan and Luo, Rundong and Dai, Yuekun and
             Sheng, Kaiwen and Qiu, Tian and Jin, Daoyuan and Jiang, Yu},
  journal = {arXiv preprint arXiv:2612.01946},
  year    = {2026}
}
```

## 📄 License

- **Code:** [MIT License](LICENSE).
- **Data:** the scanned trees in `ltreesim/data/scans` and the orchard videos and frames on Box are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Flower model** (`asset/usd/flower`): modified from [Blue Flower Animated](https://sketchfab.com/3d-models/blue-flower-animated-c20b1f12833148e09f7f49c3dd444906) by [morphy.vision](https://sketchfab.com/morphy.vision), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Apple model and post textures** (`asset/usd/food_apple_01`, `asset/usd/pole-argo/textures`): from [Poly Haven](https://polyhaven.com), CC0.
- **Third-party tools:** COLMAP, FoundationStereo, nvdiffrast, Material Palette and Isaac Sim are downloaded by `scripts/install.sh` and remain under their own licenses.
