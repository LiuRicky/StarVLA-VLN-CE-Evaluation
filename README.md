# StarVLA VLN-CE Evaluation

This repository contains the VLN-CE evaluation files for StarVLA, including online Qwen-VL evaluation through the StarVLA websocket model server.

## Installation

Create and activate a conda environment (cannot exceed 3.10):

```bash
conda create -n starvla-vlnce-eval python=3.10 -y
conda activate starvla-vlnce-eval
```

Install [PyTorch](https://pytorch.org/get-started/previous-versions/), for example PyTorch 2.6.0 with CUDA 12.4:

```bash
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

Install NumPy 1.x before building Habitat-Sim:

```bash
pip install numpy==1.26.0
```

> NOTE:
> Keep `numpy<2` for Habitat-Sim 0.1.7 and OpenCV compatibility. NumPy 2.x can trigger errors such as `_ARRAY_API not found`, `numpy.core.multiarray failed to import`, or native segmentation faults because some modules were compiled against NumPy 1.x.

Install Habitat Sim 0.1.7:

```bash
git clone --branch v0.1.7 git@github.com:facebookresearch/habitat-sim.git
cd habitat-sim
# Follow the official build-from-source instructions.
pip install -r requirements.txt
python setup.py install --headless
```

Might be useful for EGL/headless rendering:

```bash
sudo apt-get update || true
sudo apt-get install -y --no-install-recommends \
     libjpeg-dev libglm-dev libgl1-mesa-glx libegl1-mesa-dev mesa-utils xorg-dev freeglut3-dev

sudo apt install --reinstall libglvnd0
```

Install Habitat Lab 0.1.7:

```bash
git clone --branch v0.1.7 git@github.com:facebookresearch/habitat-lab.git
cd habitat-lab
pip install -r requirements.txt
python -m pip install -r habitat_baselines/rl/requirements.txt
python -m pip install -r habitat_baselines/rl/ddppo/requirements.txt
python setup.py develop --all
```

To resolve NumPy compatibility issues, apply the following hotfix from this evaluation repository:

```bash
python scripts/habitat_sim_autofix.py
```

Install VLN-CE evaluation dependencies:

```bash
pip install -r requirements.txt
```

Fix WebDataset version for VLN-CE compatibility:

```bash
pip install webdataset==0.1.103
```

The Qwen-VL model is not loaded locally by the evaluator. Start the StarVLA Qwen-VL websocket servers separately before evaluation. For multi-GPU evaluation, the evaluator expects consecutive server ports, for example `6694-6701` for 8 GPUs.

## Data Preparation

### Scenes: Matterport3D

Matterport3D (MP3D) scene reconstructions are used. The official Matterport3D download script (`download_mp.py`) can be accessed by following the instructions on their [project webpage](https://niessner.github.io/Matterport/). The scene data can then be downloaded:

```bash
# requires running with python 2.7
python download_mp.py --task habitat -o data/scene_datasets/mp3d/
```

Extract such that it has the form `data/scene_datasets/mp3d/{scene}/{scene}.glb`. There should be 90 scenes.

### Episodes: Room-to-Room (R2R)

The `R2R_VLNCE` dataset is a port of the Room-to-Room (R2R) dataset created by [Anderson et al.](http://openaccess.thecvf.com/content_cvpr_2018/papers/Anderson_Vision-and-Language_Navigation_Interpreting_CVPR_2018_paper.pdf) for use with the [Matterport3DSimulator](https://github.com/peteanderson80/Matterport3DSimulator) (MP3D-Sim). For details on porting to 3D reconstructions, please see the [VLN-CE paper](https://arxiv.org/abs/2004.02857). `R2R_VLNCE_v1-3` is a minimal version of the dataset and `R2R_VLNCE_v1-3_preprocessed` runs baseline models out of the box. See the [dataset page](https://jacobkrantz.github.io/vlnce/data) for format, contents, and a changelog. We encourage use of the most recent version (`v1-3`).

| Dataset | Extract path | Size |
| --- | --- | --- |
| [R2R_VLNCE_v1-3.zip](https://drive.google.com/file/d/1T9SjqZWyR2PCLSXYkFckfDeIs6Un0Rjm/view) | `data/datasets/R2R_VLNCE_v1-3` | 3 MB |
| [R2R_VLNCE_v1-3_preprocessed.zip](https://drive.google.com/file/d/1fo8F4NKgZDH-bPSdVU3cONAkt5EW-tyr/view) | `data/datasets/R2R_VLNCE_v1-3_preprocessed` | 250 MB |

### Episodes: Room-Across-Room (RxR)

Download: [RxR_VLNCE_v0.zip](https://drive.google.com/file/d/145xzLjxBaNTbVgBfQ8e9EsBAV8W-SM0t/view)

About the [Room-Across-Room dataset](https://ai.google.com/research/rxr/) (RxR):

- multilingual instructions (English, Hindi, Telugu)
- an order of magnitude larger than existing datasets
- varied paths to break a shortest-path-to-goal assumption

RxR was ported to continuous environments originally for the [RxR-Habitat Challenge](https://ai.google.com/research/rxr/habitat). The dataset has `train`, `val_seen`, `val_unseen`, and `test_challenge` splits with both Guide and Follower trajectories ported.

The config files expect the datasets under the standard `data/` paths:

- R2R config: `vlnce_baselines/config/r2r_baselines/qwenvl.yaml`
- RxR config: `vlnce_baselines/config/rxr_baselines/qwenvl.yaml`

> TIP:
> Remember to update the corresponding `DATA_PATH` values in `habitat_extensions/config/rxr_vlnce_english_task.yaml` and `habitat_extensions/config/vlnce_task.yaml` if your datasets are stored in different locations.

The default output directory is:

```bash
eval_out/
```

Evaluation videos and JSON results will be written under dataset-specific subdirectories in `eval_out/`.

## Evaluation

First make sure the Qwen-VL websocket servers are running on the target ports. Then run either R2R or RxR evaluation.

### R2R

```bash
SERVER_HOST=127.0.0.1 PORT=6694 bash scripts/eval/r2r_qwenvl.sh 8 0 0,1,2,3,4,5,6,7
```

### RxR

```bash
SERVER_HOST=127.0.0.1 PORT=6694 bash scripts/eval/rxr_qwenvl.sh 8 0 0,1,2,3,4,5,6,7
```

Arguments, which you may adjust based on your GPUs:

```text
8                 total number of chunks
0                 starting chunk index
0,1,2,3,4,5,6,7 GPU list / local worker list
```

With `PORT=6694` and 8 GPUs, the evaluator connects to:

```text
127.0.0.1:6694
127.0.0.1:6695
127.0.0.1:6696
127.0.0.1:6697
127.0.0.1:6698
127.0.0.1:6699
127.0.0.1:6700
127.0.0.1:6701
```

After evaluation finishes, compute metrics with:

```bash
python scripts/eval_jsons.py eval_out/Qwen3-VL-Nav/VLN-CE-v1/val_unseen/ 8
```

```bash
python scripts/eval_jsons.py eval_out/Qwen3-VL-Nav/RxR-VLN-CE-v1/val_unseen/ 8
```

Replace the result directory with the actual output path if your run uses a different `VIDEO_PATH`, dataset, or split.

## Acknowledgements

This evaluation code builds on and benefits from the following open-source projects:

- [Habitat-Sim](https://github.com/facebookresearch/habitat-sim)
- [Habitat-Lab](https://github.com/facebookresearch/habitat-lab)
- [VLN-CE](https://github.com/jacobkrantz/VLN-CE)
- [NaVILA](https://github.com/AnjieCheng/NaVILA)
