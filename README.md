<div align="center">

<h2><b>Watching the Demo, or Ignoring It?</b><br>Demonstration-Faithful In-Context Imitation for World Action Models</h2>

<p>
Haoyu Zhao<sup>1</sup>, Shanrui Xie<sup>1</sup>, Xingyao Lin<sup>2</sup>, Pin Tang<sup>3</sup>, Xudong Wang<sup>1</sup>, Guibin Zhang<sup>1</sup>, Yeying Jin<sup>1,4</sup>, Ziyi Ye<sup>2</sup>, Shuicheng Yan<sup>1</sup><br>
<sup>1</sup> National University of Singapore &nbsp;·&nbsp; <sup>2</sup> Fudan University &middot; <sup>3</sup> Shanghai Jiao Tong University &nbsp;·&nbsp; <sup>4</sup> Tencent<br>
<sup>&#42;</sup> Equal contribution &nbsp;·&nbsp; <sup>†</sup> Corresponding author
</p>

[![arXiv](https://img.shields.io/badge/arXiv-46586A?style=flat&logo=arxiv&logoColor=FF8A88)](https://arxiv.org/search/?query=Watching%20the%20Demo%2C%20or%20Ignoring%20It%3F%20Demonstration-Faithful%20In-Context%20Imitation%20for%20World%20Action%20Models&searchtype=title)
[![Weights](https://img.shields.io/badge/Weights-46586A?style=flat&logo=huggingface&logoColor=FFD21E)](https://huggingface.co/gulucaptain/RoboKata)
[![Quickstart](https://img.shields.io/badge/Quickstart-46586A?style=flat&logo=readthedocs&logoColor=9BD4FF)](#quickstart)
[![Training](https://img.shields.io/badge/Training-46586A?style=flat&logo=pytorch&logoColor=FF9B75)](#training)
[![中文](https://img.shields.io/badge/%E4%B8%AD%E6%96%87-46586A?style=flat&logo=googletranslate&logoColor=A5E2C3)](docs/README.zh-CN.md)

</div>

**Can a robot complete the task and still ignore the demonstration?** A policy can grasp the correct object while taking a different route or grasping it at a different point. **RoboKata** gives the action branch a direct read of the demonstration. Its predicted next observation determines which demonstration frames matter for the next action.

![Figure 1 showing the kata analogy, RoboKata's demonstration-guided action prediction, and results on RoboKata-Bench and RoboTwin 2.0](docs/assets/robokata-overview.png)

*Figure 1 from the paper. RoboKata uses its predicted video to index a cross-embodiment demonstration and guide action prediction. The right panel shows the benchmark results.*

### Method

- **Demo Cross-Attention (DCA)** lets action tokens attend directly to frozen DINOv2 features extracted from the demonstration.
- **Semantic foresight (SF)** supervises the video branch to predict future observations in the same DINOv2 feature space during training.
- **Foresight Indexing (FI)** matches the predicted video representation against demo frames and biases DCA toward matching frames, without frame-alignment labels.

See [architecture and code map](docs/ARCHITECTURE.md) for the read layers, losses, and inference cache.

### Results reported in the paper

On **RoboKata-Bench**, strict success requires passing the demonstrated waypoints. The paper reports **63.2% strict success** for RoboKata on RoboKata-Bench and **54.3% task success** on six unseen RoboTwin 2.0 tasks with human-video demonstrations. Figure 1 shows the baseline comparisons.

## Checkpoint

| Release | Contents | Download |
| --- | --- | --- |
| **RoboKata** | Official Safetensors adapter, configuration, normalization and integrity receipt | [Hugging Face](https://huggingface.co/gulucaptain/RoboKata) |

The quickstart uses the official RoboKata adapter, its published normalization, the pinned foundation checkpoint, and frozen DINOv2. It runs offline on recordings. Closed-loop benchmark evaluation requires the simulator and benchmark integration described in the paper.

## Quickstart

### 1. Install

From the repository root, use Linux, Python 3.12, and a CUDA GPU. The commands below use the reference PyTorch 2.9.0 build for CUDA 12.6.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/backend${PYTHONPATH:+:$PYTHONPATH}"
```

### 2. Download the model

The downloader fetches the base, DINOv2, the upstream empty-text embedding, and the official adapter with its companion files. Store the assets outside the source checkout.

```bash
export ROBOKATA_ASSETS="$HOME/robokata-assets"
python scripts/download_assets.py --output "$ROBOKATA_ASSETS"
```

### 3. Predict the first action chunk

Use a Franka NPZ or ALOHA HDF5 demonstration and a Franka NPZ query. The query must supply external and left-wrist RGB plus the recorded robot state in the expected format. See [recording format](docs/DATA.md).

```bash
CUDA_VISIBLE_DEVICES=0 python roboicl/infer_pair.py \
  --demo /path/to/demo.npz \
  --query /path/to/query.npz \
  --model "$ROBOKATA_ASSETS/base" \
  --dino "$ROBOKATA_ASSETS/dino" \
  --empty-text "$ROBOKATA_ASSETS/empty_text_emb.pt" \
  --checkpoint "$ROBOKATA_ASSETS/adapter/adapter.safetensors" \
  --adapter-config "$ROBOKATA_ASSETS/adapter/adapter_config.json" \
  --normalization "$ROBOKATA_ASSETS/adapter/normalization.json" \
  --output "$HOME/robokata-results/pair-0000.json"
```

The output contains 16 action targets with 10 values each at 50 Hz. The command uses the full demonstration and the initial query observation and state. See [inference](docs/INFERENCE.md) for output semantics and checkpoint compatibility.

## Training

Prepare recordings and a Demo–Query manifest following the [data guide](docs/DATA.md). The official training run used 25,000 training pairs and 1,200 frozen evaluation pairs. The source tree includes the data preparation code and manifest format. Obtain the original recordings and pair selection separately to reproduce that run.

```bash
cp .env.example .env
# Set asset paths, work directories, and allocated GPUs in .env.
source .env
python roboicl/plan_manifest.py --manifest /path/to/manifest.json --work "$WORK"
bash scripts/prepare.sh
bash scripts/train.sh
```

The [training configuration](configs/train.json) uses four GPUs, batch size 16 per GPU, 20 epochs, and a learning rate of `5e-5`. For the original manifest, exact-length batching yields 368 optimizer updates per epoch. See [training](docs/TRAINING.md) for cache preparation, resuming, and exporting Safetensors.

## Citation

```bibtex
@misc{zhao2026robokata,
  title  = {Watching the Demo, or Ignoring It? Demonstration-Faithful In-Context Imitation for World Action Models},
  author = {Zhao, Haoyu and Xie, Shanrui and Lin, Xingyao and Tang, Pin and
            Wang, Xudong and Zhang, Guibin and Jin, Yeying and Ye, Ziyi and Yan, Shuicheng},
  year   = {2026}
}
```

## License and acknowledgments

See the [license](LICENSE) and [release notes](docs/RELEASE.md#third-party-code-and-assets) for upstream credits and component licenses.
