# BAHSD for Sequential Recommendation

Official PyTorch implementation of BAHSD: Bridging the Long-tail Gap via Adaptive Distillation in Black-box Sequential Recommendation.

Based on the distillation framework from [recsys-extraction-attack](https://github.com/yueeeeeeee/recsys-extraction-attack). **Our contribution** is the BAHSD trainer in `scripits/bahsd_integration.py`.

---

## Quick start

```bash
# 0) Install dependencies
pip install -r requirements.txt

# 1) Download datasets (Beauty + ML-1M; not bundled in this repo)
python scripits/download_datasets.py --dataset all --preprocess

# 2) Train teacher — or download pretrained weights
python train.py --dataset_code beauty --model_code bert --device cpu
# python scripits/download_pretrained.py --section teachers --verify

# 3) Run BAHSD (tier analysis runs automatically at the end)
python scripits/run_bahsd_cli.py \
  --dataset_code beauty --model bert --teacher bert \
  --num_generated_seqs 5000 --seed 98765 --export_suffix default

# 4) Read results
# experiments/distillation_rank_bahsd/.../beauty/logs/evaluation_summary.json
```

---

## Method overview

BAHSD builds three sequence views and optimizes five losses:

- **L1–L3**: KL + ranking on 50% / 75% / 100% item-retained views (teacher–student alignment)
- **L4**: Symmetric KL between student outputs on augmented views (consistency)
- **L5**: InfoNCE on student hidden states (contrastive)

Total loss: `λ1·L1 + λ2·L2 + λ3·L3 + λ4·L4 + λ5·L5`

---

## Project layout

| Path | Role |
|------|------|
| `scripits/bahsd_integration.py` | **BAHSD core** — trainer & losses |
| `scripits/run_bahsd_cli.py` | Main CLI entry |
| `scripits/run_bahsd_experiment.py` | Ablation / hyperparameter sweeps |
| `scripits/download_datasets.py` | Download Beauty / ML-1M |
| `scripits/download_pretrained.py` | Download teacher & student checkpoints |
| `train.py` | Teacher supervised training |
| `distillation_tier_analysis.py` | Optional standalone tier re-evaluation |
| `REPRODUCE.md` | Exact commands for main & ablation experiments |
| `DATA.md` | Dataset licenses & download |

---

## Evaluation

**Tier analysis (head / mid / tail users) is built into BAHSD training.** After `run_bahsd_cli.py` finishes, check:

- `logs/test_metrics.json` — overall metrics
- `logs/tier_results.json` — per-tier metrics
- `logs/evaluation_summary.json` — combined report

Optional standalone re-evaluation: `distillation_tier_analysis.py` (requires `--student_root`).

---

## Pretrained checkpoints

Manifest 包含 **4 个教师** + **4 个 BAHSD 学生**（Beauty / ML-1M × BERT / SAS 主实验），见 [checkpoints/manifest.json](checkpoints/manifest.json)。

1. Upload `.pth` files to Zenodo / Hugging Face / Google Drive ([guide](checkpoints/README.md))
2. Fill `url` and `sha256` in `checkpoints/manifest.json`
3. Run:

```bash
python scripits/download_pretrained.py --verify              # all
python scripits/download_pretrained.py --section teachers  # teachers only
python scripits/download_pretrained.py --only bert2bert/beauty/default
```

Or train from scratch with `train.py` + `run_bahsd_cli.py` ([REPRODUCE.md](REPRODUCE.md)).

GitHub About / Topics template: [GITHUB.md](GITHUB.md).

---

## Reproducibility

- Default seed: **98765** (`--seed` on BAHSD CLI)
- Test negatives: fixed seed 98765 in `set_template`
- Autoregressive sequence generation in the upstream distiller still uses unseeded randomness


---

## 0. environment and data

```bash
pip install -r requirements.txt

# download Beauty + ML-1M（see DATA.md）
python scripits/download_datasets.py --dataset all --preprocess

```

| dataset | path |
|--------|------|
| Amazon Beauty | `data/beauty/beauty.csv` |
| ML-1M | `data/ml-1m/ratings.dat` 等 |

教师权重默认路径：`experiments/{model}/{dataset}/models/best_acc_model.pth`

---

## 1. default hyperparameters

| 参数 | 值 |
|------|-----|
| `dropout_ratio_1` / `dropout_ratio_2` | 0.5 / 0.75 |
| `lambda_1` ~ `lambda_5` | 1.0 / 1.0 / 1.0 / 0.5 / 0.1 |
| `temperature` | 4.0 |
| `infonce_temperature` | 0.1 |
| `num_negatives` | 256 |
| `num_generated_seqs` | 5000 |
| `seed` | 98765 |
| 分层方法 | CDF（head=0.8, tail=0.6） |

L1–L3 内部混合：`0.7 × ranking + 0.3 × KL`（见 `bahsd_integration.py`）。

---

## 2. main experiments（4 groups：Beauty / ML-1M × BERT / SAS）

### 2.1 train the teacher

```bash
python train.py --dataset_code beauty --model_code bert --device cpu
python train.py --dataset_code beauty --model_code sas --device cpu
python train.py --dataset_code ml-1m --model_code bert --device cpu
python train.py --dataset_code ml-1m --model_code sas --device cpu
```

### 2.2 BAHSD distillation

**Beauty — BERT→BERT**

```bash
python scripits/run_bahsd_cli.py \
  --dataset_code beauty --model bert --teacher bert \
  --dropout_ratio_1 0.5 --dropout_ratio_2 0.75 \
  --lambda_1 1.0 --lambda_2 1.0 --lambda_3 1.0 --lambda_4 0.5 --lambda_5 0.1 \
  --temperature 4.0 --infonce_temperature 0.1 --num_negatives 256 \
  --num_generated_seqs 5000 --seed 98765 --export_suffix default
```

**Beauty — SAS→SAS**

```bash
python scripits/run_bahsd_cli.py \
  --dataset_code beauty --model sas --teacher sas \
  --dropout_ratio_1 0.5 --dropout_ratio_2 0.75 \
  --lambda_1 1.0 --lambda_2 1.0 --lambda_3 1.0 --lambda_4 0.5 --lambda_5 0.1 \
  --temperature 4.0 --infonce_temperature 0.1 --num_negatives 256 \
  --num_generated_seqs 5000 --seed 98765 --export_suffix default
```

**ML-1M — BERT→BERT**

```bash
python scripits/run_bahsd_cli.py \
  --dataset_code ml-1m --model bert --teacher bert \
  --dropout_ratio_1 0.5 --dropout_ratio_2 0.75 \
  --lambda_1 1.0 --lambda_2 1.0 --lambda_3 1.0 --lambda_4 0.5 --lambda_5 0.1 \
  --temperature 4.0 --infonce_temperature 0.1 --num_negatives 256 \
  --num_generated_seqs 5000 --seed 98765 --export_suffix default
```

**ML-1M — SAS→SAS**

```bash
python scripits/run_bahsd_cli.py \
  --dataset_code ml-1m --model sas --teacher sas \
  --dropout_ratio_1 0.5 --dropout_ratio_2 0.75 \
  --lambda_1 1.0 --lambda_2 1.0 --lambda_3 1.0 --lambda_4 0.5 --lambda_5 0.1 \
  --temperature 4.0 --infonce_temperature 0.1 --num_negatives 256 \
  --num_generated_seqs 5000 --seed 98765 --export_suffix default
```

Windows PowerShell：

```powershell
python scripits/run_bahsd_cli.py --dataset_code beauty --model bert --teacher bert --num_generated_seqs 5000 --seed 98765 --export_suffix default
```

---

## 3. ablation experiment

与 `scripits/run_bahsd_beauty_bert.sh` 一致（可将 `--num_generated_seqs` 改为 500 做快速验证）：

| ID | description | `export_suffix` | 关键差异 |
|----|------|-----------------|----------|
| 1 | Full BAHSD | `default` | 默认 λ |
| 2 | No L4（Contrastive） | `no_l4` | `lambda_4=0` |
| 3 | No L5（InfoNCE） | `no_l5` | `lambda_5=0` |
| 4 | Only L3+L5 | `only_l3l5` | `lambda_1=lambda_2=lambda_4=0` |
| 5 | enhance L4 | `high_l4` | `lambda_4=1.0` |
| 6 | enhance L5 | `high_l5` | `lambda_5=0.5` |
| 7 | Dropout 0.3/0.6 | `dr03_06` | 更激进 dropout |
| 8 | Dropout 0.7/0.9 | `dr07_09` | 更保守 dropout |
| 9 | Low temperature | `low_temp` | `T=2, τ=0.07` |
| 10 | High temperature | `high_temp` | `T=8` |

**Ablation example（No L4）**

```bash
python scripits/run_bahsd_cli.py \
  --dataset_code beauty --model bert --teacher bert \
  --lambda_1 1.0 --lambda_2 1.0 --lambda_3 1.0 --lambda_4 0.0 --lambda_5 0.1 \
  --temperature 4.0 --seed 98765 --export_suffix no_l4
```

batch for ablation：

```bash
bash scripits/run_bahsd_beauty_bert.sh
```

---

## 4. Results document

The output of BAHSD is like：

```
experiments/distillation_rank_bahsd/{teacher}2{student}_bahsd_dr0.5_0.75_l1.0_1.0_1.0_0.5_0.1_t4.0_{suffix}/{dataset}/
├── bahsd_experiment_config.json   # haperparameters + seed
├── models/best_acc_model.pth     # best weight of student
└── logs/
    ├── test_metrics.json         # the overall of Recall/NDCG/...
    ├── tier_results.json         # head/mid/tail metrics
    └── evaluation_summary.json   # all of the metrics
```

---

## 5. Optional: Independent layer-wise evaluation

for re-evaluating an already trained student/teacher (no re-distillation)：

```bash
python distillation_tier_analysis.py \
  --dataset_code beauty --model_code bert --bb_model_code bert \
  --teacher_root experiments/bert/beauty \
  --student_root experiments/distillation_rank_bahsd/bert2bert_bahsd_dr0.5_0.75_l1.0_1.0_1.0_0.5_0.1_t4.0_default/beauty \
  --seed 98765
```
---

## 6. Random Seed Specification

| Scope | Control |
|--------|----------|
| Global | `--seed` → `fix_random_seed_as()` |
| Test negative sampling | `test_negative_sampling_seed=98765`（`set_template`） |
| BERT training masking | `model_init_seed` / `dataloader_random_seed` |
| BAHSD sequence truncation Ratios / InfoNCE | `BAHSDDistillationTrainer` inside `torch.Generator(seed)` |



## 7. Randomness in Autoregressive Generation (Important)
In the upstream trainer/distiller.py, when the teacher autoregressively generates pseudo sequences, torch.rand / torch.randint are used to construct random labels, which are not bound to --seed. Therefore:

Under the same --seed, the BAHSD training phase (sequence dropout, InfoNCE, etc.) is partially reproducible;

The generated data and final metrics may vary slightly with PyTorch version, hardware, or run order;

For paper‑level reproducibility, it is recommended to fix the PyTorch version and save the gen_data/ or full experiments/ artifacts for comparison.

---

## Citation

If you use this code, please cite our paper:

```bibtex
@misc{zhou2026bahsdbridginglongtailgap,
      title={BAHSD: Bridging the Long-tail Gap via Adaptive Distillation in Black-box Sequential Recommendation}, 
      author={Xi Zhou and Famin Wu and Mingming Li and Hongyue Zhang and Jiao Dai and Jizhong Han and Tao Guo},
      year={2026},
      eprint={2606.03091},
      archivePrefix={arXiv},
      primaryClass={cs.IR},
      url={https://arxiv.org/abs/2606.03091}, 
}

---

## License

This repository is released under the [MIT License](LICENSE).  
Third-party **datasets are not included**; follow [DATA.md](DATA.md) for Beauty and MovieLens terms.
