# GEAM-DRL

Training code for **GEAM-DRL** (Graph Encoding Attention Model based on Deep
Reinforcement Learning for Dynamic Edge User Assignment).

This repository contains the **training pipeline and the dataset generator** only:
- `train.py` — self-critical sequence training of GEAM-DRL;
- `generate_dataset.py` — generates and caches the dynamic EUA dataset;
- model, environment and data utilities required by the above.

Baseline implementations and the per-user decision-time evaluation scripts are
intentionally not included.

## Requirements

Python 3.11 (or 3.10+) and PyTorch. DGL is not required: the GNN server encoder is
implemented as a dense, batched single-layer MGDN over the fully connected server
graph.

```bash
conda create -n geam python=3.11 -y
conda activate geam
pip install torch --index-url https://download.pytorch.org/whl/cu118
pip install numpy==1.24.3 pyyaml tqdm tensorboard matplotlib
```

CPU-only machines can install the CPU build of PyTorch and set `train.device: 'cpu'`;
`train.py` falls back to CPU automatically when CUDA is unavailable.

## Project structure

```
config.yaml            training / data / model configuration
train.py               training loop (SCST)
generate_dataset.py    optional pre-generation of the dataset
data/
  data_generator.py    server/user generation (positions, capacities, sessions, arrivals)
  eua_dataset.py       dataset class + caching
  site-optus-melbCBD.csv  Melbourne CBD base-station data
my_env/
  deua_env.py          dynamic EUA environment (capacity, exit queue, reward)
nets/
  attention_net.py     GEAM-DRL: user encoder, dense MGDN server encoder, pointer decoder
util/
  utils.py             logging, priority queue, dataset save/load helpers
  torch_utils.py       seeding, graph construction
```

## Dataset

All data-shaping parameters (`x_end`, `y_end`, `miu`, `sigma`, `max_cov`,
`total_sec`, `user_num_per_sec`, `user_stay_miu`, `user_stay_sigma`, dataset sizes)
are read from `config.yaml`. They form the cache key, so changing one generates a new
dataset instead of reusing stale `.npz` files.

```bash
# optional: generate the dataset before training (train.py also does it on demand)
python generate_dataset.py
```

The dataset is stored under `train.dir_name` (`DynamicEUA/dataset_v2/...`).
`train.py` calls `seed_torch(42)` before generating the dataset, so a fresh
generation with the same config and generation order reproduces the same data.
Note that the random stream is consumed in call order: deleting only one split and
regenerating it yields a different draw than a clean full regeneration. Keep the
cached `dataset_v2` directory if you need the exact same test set.

## Training

```bash
python train.py
```

Settings in `config.yaml`:
- `train.batch_size: 128`;
- `model.decoder_type: 'pointer'` (pointer-only decoder, no glimpse);
- softmax temperature `tau` is annealed linearly from `temperature_start: 2.0` to
  `temperature_end: 1.0` over `temperature_anneal_epochs: 100` epochs (a lower `tau`
  makes the policy progressively more deterministic);
- `train.train_type: 'SCST'` — on-policy self-critical training, with the greedy
  rollout of the same episode as the baseline; no replay buffer is used;
- `env.capacity_reward_rate: 0.5` — gamma of the hybrid reward
  `R = (1 - gamma) * user_experience + gamma * capacity_used`;
- `data.total_sec: 100` billing intervals, average session duration 30 billing
  intervals, average 10 user arrivals per billing interval.

Output (under `train.dir_name/<timestamp>_.../`):
- `log.log` — per-epoch training, validation and test metrics;
- `*.mdl` — model state dict of the best validation epoch so far (saved every epoch);
- `*.pt` — resumable checkpoint (model + optimizer + epoch + config signature),
  saved every `save_model_epoch_interval` epochs and before an early stop;
- TensorBoard event files — monitor with `tensorboard --logdir <dir_name>`;
- `latest.pt` — auto-resume checkpoint, removed after a completed run.

Resume: set `model.need_continue: True` and `model.continue_model_filename` to a
`.pt` checkpoint (not `.mdl`), or rely on `train.auto_resume` with `latest.pt`.

## Training objective

Each episode covers 100 billing intervals. The agent sequentially assigns arriving
users to edge servers; the per-interval reward combines user experience and resource
utilization, and the episode return is the average over the billing intervals. The
whole trajectory shares this scalar return (no per-step reward and no discounting).
SCST updates the policy with the advantage between the sampled rollout and a greedy
rollout of the same episode, using one policy network (no separate critic).

