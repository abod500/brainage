# brainage

Brain-age regression from three MPM maps (R1, MT, R2*): each volume is embedded to a vector by a
3D conv, residual or ResNet encoder, the vectors are concatenated (late fusion; or the maps are stacked as
the input channels of one encoder, early fusion) and an MLP head regresses the age.

## Layout

```
configs/
  train.yaml             defaults, run name, seed, channels, train_val_ratio, hydra run/sweep dirs
  eval.yaml              run name, checkpoint, split, data overrides, trainer
  data/                  base (paths, loading, preprocessing), random | kfold split
  model/                 BrainAgeModule: head, age_scale/age_shift; groups embedder (res | conv | resnet | fusion),
                         loss, optimizer, scheduler
  trainer/               lightning.Trainer, logger, checkpoint callbacks
  compute_node/          local (default) | kuma: where runs execute (SLURM launcher, GPU, data path)
src/brainage/
  data/datamodule.py     LightningDataModules (whole volumes, seeded split, metrics xarray)
  data/transforms.py     ChannelScale, RoundedResample
  data/stats.py          exact streaming foreground percentiles (the channel scales)
  modules/blocks.py      conv/norm/act helpers, GlobalPool3d, ResBlock (stride 1 or 2), ConvBlock
  modules/embedder.py    Conv/Res/ResNet encoders, multichannel (late | early fusion) and spatial-fusion embedders
  modules/head.py        MLP head
  models/lightning.py    BrainAgeModule: loss, metrics (years), optimizer, scheduler
  utils/callbacks.py     EmptyCache, WeightNorm
  utils/schedulers.py    warmup_cosine
  train.py               `brainage`: train entry point
  eval.py                `brainage-eval`: evaluate a trained run
scripts/                 crop_background.py, visualize_batch.py
```

## Train

`name` is the folder the run is saved to, `runs/<name>`. `seed`, `channels` and `train_val_ratio` are set in
`configs/train.yaml` and passed down to the data and model configs. `prepare_only=true` stops after processing the data (below).

```
uv run brainage name=res_all
uv run brainage name=conv_huber model/embedder=conv model/loss=huber trainer.max_epochs=50
uv run brainage name=dropout model.embedder.channel_dropout=0.3
uv run brainage name=resnet18 model/embedder=resnet
uv run brainage name=resnet_early model/embedder=resnet model.embedder.fusion=early
```

```
runs/<name>/
  config.yaml      the resolved config (the model and data are rebuilt from it at eval time)
  metrics.pt       the datamodule's xarray: patient split, ages, channel intensity scales,
                   age_scale / age_shift of the age target (train set unless model.age_scale /
                   model.age_shift are set),
                   preprocessing attributes. Load: torch.load(path, weights_only=False)
  checkpoints/     best-epoch*.ckpt (lowest val/mae) and last.ckpt (final epoch)
  logs/            the logger's files: wandb/ (default), metrics.csv + hparams.yaml (csv), litlogger/ (lit)
```

Training into a folder that already holds checkpoints fails unless `overwrite=true`.

When training ends (finished, or stopped with Ctrl-C), a summary is printed: the run folder, the status and
number of epochs, the best checkpoint with its `val/mae`, the last logged metrics and the wandb link.

### Metrics file

The data is processed first (patient split tags, channel intensity scales (a pass over all train
volumes), age scale) and the result is saved to `runs/<name>/metrics.pt` **before training starts**.
Nothing in it comes from the training, so a crashed run still leaves it.

Instead of processing again, give a metrics file and everything is read from it: the split tags,
the scales, the age scale, and the channels / crop / resol / scale_percentile it was made with
(they replace the data config's values; what changed is printed).

> [!WARNING]
> **A metrics file fixes the train/val split.** While `metrics:` is set (in `configs/train.yaml` or on the
> command line), `data.fold`, `train_val_ratio` and the split `seed` are **ignored**, with no error. Pass
> `metrics=null` whenever you want a new split, in particular for every k-fold run (see Sweeps).

```
uv run brainage name=prep data=kfold data.fold=2 prepare_only=true               # process only
uv run brainage name=a metrics=runs/prep/metrics.pt                              # train on that split
uv run brainage name=b metrics=runs/prep/metrics.pt model/embedder=conv
```

### Sweeps

Add `-m` (multirun) and give a comma-separated list for any override; Hydra runs one training job per
combination, one after the other. Each job is a normal run folder, numbered in launch order:

```
runs/<name>/
  multirun.yaml           the sweep's full config and overrides
  0/  1/  2/ ...          one run folder per job (config.yaml, metrics.pt, checkpoints/, logs/)
  <n>/.hydra/overrides.yaml   which values job <n> got
```

**k-fold cross-validation** (one job per fold, each with its own split and train-set scales):

```
uv run brainage -m name=cv data=kfold data.fold=0,1,2,3,4 metrics=null   # runs/cv/0 ... runs/cv/4
```

> [!WARNING]
> **Always add `metrics=null` to a k-fold sweep.** `configs/train.yaml` has `metrics: null` by default,
> but if a path is left there (it is often set to reuse a split), that metrics file fixes the split.
> Without `metrics=null` all 5 jobs then train on that same saved split. There is no error, and the
> result is not cross-validation.
> Check afterwards: each job's `metrics.pt` has a different `fold` attribute and different `val` patients.

Sweeps over anything else (lr, embedder, loss, ...) are fine with a metrics file, and there a shared split is
usually what you want (below).

**Hyperparameters on one fixed split**: process the data once, then sweep with `metrics=` so every job
uses the same patients and scales (and skips the pass over the volumes):

```
uv run brainage name=prep prepare_only=true metrics=null
uv run brainage -m name=lr metrics=runs/prep/metrics.pt model.optimizer.lr=1e-4,3e-4,1e-3
uv run brainage -m name=arch metrics=runs/prep/metrics.pt model/embedder=res,conv,resnet,fusion
```

**Grids**: several swept keys give their Cartesian product; the last key varies fastest, so
`data.fold=0,1 model.optimizer.lr=1e-4,3e-4` runs (fold 0, 1e-4) as job 0, (fold 0, 3e-4) as job 1,
(fold 1, 1e-4) as job 2 and (fold 1, 3e-4) as job 3. Lists in a value need quotes:
`'model.embedder.encoder.widths=[16,32,64],[16,32,64,128]'`.

**Evaluate** a job by its sub-folder, and loop over the jobs to collect a sweep:

```
uv run brainage-eval name=cv/3                                    # runs/cv/3/eval_val/
for i in 0 1 2 3 4; do uv run brainage-eval name=cv/$i; done
grep -H "^mae" runs/cv/*/eval_val/results.yaml
```

Rerunning a sweep with the same `name` fails on the first job that already has checkpoints: pick a new
`name`, or pass `overwrite=true`. With `trainer/logger=lit` every job is tracked as experiment `<name>`
(lightning.ai adds a timestamp), so tell them apart by their logged hyperparameters.

### Normalization

Each channel is divided by the `data.scale_percentile` percentile of its train-set foreground voxels. The model
regresses `(age - age_shift) / age_scale`, chosen by `age_target` and computed on the train ages only:
`age_target=scale` (default) divides by the same percentile (`age_shift = 0`); `age_target=zscore` uses the
train mean and std. Predictions and metrics are in years. A `metrics=` file made with another `age_target`
keeps its split but gets the target recomputed on its train patients.
Runs trained before `age_scale` existed used `(age - mean) / std` and cannot be evaluated with the current code.

### Resolution and GPU memory

After the crop the volumes are resampled with `tio.Resample` to `data.resol` mm (isotropic, with
anti-aliasing); the shape that results is printed when the data is set up. The volumes are about 1 mm, so
the default `resol: 1.0` keeps them at full size (224x192x160) and `resol: 2.0` gives 8x fewer voxels
(112x96x80). The default batch size is 1 (`data.batch_size`).

Memory is the main constraint on a small GPU. Measured peaks of a training step on a 4 GB GTX 1650 at
112x96x80 are 0.8 GiB (batch 1), 1.5 GiB (batch 2) and 3.0 GiB (batch 4) in fp32, and 2.4 GiB at batch 4
with `trainer.precision=16-mixed` (any GPU; `bf16-mixed` needs Ampere or newer). At full size a training
step does not fit on that GPU, even at batch size 1: train locally with `data.resol=2.0`, or train the
default full size on the cluster (48 GB L40S, see Cluster).

The resampling is `tio.Resample` with the output size rounded rather than floored (`RoundedResample`):
the voxel sizes in the headers differ by float noise (0.9999999999999999, 0.99999988, ...), and flooring
turned that into volumes of 111 or 112 voxels that cannot be stacked into a batch.

### Logger

`trainer/logger` is a config group:

| option | what |
|---|---|
| `wandb` (default) | Weights & Biases, project `brainage`; files in `runs/<name>/logs/wandb/` |
| `csv` | local only: `runs/<name>/logs/metrics.csv`, `hparams.yaml` |
| `lit` | Lightning's `LitLogger`: experiment tracking on lightning.ai |
| `csv_wandb`, `csv_lit` | the CSV file plus that tracker |

`wandb` needs `uv run wandb login` once (or `WANDB_API_KEY`). Without network access, pass
`trainer.logger.0.offline=true` and upload later with `wandb sync runs/<name>/logs/wandb/offline-run-*`.
`lit` needs `lightning login`.

```
uv run brainage name=a trainer/logger=csv                # no account needed
uv run brainage name=a trainer/logger=wandb trainer.logger.0.entity=my-team
uv run brainage name=a trainer/logger=csv_lit
uv run brainage name=a trainer/logger=lit trainer.logger.0.teamspace=my-teamspace trainer.logger.0.log_model=true
```

With `wandb` or `lit` the run is named after `name` (with wandb, the jobs of a sweep share the group
`name`). The resolved config is logged as hyperparameters, `config.yaml` and `metrics.pt` are uploaded
as files, and `log_model=true` also uploads the checkpoints.

Besides the losses and `train/mae`, `val/mae`, `val/rmse` (in years), the callbacks in
`configs/trainer/default.yaml` log, once per epoch:

- `lr-<Optimizer>` (e.g. `lr-Adam`): the learning rate, from `LearningRateMonitor`.
- `lr-<Optimizer>-weight_decay`: the optimizer's weight decay.
- `train/weight_norm`: the global L2 norm of the trainable weights (`WeightNorm`). It shrinks or stays
  flat under strong weight decay and keeps growing when decay is weak or off.

## Evaluate

```
uv run brainage-eval name=res_all                        # best checkpoint, validation patients
uv run brainage-eval name=res_all checkpoint=last split=train data.batch_size=8
uv run brainage-eval name=cv/3                           # job 3 of a sweep (see Sweeps)
```

The split, channel scales and age scale are read from `metrics.pt` (nothing is refit); results go
to `runs/<name>/eval_<split>/`: `predictions.csv` (patient, age, pred, error) and `results.yaml`
(n, mae, rmse, bias, pearson r, r2, in years), plus `parity.png` (predicted vs. true age).

`name` can be a sweep folder: `uv run brainage-eval name=ablation/block` evaluates every run in it and writes
`runs/ablation/block/eval_val/` with one `parity.png` (a colour per run, MAE and r in the legend),
`results.csv` and `predictions.csv`; each run also keeps its own `eval_val/`.

`saliency.fraction=<0..1>` adds gradient saliency maps for that random share of the split (`1` = the whole set):
one PNG per subject in `<eval dir>/saliency/<patient>.png`, with a row per run when `name` is a sweep (same
subjects and planes for every run, so they compare directly). `saliency.frames` picks the three planes:
`middle` (default), `peak` (through each run's own saliency maximum), or fractions of the volume,
`saliency.frames=[0.4,0.5,0.6]` for x, y, z. Example: `uv run brainage-eval name=ablation/block saliency.fraction=0.1`.
Maps need a GPU for speed (on kuma: `compute_node=kuma`).

## Cluster (Kuma, SLURM)

`compute_node=kuma` sends the run to the Kuma cluster (EPFL SCITAS) through a submitit-based Hydra launcher, with
no batch script to write. Every other override works as usual. The settings are in `configs/compute_node/kuma.yaml`:
account `cs-433`, QoS `academic`, partition `l40s`, 1 L40S GPU, 8 CPUs (also used as `data.num_workers`),
40 GB RAM, a 48 h limit, and `matmul_precision=high`.

### Setup (once)

From a login node, in the repo:

```
uv sync                  # creates .venv on the shared filesystem; the jobs use it
uv run wandb login       # only for trainer/logger=wandb | csv_wandb; the key is saved in ~/.netrc
```

The data path is fixed in `kuma.yaml` (`data.data_dir: /scratch/abdelwah/brainage/data/BALANCED_350_AGE_40_80`). If your data
is somewhere else, pass `data.data_dir=<path>`.

### Submit

```
uv run brainage compute_node=kuma name=res_all
uv run brainage compute_node=kuma name=res_bs2 data.batch_size=2 model.optimizer.lr=3e-4
uv run brainage compute_node=kuma name=cv data=kfold data.fold=0,1,2,3,4 metrics=null   # 5-job array
uv run brainage compute_node=kuma name=lr model.optimizer.lr=1e-4,3e-4,1e-3
```

- **Every submission is a sweep.** The submitit launcher only runs multiruns, so `kuma.yaml` turns on
  multirun mode and `-m` is not needed. A single run is therefore saved as job 0, in `runs/<name>/0/`
  instead of `runs/<name>/`. Evaluate it with `name=<name>/0`.
- **A list of values becomes a SLURM job array**, one GPU job per value. At most 4 run at the same time
  (`array_parallelism`, the QoS limit of 4 GPUs per user), and the rest wait in the queue.
- **The submit command waits until every job has finished**, showing a live table of the jobs (state,
  overrides, failures) from [hydra-slurm-rich-launcher](https://github.com/creinders/hydra-slurm-rich-launcher)
  (`configs/hydra/launcher/slurm_rich_kuma.yaml`). Start it inside `tmux` or `screen` so that logging out
  does not interrupt it. Ctrl-C asks whether to cancel the jobs; otherwise they live in SLURM and closing
  the terminal does not stop them (`scancel` does). A job whose Python raised (e.g. disk quota) is shown as failed,
  with its traceback, and the command ends with `RuntimeError: N jobs failed`. Failed jobs are not retried
  automatically (a retry would reuse a run folder that already has checkpoints): rerun them with the same
  command plus `hydra.launcher.filter_job_ids="1,3" overwrite=true`. `hydra/launcher=submitit_slurm` switches
  back to the plain submitit launcher (no table, no failure report).

Change the resources for one submission through `hydra.launcher`:

```
uv run brainage compute_node=kuma name=quick hydra.launcher.timeout_min=240 hydra.launcher.mem_gb=24
```

### Multiple GPUs

Set the number of GPUs per job with `hydra.launcher.gpus_per_node` (2 to 4). `kuma.yaml` derives the rest:
one SLURM task per GPU (`tasks_per_node`) and `trainer.devices`, so Lightning trains with DDP (one process
per GPU, gradients averaged across them).

```
uv run brainage compute_node=kuma name=res_4gpu hydra.launcher.gpus_per_node=4 hydra.launcher.mem_gb=160
uv run brainage compute_node=kuma name=res_2gpu hydra.launcher.gpus_per_node=2 hydra.launcher.mem_gb=80 \
    model.optimizer.lr=2e-4
```

- **The batch size is per GPU.** With N GPUs each step sees `N x data.batch_size` volumes and an epoch has
  N times fewer steps. The LR is not scaled automatically. Raising it about N times (linear scaling) is the
  usual starting point. The scheduler counts epochs, so warmup and cosine are unchanged.
- **Resources are per task or per node.** `cpus_per_task` (8, also `data.num_workers`) is per GPU, but
  `mem_gb` is for the whole node and is shared by all the processes. Scale it with the number of GPUs: one
  GPU at 40 GB already ran out of host RAM (see below). The partition allows 5.9 GB per CPU, i.e. about
  47 GB per GPU.
- **The QoS allows 4 GPUs per user in total.** A 4-GPU job uses all of them, so the jobs of a sweep then
  run one at a time. 2-GPU jobs run two at a time.
- **Every process prepares the data itself** (split, and the pass over the train volumes for the channel
  scales). Only rank 0 writes `metrics.pt` and `config.yaml`, logs to wandb (one run) and prints the
  summary. Pass `metrics=<file>` to skip the repeated pass.
- **Validation metrics during training are approximate.** Lightning splits the validation set across the
  GPUs and repeats a few patients so that every GPU gets the same number. `val/mae`, and so the choice of the
  best checkpoint, can count those patients twice. For exact numbers, evaluate afterwards with
  `brainage-eval`, which runs on one GPU.
- The encoders use GroupNorm, not BatchNorm, so nothing has to be synchronized between the GPUs besides
  the gradients.

On a machine with several GPUs and no SLURM, `trainer.devices=2` (single runs, not `-m`) makes Lightning
start one process per GPU itself. This has not been tested in this repo.

### Monitor and stop

```
squeue -u $USER                                         # your jobs: id, state, time, node
tail -f runs/<name>/.submitit/<job id>/<job id>_0_log.out   # stdout + stderr of a job (progress bar, errors, summary at the end)
scancel <job id>                                        # stop one job; an array job's id cancels the whole array
```

Each job's folder `runs/<name>/.submitit/<job id>/` also holds the generated `sbatch` script (`*_submission.sh`).
A log ending in `slurmstepd: ... oom_kill` / `srun: error: ... Out Of Memory` means the job ran out of host RAM
(not GPU memory): raise `hydra.launcher.mem_gb` (the partition caps it at 5.9 GB per CPU) or lower
`data.num_workers`.
The run folders (`config.yaml`, `metrics.pt`, `checkpoints/`, `logs/`) are written to the same place as for a local run,
except the checkpoints: `compute_node=kuma` sets `checkpoints_dir=/scratch/abdelwah/brainage/runs`, so
`runs/<name>/checkpoints` is a symlink to `/scratch/abdelwah/brainage/runs/<name>/checkpoints` (eval follows it).
/scratch has no backup and deletes files older than 30 days: copy the checkpoints worth keeping back to /work
(`cp -L` or `rsync -L`). `checkpoints_dir=null` keeps them in the run folder.

### Evaluate on the cluster

```
uv run brainage-eval compute_node=kuma name=res_all/0
uv run brainage-eval compute_node=kuma name=cv/0,cv/1,cv/2,cv/3,cv/4    # one job per fold -> runs/cv/<i>/eval_val/
```

## Test

```
uv run pytest
```
