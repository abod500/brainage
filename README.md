# brainage

Brain-age regression from three MPM maps (R1, MT, R2*): each volume is embedded to a vector by a
3D conv or residual encoder, the vectors are concatenated and an MLP head regresses the age.

## Layout

```
configs/
  train.yaml             defaults, run name, seed, channels, train_val_ratio, hydra run/sweep dirs
  eval.yaml              run name, checkpoint, split, data overrides, trainer
  data/                  base (paths, loading, preprocessing), random | kfold split
  model/                 BrainAgeModule: head, age_scale; groups embedder, loss, optimizer, scheduler
  trainer/               lightning.Trainer, logger, checkpoint callbacks
src/brainage/
  data/datamodule.py     LightningDataModules (whole volumes, seeded split, metrics xarray)
  data/transforms.py     ChannelScale, RoundedResample
  data/stats.py          exact streaming foreground percentiles (the channel scales)
  modules/blocks.py      conv/norm/act helpers, GlobalPool3d, ResBlock, ConvBlock
  modules/embedder.py    Conv/Res encoders, multichannel and spatial-fusion embedders
  modules/head.py        MLP head
  models/lightning.py    BrainAgeModule: loss, metrics (years), optimizer, scheduler
  utils/callbacks.py     EmptyCache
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
```

```
runs/<name>/
  config.yaml      the resolved config (the model and data are rebuilt from it at eval time)
  metrics.pt       the datamodule's xarray: patient split, ages, channel intensity scales,
                   age_scale (train-set percentile unless model.age_scale is set),
                   preprocessing attributes. Load: torch.load(path, weights_only=False)
  checkpoints/     best-epoch*.ckpt (lowest val/mae) and last.ckpt (final epoch)
  logs/            metrics.csv, hparams.yaml
```

Training into a folder that already holds checkpoints fails unless `overwrite=true`.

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
> **Always add `metrics=null` to a k-fold sweep.** `configs/train.yaml` currently sets
> `metrics: runs/trial/metrics.pt`, and a metrics file fixes the split. Without `metrics=null` all 5
> jobs train on that same saved split. There is no error, and the result is not cross-validation.
> Check afterwards: each job's `metrics.pt` has a different `fold` attribute and different `val` patients.

Sweeps over anything else (lr, embedder, loss, ...) are fine with a metrics file, and there a shared split is
usually what you want (below).

**Hyperparameters on one fixed split**: process the data once, then sweep with `metrics=` so every job
uses the same patients and scales (and skips the pass over the volumes):

```
uv run brainage name=prep prepare_only=true metrics=null
uv run brainage -m name=lr metrics=runs/prep/metrics.pt model.optimizer.lr=1e-4,3e-4,1e-3
uv run brainage -m name=arch metrics=runs/prep/metrics.pt model/embedder=res,conv,fusion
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

Each channel is divided by the `data.scale_percentile` percentile of its train-set foreground voxels, and the
age target by the same percentile of the train ages (`age_scale`); predictions and metrics are in years.
Runs trained before this change used `(age - mean) / std` and cannot be evaluated with the current code.

### Resolution and GPU memory

After the crop the volumes are resampled with `tio.Resample` to `data.resol` mm (isotropic, with
anti-aliasing); the shape that results is printed when the data is set up. The volumes are about 1 mm, so
the default `resol: 2.0` gives 8x fewer voxels (224x192x160 becomes 112x96x80) and `resol: 1.0`
keeps them as they are. Memory is the main constraint on a small GPU: measured peaks of a training step
on a 4 GB GTX 1650 at 112x96x80 are 0.8 GiB (batch 1), 1.5 GiB (batch 2) and 3.0 GiB (batch 4) in fp32,
and 2.4 GiB at batch 4 with `trainer.precision=16-mixed` (any GPU; `bf16-mixed` needs Ampere or newer).
At full size (`resol=1.0`) a training step does not fit, even at batch size 1.

The resampling is `tio.Resample` with the output size rounded rather than floored (`RoundedResample`):
the voxel sizes in the headers differ by float noise (0.9999999999999999, 0.99999988, ...), and flooring
turned that into volumes of 111 or 112 voxels that cannot be stacked into a batch.

### Logger

`trainer/logger` is a config group: `csv` (default, local `runs/<name>/logs/`), `lit` (Lightning's
`LitLogger`: experiment tracking on lightning.ai, needs a login) or `csv_lit` (both).

```
uv run brainage name=a trainer/logger=csv_lit
uv run brainage name=a trainer/logger=lit trainer.logger.0.teamspace=my-teamspace trainer.logger.0.log_model=true
```

With a `LitLogger` the experiment is named after `name`, the module's hyperparameters and the metrics
are tracked, and `config.yaml` and `metrics.pt` are uploaded as files (`log_model=true` also uploads
the checkpoints).

## Evaluate

```
uv run brainage-eval name=res_all                        # best checkpoint, validation patients
uv run brainage-eval name=res_all checkpoint=last split=train data.batch_size=8
uv run brainage-eval name=cv/3                           # job 3 of a sweep (see Sweeps)
```

The split, channel scales and age scale are read from `metrics.pt` (nothing is refit); results go
to `runs/<name>/eval_<split>/`: `predictions.csv` (patient, age, pred, error) and `results.yaml`
(n, mae, rmse, bias, pearson r, r2, in years), plus `parity.png` (predicted vs. true age).

## Test

```
uv run pytest
```
