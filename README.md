# brainage

Brain-age regression from three MPM maps (R1, MT, R2*): each volume is embedded to a vector by a
3D conv or residual encoder, the vectors are concatenated and an MLP head regresses the age.

## Layout

```
configs/
  train.yaml             defaults + name + seed + hydra run/sweep dirs
  eval.yaml              name (required), checkpoint, split, data overrides, trainer
  data/                  base (paths, channels, preprocessing), random | kfold split
  model/                 BrainAgeModule: head, age stats; groups embedder, loss, optimizer, scheduler
  trainer/               lightning.Trainer, logger, checkpoint callbacks
src/brainage/
  data/datamodule.py     LightningDataModules (whole volumes, train-set channel scales, split)
  modules/embedder.py    Conv/Res encoders and the multichannel embedder (with channel dropout)
  modules/head.py        MLP head
  models/lightning.py    BrainAgeModule: loss, metrics (years), optimizer, scheduler
  train.py               `brainage`: train entry point
  eval.py                `brainage-eval`: evaluate a trained run
scripts/                 crop_background.py, visualize_batch.py
```

## Train

`name` is the folder the run is saved to, `runs/<name>` (default `trial`). `prepare_only` is `true` in
`configs/train.yaml`, so a run stops after processing the data (below) unless you pass `prepare_only=false`.

```
uv run brainage name=res_all prepare_only=false
uv run brainage name=conv_huber prepare_only=false model/embedder=conv model/loss=huber trainer.max_epochs=50
uv run brainage name=dropout prepare_only=false model.embedder.channel_dropout=0.3
uv run brainage name=cv -m data=kfold data.fold=0,1,2,3,4 prepare_only=false   # runs/cv/0 ... runs/cv/4
```

```
runs/<name>/
  config.yaml      the resolved config (the model and data are rebuilt from it at eval time)
  metrics.pt       the datamodule's xarray: patient split, ages, channel intensity scales,
                   age mean/std (train-set values unless model.age_mean/age_std are set),
                   preprocessing attributes. Load: torch.load(path, weights_only=False)
  checkpoints/     best-epoch*.ckpt (lowest val/mae) and last.ckpt (final epoch)
  logs/            metrics.csv, hparams.yaml
```

Training into a folder that already holds checkpoints fails unless `overwrite=true`.

### Metrics file

The data is processed first (patient split tags, channel intensity scales (a pass over all train
volumes), age mean/std) and the result is saved to `runs/<name>/metrics.pt` **before training starts**.
Nothing in it comes from the training, so a crashed run still leaves it.

Instead of processing again, give a metrics file and everything is read from it: the split tags,
the scales, the age mean/std, and the channels / crop / resol / scale_percentile it was made with
(they replace the data config's values; what changed is printed).

```
uv run brainage name=prep data=kfold data.fold=2                                 # process only
uv run brainage name=a metrics=runs/prep/metrics.pt prepare_only=false           # train on that split
uv run brainage name=b metrics=runs/prep/metrics.pt prepare_only=false model/embedder=conv
```

### Resolution and GPU memory

After the crop the volumes are resampled with `tio.Resample` to `data.resol` mm (isotropic, with
anti-aliasing); the shape that results is printed when the data is set up. The volumes are about 1 mm, so
the default `resol: 2.0` gives 8x fewer voxels (224x192x160 becomes about 112x96x80) and `resol: 1.0`
keeps them as they are. Memory is the main constraint on a small GPU: measured peaks of a training step
on a 4 GB GTX 1650 at 112x96x80 are 0.8 GiB (batch 1), 1.5 GiB (batch 2) and 3.0 GiB (batch 4) in fp32,
and 2.4 GiB at batch 4 with `trainer.precision=16-mixed` (any GPU; `bf16-mixed` needs Ampere or newer).
At full size (`resol=1.0`) a training step does not fit, even at batch size 1.

### Logger

`trainer/logger` is a config group: `csv` (default, local `runs/<name>/logs/`), `lit` (Lightning's
`LitLogger`: experiment tracking on lightning.ai, needs a login) or `csv_lit` (both).

```
uv run brainage name=a prepare_only=false trainer/logger=csv_lit
uv run brainage name=a prepare_only=false trainer/logger=lit trainer.logger.0.teamspace=my-teamspace trainer.logger.0.log_model=true
```

With a `LitLogger` the experiment is named after `name`, the module's hyperparameters and the metrics
are tracked, and `config.yaml` and `metrics.pt` are uploaded as files (`log_model=true` also uploads
the checkpoints).

## Evaluate

```
uv run brainage-eval name=res_all                        # best checkpoint, validation patients
uv run brainage-eval name=res_all checkpoint=last split=train data.batch_size=8
```

The split, channel scales and age mean/std are read from `metrics.pt` (nothing is refit); results go
to `runs/<name>/eval_<split>/`: `predictions.csv` (patient, age, pred, error) and `results.yaml`
(n, mae, rmse, bias, pearson r, r2, in years).

## Test

```
uv run pytest
```
