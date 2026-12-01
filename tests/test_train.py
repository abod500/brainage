"""Smoke tests of brainage.train / brainage.eval on the small synthetic dataset from test_datamodule."""

import json
from pathlib import Path

import lightning as L
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
import yaml
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from lightning.pytorch.loggers import CSVLogger, LitLogger, WandbLogger

from brainage import CONFIG_DIR
from brainage.eval import evaluate, find_checkpoint, regression_results
from brainage.train import train

TINY = ["model.embedder.encoder.widths=[8,16]", "model.embedder.encoder.embed_dim=12"]


def data_overrides(data_dir, data="random"):
    return [
        f"data={data}",
        f"data.data_dir={data_dir}", "data.label_dir=labels.csv", "data.image_dir=images",
        "data.crop=null", "data.batch_size=3", "data.num_workers=0",
        "trainer.max_epochs=2", "trainer.accelerator=cpu", "trainer.log_every_n_steps=1",
        "model.age_scale=null",  # compute it, whatever the config default is
        "prepare_only=false", "metrics=null",  # train and process the data, whatever the config defaults are
        "data.resol=1.0",
        *TINY,
    ]


def run_train(runs_dir, name, overrides):
    """What ``@hydra.main`` does for ``brainage.train``: compose, fix the run dir, train."""
    with initialize_config_dir(str(CONFIG_DIR), version_base=None):
        cfg = compose("train", overrides=[*overrides, f"name={name}", f"runs_dir={runs_dir}"], return_hydra_config=True)
    cfg.hydra.runtime.output_dir = str(runs_dir / name)  # set by @hydra.main in a real run
    HydraConfig.instance().set_config(cfg)
    return train(cfg)


def run_eval(runs_dir, name, *overrides):
    with initialize_config_dir(str(CONFIG_DIR), version_base=None):
        cfg = compose("eval", overrides=[f"name={name}", f"runs_dir={runs_dir}", "trainer.accelerator=cpu", *overrides])
    return evaluate(cfg)


@pytest.mark.parametrize("data", ["random", "kfold"])
def test_train_writes_the_run_folder(data_dir, tmp_path, data):
    trainer = run_train(tmp_path, "run", data_overrides(data_dir, data))
    run = tmp_path / "run"

    assert trainer.callback_metrics["val/mae"] > 0
    assert len(list(run.glob("checkpoints/best-epoch*.ckpt"))) == 1
    last = torch.load(run / "checkpoints" / "last.ckpt", weights_only=False, map_location="cpu")
    assert last["epoch"] == 1 and last["global_step"] == trainer.global_step  # the final state, not the best
    assert sorted(p.name for p in (run / "checkpoints").iterdir()).count("last.ckpt") == 1  # no last-v1 etc.
    assert (run / "logs" / "metrics.csv").is_file()

    saved = yaml.safe_load((run / "config.yaml").read_text())  # resolved: no interpolations left
    assert saved["name"] == "run" and "hydra" not in saved and "${" not in json.dumps(saved)
    assert saved["model"]["scheduler"]["T_max"] == 2 and saved["channels"] == ["R1", "MT", "R2S"]

    metrics = torch.load(run / "metrics.pt", weights_only=False)
    train_ages = metrics.age.values[metrics.split.values == "train"]
    assert set(metrics.split.values) == {"train", "val"}
    assert list(metrics.channel.values) == ["R1", "MT", "R2S"] and (metrics.intensity_scale > 0).all()
    assert metrics.age_scale.item() == pytest.approx(np.percentile(train_ages, 99.5))  # computed: not given
    assert metrics.age_scale.attrs["source"] == "train set" and "age_mean" not in metrics
    assert json.loads(metrics.attrs["channels"]) == {"R1": "R1", "MT": "MT", "R2S": "R2S"}
    assert trainer.lightning_module.age_scale == pytest.approx(np.percentile(train_ages, 99.5))


def test_given_age_scale_is_used_and_recorded(data_dir, tmp_path):
    trainer = run_train(tmp_path, "given", [*data_overrides(data_dir), "trainer.max_epochs=1", "model.age_scale=70.0"])
    metrics = torch.load(tmp_path / "given" / "metrics.pt", weights_only=False)
    assert metrics.age_scale.item() == 70.0 and metrics.age_scale.attrs["source"] == "config"
    assert trainer.lightning_module.age_scale == 70.0


def test_zscore_target_uses_the_train_ages_only(data_dir, tmp_path):
    trainer = run_train(tmp_path, "z", [*data_overrides(data_dir), "trainer.max_epochs=1", "age_target=zscore"])
    metrics = torch.load(tmp_path / "z" / "metrics.pt", weights_only=False)
    train_ages = metrics.age.values[metrics.split.values == "train"]
    assert metrics.age_shift.item() == pytest.approx(train_ages.mean()) and metrics.age_scale.attrs["target"] == "zscore"
    assert metrics.age_scale.item() == pytest.approx(train_ages.std())
    module = trainer.lightning_module
    assert (module.age_shift, module.age_scale) == pytest.approx((train_ages.mean(), train_ages.std()))

    results = run_eval(tmp_path, "z")  # predictions back in years
    assert 0 < results["mae"] < 100


def test_a_scale_metrics_file_gets_a_zscore_target_on_its_own_split(data_dir, tmp_path):
    run_train(tmp_path, "prep", [*data_overrides(data_dir), "prepare_only=true"])  # scale target
    path = tmp_path / "prep" / "metrics.pt"
    trainer = run_train(tmp_path, "z", [*data_overrides(data_dir), "trainer.max_epochs=1", f"metrics={path}", "age_target=zscore"])
    source = torch.load(path, weights_only=False)
    train_ages = source.age.values[source.split.values == "train"]
    assert trainer.lightning_module.age_shift == pytest.approx(train_ages.mean())
    saved = torch.load(tmp_path / "z" / "metrics.pt", weights_only=False)
    assert (saved.split.values == source.split.values).all() and saved.age_scale.attrs["target"] == "zscore"


def test_a_metrics_file_without_age_scale_gets_one(data_dir, tmp_path):
    run_train(tmp_path, "prep", [*data_overrides(data_dir), "prepare_only=true"])
    path = tmp_path / "prep" / "metrics.pt"
    old = torch.load(path, weights_only=False).drop_vars("age_scale").assign(age_mean=60.0, age_std=10.0)
    torch.save(old, path)  # the format before age_scale
    trainer = run_train(tmp_path, "fit", [*data_overrides(data_dir), "trainer.max_epochs=1", f"metrics={path}"])
    train_ages = old.age.values[old.split.values == "train"]
    assert trainer.lightning_module.age_scale == pytest.approx(np.percentile(train_ages, 99.5))
    saved = torch.load(tmp_path / "fit" / "metrics.pt", weights_only=False)
    assert "age_scale" in saved and "age_mean" not in saved


def test_eval_rejects_runs_with_the_old_age_target(data_dir, tmp_path):
    run_train(tmp_path, "run", [*data_overrides(data_dir), "trainer.max_epochs=1"])
    path = tmp_path / "run" / "metrics.pt"
    torch.save(torch.load(path, weights_only=False).drop_vars("age_scale"), path)
    with pytest.raises(ValueError, match="older checkout"):
        run_eval(tmp_path, "run")


def test_train_and_eval_both_have_a_default_run_name():
    with initialize_config_dir(str(CONFIG_DIR), version_base=None):
        assert compose("train").name
        assert compose("eval").name


def test_the_run_folder_is_named_after_name():
    with initialize_config_dir(str(CONFIG_DIR), version_base=None):
        train_cfg = compose("train", overrides=["name=abc", "runs_dir=r"], return_hydra_config=True)
        eval_cfg = compose("eval", overrides=["name=abc", "split=train"], return_hydra_config=True)
    assert train_cfg.hydra.run.dir == "r/abc"
    assert eval_cfg.hydra.run.dir == "runs/abc/eval_train"


def test_train_refuses_to_overwrite_a_finished_run(data_dir, tmp_path):
    overrides = [*data_overrides(data_dir), "trainer.max_epochs=1"]
    run_train(tmp_path, "twice", overrides)
    with pytest.raises(FileExistsError, match="overwrite"):
        run_train(tmp_path, "twice", overrides)
    run_train(tmp_path, "twice", [*overrides, "overwrite=true"])


def test_checkpoints_dir_holds_the_checkpoints_behind_a_link(data_dir, tmp_path):
    runs, scratch = tmp_path / "runs", tmp_path / "scratch"
    overrides = [*data_overrides(data_dir), "trainer.max_epochs=1", f"checkpoints_dir={scratch}"]
    run_train(runs, "sweep/0", overrides)
    link = runs / "sweep" / "0" / "checkpoints"
    assert link.is_symlink() and link.resolve() == (scratch / "sweep" / "0" / "checkpoints").resolve()
    assert (scratch / "sweep" / "0" / "checkpoints" / "last.ckpt").is_file()
    assert (runs / "sweep" / "0" / "config.yaml").is_file()  # the rest stays in the run folder
    with pytest.raises(FileExistsError, match="overwrite"):  # the overwrite check follows the link
        run_train(runs, "sweep/0", overrides)
    assert run_eval(runs, "sweep/0")["n"] > 0  # and so does eval


@pytest.mark.parametrize("data", ["random", "kfold"])
def test_eval_reproduces_the_validation_score_without_refitting(data_dir, tmp_path, data, monkeypatch):
    trainer = run_train(tmp_path, "run", data_overrides(data_dir, data))
    metrics = torch.load(tmp_path / "run" / "metrics.pt", weights_only=False)

    # channel scales must come from metrics.pt, not from another pass over the volumes
    def no_scales(*args, **kwargs):
        raise AssertionError("channel scales were recomputed")

    monkeypatch.setattr("brainage.data.datamodule.BrainDataModule.compute_channel_scales", no_scales)
    results = run_eval(tmp_path, "run", "checkpoint=last", "data.batch_size=2")  # other batch size: same score

    assert results["n"] == int((metrics.split.values == "val").sum())
    assert results["mae"] == pytest.approx(trainer.callback_metrics["val/mae"].item(), rel=1e-5)
    assert results["rmse"] == pytest.approx(trainer.callback_metrics["val/rmse"].item(), rel=1e-5)

    out = tmp_path / "run" / "eval_val"
    predictions = pd.read_csv(out / "predictions.csv")
    assert sorted(predictions.patient) == sorted(metrics.patient.values[metrics.split.values == "val"])
    assert np.allclose(predictions.error, predictions.pred - predictions.age, atol=1e-4)
    saved = yaml.safe_load((out / "results.yaml").read_text())
    assert saved["split"] == "val" and saved["mae"] == pytest.approx(results["mae"])
    assert (out / "parity.png").stat().st_size > 0


def test_eval_ignores_the_saved_optimizer_and_scheduler(data_dir, tmp_path):
    trainer = run_train(tmp_path, "run", [*data_overrides(data_dir), "trainer.max_epochs=1"])
    config = tmp_path / "run" / "config.yaml"
    saved = yaml.safe_load(config.read_text())
    saved["model"]["scheduler"]["_target_"] = "brainage.no_such_module.scheduler"  # e.g. a since-moved function
    config.write_text(yaml.safe_dump(saved))
    results = run_eval(tmp_path, "run", "checkpoint=last")
    assert results["mae"] == pytest.approx(trainer.callback_metrics["val/mae"].item(), rel=1e-5)


def test_eval_on_the_train_split_and_best_checkpoint(data_dir, tmp_path):
    run_train(tmp_path, "run", data_overrides(data_dir))
    metrics = torch.load(tmp_path / "run" / "metrics.pt", weights_only=False)
    results = run_eval(tmp_path, "run", "split=train")
    assert results["n"] == int((metrics.split.values == "train").sum())
    assert (tmp_path / "run" / "eval_train" / "predictions.csv").is_file()


def test_eval_finds_sweep_jobs_by_number_or_subfolder(data_dir, tmp_path):
    run_train(tmp_path / "cv", "3", [*data_overrides(data_dir), "trainer.max_epochs=1"])  # like a -m job folder
    by_number = run_eval(tmp_path / "cv", 3)  # hydra parses name=3 as an int
    assert run_eval(tmp_path, "cv/3")["mae"] == pytest.approx(by_number["mae"])


def test_eval_errors_are_clear(data_dir, tmp_path):
    with pytest.raises(FileNotFoundError, match="finished training"):
        run_eval(tmp_path, "nope")
    run_train(tmp_path, "run", [*data_overrides(data_dir), "trainer.max_epochs=1"])
    with pytest.raises(FileNotFoundError):
        run_eval(tmp_path, "run", "checkpoint=missing.ckpt")
    assert find_checkpoint(tmp_path / "run", "best").name.startswith("best-epoch")


def test_regression_results():
    age = np.array([40.0, 50.0, 60.0])
    r = regression_results(age, age + 2)
    assert r["mae"] == r["rmse"] == r["bias"] == 2.0 and r["pearson_r"] == pytest.approx(1.0)
    assert regression_results(age, age)["r2"] == 1.0


def test_metrics_and_config_are_saved_before_training_starts(data_dir, tmp_path, monkeypatch):
    run = tmp_path / "run"
    seen = {}
    original_fit = L.Trainer.fit

    def fit(self, *args, **kwargs):
        seen["files"] = sorted(p.name for p in run.iterdir())
        seen["metrics"] = torch.load(run / "metrics.pt", weights_only=False)
        return original_fit(self, *args, **kwargs)

    monkeypatch.setattr(L.Trainer, "fit", fit)
    run_train(tmp_path, "run", data_overrides(data_dir))

    assert "metrics.pt" in seen["files"] and "config.yaml" in seen["files"] and "checkpoints" not in seen["files"]
    # nothing in the file comes from the training: it is the same after the training
    xr.testing.assert_identical(seen["metrics"], torch.load(run / "metrics.pt", weights_only=False))
    saved = yaml.safe_load((run / "config.yaml").read_text())  # the age stats actually used are recorded
    assert saved["model"]["age_scale"] == pytest.approx(seen["metrics"].age_scale.item())


def test_metrics_survive_a_crashed_training(data_dir, tmp_path, monkeypatch):
    def boom(self, *args, **kwargs):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(L.Trainer, "fit", boom)
    with pytest.raises(RuntimeError):
        run_train(tmp_path, "run", data_overrides(data_dir))
    assert (tmp_path / "run" / "metrics.pt").is_file() and (tmp_path / "run" / "config.yaml").is_file()
    monkeypatch.undo()
    run_train(tmp_path, "run", [*data_overrides(data_dir), "trainer.max_epochs=1"])  # no checkpoints yet: allowed


def test_prepare_only_processes_the_data_without_training(data_dir, tmp_path):
    assert run_train(tmp_path, "prep", [*data_overrides(data_dir), "prepare_only=true"]) is None
    run = tmp_path / "prep"
    assert (run / "metrics.pt").is_file() and (run / "config.yaml").is_file()
    assert not (run / "checkpoints").exists() and not (run / "logs").exists()


def test_a_provided_metrics_file_is_read_for_everything(data_dir, tmp_path, monkeypatch, capsys):
    # a metrics file made with a non-default split, percentile, channels and seed
    made_with = ["data.scale_percentile=90.0", "channels=[R1,MT]", "seed=3"]
    run_train(tmp_path, "prep", [*data_overrides(data_dir, "kfold"), "data.fold=1", "prepare_only=true", *made_with])
    source = torch.load(tmp_path / "prep" / "metrics.pt", weights_only=False)
    assert list(source.channel.values) == ["R1", "MT"] and source.attrs["fold"] == 1

    def no_scales(*args, **kwargs):
        raise AssertionError("channel scales were recomputed")

    monkeypatch.setattr("brainage.data.datamodule.BrainDataModule.compute_channel_scales", no_scales)
    # the default (random split, 3 channels, percentile 99.5, seed 0) must all be overridden by the file
    trainer = run_train(
        tmp_path, "fit", [*data_overrides(data_dir), "trainer.max_epochs=1", f"metrics={tmp_path / 'prep' / 'metrics.pt'}", "model.age_scale=50.0"]
    )
    out = capsys.readouterr().out
    assert "scale_percentile" in out and "config value ignored" in out

    run = tmp_path / "fit"
    saved = yaml.safe_load((run / "config.yaml").read_text())
    assert saved["data"]["channels"] == ["R1", "MT"] and saved["data"]["scale_percentile"] == 90.0
    assert saved["channels"] == ["R1", "MT"] and saved["model"]["age_scale"] == pytest.approx(source.age_scale.item())

    result = torch.load(run / "metrics.pt", weights_only=False)
    xr.testing.assert_identical(result, source)  # split tags, scales, age stats, attributes: all from the file
    assert list(trainer.lightning_module.embedder.encoders) == ["R1", "MT"]
    assert trainer.lightning_module.age_scale == pytest.approx(source.age_scale.item())
    train_n = int((source.split.values == "train").sum())
    assert len(trainer.datamodule.train_set) == train_n and trainer.datamodule.metrics.attrs["seed"] == 3


def test_evaluating_a_run_trained_from_a_metrics_file(data_dir, tmp_path):
    run_train(tmp_path, "prep", [*data_overrides(data_dir), "prepare_only=true"])
    trainer = run_train(tmp_path, "fit", [*data_overrides(data_dir), f"metrics={tmp_path / 'prep' / 'metrics.pt'}"])
    results = run_eval(tmp_path, "fit", "checkpoint=last")
    assert results["mae"] == pytest.approx(trainer.callback_metrics["val/mae"].item(), rel=1e-5)


class RecordingLogger(CSVLogger):
    """A CSVLogger with a LitLogger-style ``log_file``, recording what it is given."""

    files = []

    def log_file(self, path):
        self.files.append(path)


def compose_for_loggers(tmp_path, *overrides):
    with initialize_config_dir(str(CONFIG_DIR), version_base=None):
        cfg = compose("train", overrides=list(overrides), return_hydra_config=True)
    cfg.hydra.runtime.output_dir = str(tmp_path / "run")
    HydraConfig.instance().set_config(cfg)
    return cfg


@pytest.mark.parametrize(
    "group, kinds",
    [
        ("csv", [CSVLogger]), ("lit", [LitLogger]), ("csv_lit", [CSVLogger, LitLogger]),
        ("wandb", [WandbLogger]), ("csv_wandb", [CSVLogger, WandbLogger]),
    ],
)
def test_logger_group_selects_the_loggers(tmp_path, group, kinds):
    cfg = compose_for_loggers(tmp_path, f"trainer/logger={group}", "name=exp")
    loggers = [instantiate(node) for node in cfg.trainer.logger]  # LitLogger: no experiment is created here
    assert [type(lg) for lg in loggers] == kinds
    for lg in loggers:
        if isinstance(lg, LitLogger):
            assert lg.name == "exp" and lg.root_dir == str(tmp_path / "run" / "logs" / "litlogger")
        elif isinstance(lg, WandbLogger):  # no run is started here
            assert lg.name == "exp" and Path(lg.save_dir) == tmp_path / "run" / "logs"
        else:
            assert Path(lg.log_dir) == tmp_path / "run" / "logs"  # CSVLogger adds a trailing /


def test_default_logger_is_csv_only(tmp_path):
    cfg = compose_for_loggers(tmp_path)
    assert [node._target_ for node in cfg.trainer.logger] == ["lightning.pytorch.loggers.CSVLogger"]


def test_config_and_metrics_are_given_to_loggers_that_take_files(data_dir, tmp_path):
    RecordingLogger.files.clear()
    overrides = [*data_overrides(data_dir), "trainer.max_epochs=1", "trainer.logger.0._target_=test_train.RecordingLogger"]
    run_train(tmp_path, "run", overrides)
    run = tmp_path / "run"
    assert RecordingLogger.files == [str(run / "config.yaml"), str(run / "metrics.pt")]
    assert all(Path(f).is_file() for f in RecordingLogger.files)


def test_train_and_eval_with_resampling(data_dir, tmp_path, capsys):
    trainer = run_train(tmp_path, "small", [*data_overrides(data_dir), "data.resol=2.0", "trainer.max_epochs=1"])
    run = tmp_path / "small"
    assert "shape (6, 7, 5)" in capsys.readouterr().out  # (12, 14, 10) volumes at 2 mm
    assert torch.load(run / "metrics.pt", weights_only=False).attrs["resol"] == 2.0
    assert yaml.safe_load((run / "config.yaml").read_text())["data"]["resol"] == 2.0
    batch = next(iter(trainer.datamodule.val_dataloader()))
    assert batch["R1"]["data"].shape[2:] == (6, 7, 5)

    results = run_eval(tmp_path, "small", "checkpoint=last")  # eval rebuilds the same preprocessing from config.yaml
    assert results["mae"] == pytest.approx(trainer.callback_metrics["val/mae"].item(), rel=1e-5)


def test_a_metrics_file_sets_the_resol_of_the_run_using_it(data_dir, tmp_path):
    run_train(tmp_path, "prep", [*data_overrides(data_dir), "data.resol=2.0", "prepare_only=true"])
    trainer = run_train(
        tmp_path, "fit", [*data_overrides(data_dir), "trainer.max_epochs=1", f"metrics={tmp_path / 'prep' / 'metrics.pt'}"]
    )  # data_overrides says resol=1.0: the file wins
    assert trainer.datamodule.resol == 2.0
    assert yaml.safe_load((tmp_path / "fit" / "config.yaml").read_text())["data"]["resol"] == 2.0


@pytest.mark.parametrize("config", ["train", "eval"])
def test_compute_node_selects_the_launcher(config):
    with initialize_config_dir(str(CONFIG_DIR), version_base=None):
        local = compose(config, return_hydra_config=True)
        kuma = compose(config, overrides=["compute_node=kuma", "name=abc"], return_hydra_config=True)
    assert local.hydra.launcher._target_.endswith("BasicLauncher") and local.hydra.mode is None
    assert kuma.hydra.launcher._target_.endswith("SlurmLauncher") and str(kuma.hydra.mode) == "RunMode.MULTIRUN"
    assert kuma.hydra.launcher.account == "cs-433" and kuma.hydra.launcher.gpus_per_node == 1
    assert kuma.trainer.accelerator == "gpu"
    assert local.data.data_dir == "data/" and kuma.data.data_dir == "/work/cs-433/abdelwah/brainage/data"
    if config == "eval":  # a cluster eval writes where a local one does
        assert f"{kuma.hydra.sweep.dir}/abc/eval_val" == f"{kuma.runs_dir}/abc/eval_val"


def test_wandb_run_gets_the_config_and_metrics_offline(data_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "offline")
    overrides = [*data_overrides(data_dir), "trainer.max_epochs=1", "trainer/logger=csv_wandb", "trainer.logger.1.offline=true"]
    trainer = run_train(tmp_path, "run", overrides)
    run = trainer.loggers[1].experiment
    assert run.config["name"] == "run" and run.config["model"]["age_scale"] == pytest.approx(trainer.lightning_module.age_scale)
    files = Path(run.dir)
    assert (files / "config.yaml").exists() and (files / "metrics.pt").exists()
    run.finish()
