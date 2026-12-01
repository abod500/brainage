---
name: kuma-train
description: Launch brainage training runs and sweeps on the Kuma SLURM cluster (EPFL SCITAS, L40S GPUs) via `uv run brainage compute_node=kuma`. Use this whenever the user wants to train, retrain, fine-tune, run a sweep, k-fold / cross-validation, hyperparameter search, multi-GPU / DDP run, or "launch/submit/start a job" for the brainage model — even if they don't mention kuma, SLURM or the cluster, since training never runs on the login node. Also use it to retry failed sweep jobs or check on running training jobs.
argument-hint: <run name> [hydra overrides]
---

# Training on Kuma

Training runs go to SLURM through the Hydra submitit launcher in `configs/compute_node/kuma.yaml`:

```
uv run brainage compute_node=kuma name=<name> [overrides]
```

You don't need an sbatch script. The launcher writes one per job into `runs/<name>/.submitit/<job id>/`.
Run the command from the repo root (`/work/cs-433/abdelwah/brainage`) on the login node. It only submits and
monitors, and the GPU work happens on the compute nodes. The README sections "Train", "Sweeps" and "Cluster"
are the reference. Read them if a request goes beyond what is covered here.

## 1. Turn the request into a command

Map what the user asked for onto Hydra overrides. Config groups use `/` (`model/embedder=conv`,
`model/loss=huber`, `data=kfold`, `trainer/logger=csv`), and values use `.` (`model.optimizer.lr=3e-4`,
`data.batch_size=2`, `trainer.max_epochs=50`). If you're unsure an override exists, look in `configs/`
rather than guessing. A typo'd key fails at submit time, but a wrong *value* may only fail on the node.

**Every submission is a sweep.** `kuma.yaml` turns on multirun mode, so no `-m` is needed, and a single run
lands in `runs/<name>/0/`, not `runs/<name>/`. Comma-separated values become a SLURM job array (Cartesian
product over several keys, last key varies fastest). Lists inside a value need quotes:
`'model.embedder.encoder.widths=[16,32,64],[16,32,64,128]'`.

### The `metrics=` trap

`configs/train.yaml` sets `metrics:` to a saved `metrics.pt`, which **fixes the train/val split and silently
ignores** `data.fold`, `seed` and `train_val_ratio`. Add `metrics=null` whenever the run should get its
own split:

- every k-fold run: `data=kfold data.fold=0,1,2,3,4 metrics=null`
- a different `seed` or `train_val_ratio` meant to change the split
- changing preprocessing that the metrics file pins (`channels`, `data.crop`, `data.resol`, `data.scale_percentile`)

Don't add it for sweeps over lr / embedder / loss / etc. There, a shared split is what makes the jobs
comparable. If it's unclear which the user wants, ask, because a wrong guess produces results that look fine
but aren't cross-validation.

### Resources

Defaults (kuma.yaml): 1 L40S, 8 CPUs, 46 GB RAM, 48 h, at most 4 jobs at once (QoS: 4 GPUs per user).
Override per submission through `hydra.launcher.*`:

- **Multi-GPU (DDP)**: `hydra.launcher.gpus_per_node=N` (2–4). Also raise `hydra.launcher.mem_gb` to about
  `46*N`, because memory is per node and shared by all ranks. A single GPU at 40 GB has already run out of host
  RAM. The batch size is per GPU, so the effective batch is N× larger. Mention that the LR isn't scaled
  automatically (≈N× is the usual starting point) and let the user decide.
- **Short/debug runs**: lower `hydra.launcher.timeout_min` (e.g. 240) so the job schedules sooner.
- The QoS cap is 4 GPUs total: a 4-GPU sweep runs one job at a time, and 2-GPU jobs run two at a time.

## 2. Pre-flight checks

Do these before submitting, since a failed submission wastes queue time:

1. **Name is free.** If `runs/<name>/` already has job folders with checkpoints, the first job fails. Check
   `ls runs/<name> 2>/dev/null`. Propose a new name (e.g. `<name>_2`, or something descriptive of the
   overrides) rather than `overwrite=true`. Only use `overwrite=true` when the user explicitly wants to
   replace that run, because it discards the old checkpoints.
2. **Disk.** `/work` is near its quota. Checkpoints go to `/scratch/abdelwah/brainage/runs` (set in kuma.yaml,
   no backup, files older than 30 days are deleted). Logs, `config.yaml`, `metrics.pt` and wandb files
   still go to `runs/` on `/work`. If a previous job died with a disk-quota error, tell the user before
   submitting more.
3. **Show the command.** Print the exact command and how many jobs and GPUs it will use. Submit directly
   when the request was clear. Confirm first when it's large (more than 4 jobs, or multi-GPU), uses
   `overwrite=true`, or you had to guess at an override.

## 3. Submit in a detached tmux session

The submit command **blocks until every job finishes** (it shows a live job table). Run it in a detached
tmux session so that it survives this conversation and the user can attach to it:

```
cd /work/cs-433/abdelwah/brainage
tmux new-session -d -s <name> "uv run brainage compute_node=kuma name=<name> <overrides> 2>&1 | tee runs/<name>.submit.log; exec bash"
```

The session name can't contain `/` or `.`, so replace them with `_`. Then wait about 30–60 s and confirm the jobs
reached SLURM:

```
squeue -u $USER
ls runs/<name>/.submitit/
tail -n 30 runs/<name>.submit.log
```

If nothing shows up in `squeue`, read the submit log. Hydra config errors appear there immediately.

## 4. Report back

Tell the user:

- the command that was submitted
- the SLURM job id(s) and current state (PENDING / RUNNING)
- where the run folders will be: `runs/<name>/0/`, `1/`, … (and which overrides each job got, for sweeps)
- how to follow it:
  - `tmux attach -t <name>` (live table; detach with Ctrl-b d. Ctrl-C there asks whether to cancel the jobs)
  - `tail -f runs/<name>/.submitit/<job id>/<job id>_0_log.out` (a job's stdout/stderr; array jobs use `<array id>_<n>`)
  - `scancel <job id>` to stop (an array id cancels the whole array)
- how to evaluate when done: `uv run brainage-eval name=<name>/<n>`. Evaluate on SLURM, not on the login node.

## Checking on and retrying jobs

- Status: `squeue -u $USER`, `sacct -j <job id> --format=JobID,State,Elapsed,ExitCode`, and the end of each
  job's `_log.out`. A finished job prints a summary (best checkpoint, `val/mae`, wandb link).
- Failed jobs are **not** retried automatically. Rerun only those jobs with the same command plus
  `hydra.launcher.filter_job_ids="1,3" overwrite=true`. Here `overwrite=true` is expected, since those folders
  hold the failed attempt's partial checkpoints. Check the traceback first: if it's an OOM, disk quota or
  config bug, retrying unchanged will fail again.
- Host OOM (`oom_kill` in the log or sacct state `OUT_OF_MEMORY`) means you should raise `hydra.launcher.mem_gb`. GPU OOM
  means you should lower `data.batch_size`, use `trainer.precision=bf16-mixed` (L40S supports it), or raise `data.resol`.
