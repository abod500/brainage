"""Short sweep job folders: a job's folder is named by the overrides the sweep varies, else by its job number.

``uv run brainage -m name=x model/embedder=res,conv model.optimizer.lr=1e-4`` -> ``runs/x/embedder=res``,
``runs/x/embedder=conv`` (``lr`` is the same in every job, so it is left out); a sweep that varies nothing
(e.g. a single kuma run) -> ``runs/x/0``. ``link_job_number`` adds ``runs/x/<job number>`` as a symlink to a
named folder, so ``name=x/0`` keeps working (eval, the docs).

The swept keys are only known on the command line, so ``cli`` finds them before Hydra starts and passes them
on as the ``sweep_keys`` override; ``hydra.sweep.subdir`` (configs/train.yaml) calls the ``sweep_subdir``
resolver with them, on the compute node.
"""

import sys
from collections.abc import Sequence
from pathlib import Path

from hydra.core.override_parser.overrides_parser import OverridesParser
from omegaconf import OmegaConf

MAX_NAME = 200  # the filesystem limit is 255 bytes per path component


def swept_keys(args: Sequence[str]) -> list[str]:
    """Keys of the command-line overrides with several values (``a=1,2``, ``range(..)``, ``choice(..)``)."""
    overrides = [a for a in args if not a.startswith("-") and "=" in a]
    try:
        parsed = OverridesParser.create().parse_overrides(overrides)
    except Exception:  # let Hydra report a malformed override itself
        return []
    return [o.key_or_group for o in parsed if o.is_sweep_override()]


def short_key(key: str, keys: Sequence[str]) -> str:
    """Last component of ``key`` (``model/embedder`` -> ``embedder``) unless another key ends the same way."""
    last = lambda k: k.replace("/", ".").split(".")[-1]  # noqa: E731
    return last(key) if sum(last(k) == last(key) for k in keys) == 1 else key.replace("/", ".")


def sweep_subdir(task_overrides: Sequence[str], keys: Sequence[str], job_num: int) -> str:
    """Folder name of one job: ``<short key>=<value>`` of its swept overrides joined by ``_``, else ``<job_num>``."""
    keys = list(keys or [])
    parts = []
    for override in task_overrides:
        key, _, value = str(override).partition("=")
        key = key.lstrip("+~")
        if key in keys:
            value = value.strip("'\"").replace("/", "-").replace(" ", "")
            parts.append(f"{short_key(key, keys)}={value}")
    name = "_".join(parts)
    return name if name and len(name.encode()) <= MAX_NAME else str(job_num)


def link_job_number(out: Path, job_num: int) -> None:
    """``<sweep dir>/<job_num>`` -> ``out`` (relative symlink) when the job folder has another name."""
    link = out.parent / str(job_num)
    if link.name == out.name or link.is_symlink() or link.exists():
        return
    try:
        link.symlink_to(out.name, target_is_directory=True)
    except FileExistsError:  # another DDP rank made it first
        pass


OmegaConf.register_new_resolver("sweep_subdir", sweep_subdir, replace=True)


def cli(main) -> None:
    """Run the Hydra ``main`` with ``sweep_keys=[...]`` added when the command line sweeps something."""
    keys = swept_keys(sys.argv[1:])
    if keys:
        sys.argv.append("sweep_keys=[" + ",".join(f"'{k}'" for k in keys) + "]")
    main()
