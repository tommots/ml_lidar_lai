"""CLI: training (docs/WORKFLOW.md §8).

The lists and zarr stores come from the dataset the config names (``dataset: {version, subset}``, or the name map
of ``data.layout`` for an archived run config), checked against subset.json and each store's store_info.json
(``training.inputs``). An existing runs/<exp>/config_resolved.yaml that differs from the config is refused unless
``--resume`` continues that run or ``--overwrite`` starts it again (the old file is kept as
``config_resolved.yaml.replaced-<utc>``). A run folder that already holds best.pt, last.pt or history.json is
refused too, also for the same config, unless ``--resume`` or ``--overwrite`` (then they are kept as
``<name>.replaced-<utc>``). ``--resume <checkpoint>`` continues after the checkpoint's epoch: history.json keeps
the epochs up to that epoch and gets the new ones appended, and the best epoch is the one the run folder's best.pt
holds.
"""
from __future__ import annotations

import sys

from ..training.inputs import InputError
from ..training.train import train
from ..utils.logging_utils import get_logger
from ._common import base_parser, bootstrap

_log = get_logger(__name__)


def main() -> int:
    parser = base_parser("Train the LAI model.")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to a .pt checkpoint to resume from (runs/<exp>/last.pt): training continues "
                             "after its epoch, and history.json keeps the epochs up to it.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Train into runs/<exp>/ from scratch although it holds a run (best.pt, last.pt, "
                             "history.json) or its config_resolved.yaml differs from this config (the old files are "
                             "kept as <name>.replaced-<utc>).")
    args = parser.parse_args()
    cfg = bootstrap(args)
    resume = args.resume or cfg["train"].get("resume")
    try:
        train(cfg, resume_from=resume, overwrite=args.overwrite)
    except InputError as e:
        _log.error("train: %s", e)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
