"""CLI: evaluation on the held-out test split (docs/WORKFLOW.md §11).

The test list comes from the dataset the config names (``dataset: {version, subset}``) or, for an archived run
config (``--use-run-config``), from the name map of its ``output_root`` into the layout; both are checked against the
list sha256 that subset.json pins (``training.inputs``). Outputs go to runs/<exp>/<eval.out_subdir> or ``--out-dir``; an
existing evaluation there is refused unless ``--overwrite``.
"""
from __future__ import annotations

import sys
from pathlib import Path

from ..data.layout import LayoutError
from ..training.evaluate import evaluate
from ..training.inputs import InputError
from ..utils.config import load_config, load_run_config
from ..utils.logging_utils import get_logger
from ._common import base_parser, bootstrap

_log = get_logger(__name__)

# Blocks the current --config may override when --use-run-config is active.
# These are eval-time knobs (batch size, workers, GPU selection) that do not
# change the model architecture or feature stack.
_EVAL_ONLY_BLOCKS = ("eval", "train", "hardware")


def main() -> int:
    parser = base_parser("Evaluate a trained checkpoint on the test split.",
                         config_required=False)
    parser.add_argument("--checkpoint", required=True, type=str,
                        help="Path to a trained model .pt (best.pt or last.pt).")
    parser.add_argument("--use-run-config", action="store_true",
                        help="Build model + data pipeline from the config the "
                             "checkpoint was trained with (config_resolved.yaml "
                             "next to the checkpoint) instead of --config. If "
                             "--config is also given, it only overrides the "
                             "eval-time blocks (eval, train, hardware).")
    parser.add_argument("--out-dir", default=None, type=str,
                        help="Write the evaluation here instead of runs/<exp>/<eval.out_subdir> "
                             "(never inside data/).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace an existing evaluation (metrics.json, predictions_*) in the output folder.")
    args = parser.parse_args()
    if not args.use_run_config and not args.config:
        parser.error("--config is required unless --use-run-config is given")
    if not Path(args.checkpoint).is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")

    if args.use_run_config:
        run_cfg, run_dir = load_run_config(args.checkpoint)
        if args.config:
            cur = load_config(args.config)
            for key in _EVAL_ONLY_BLOCKS:
                if isinstance(cur.get(key), dict):
                    block = dict(run_cfg.get(key) or {})
                    block.update(cur[key])
                    run_cfg[key] = block
        cfg = bootstrap(args, cfg=run_cfg)
        _log.info("using archived training config %s", run_dir / "config_resolved.yaml")
    else:
        cfg = bootstrap(args)
    try:
        evaluate(cfg, checkpoint=args.checkpoint, out_dir=args.out_dir, overwrite=args.overwrite)
    except (InputError, LayoutError) as e:
        _log.error("evaluate: %s", e)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
