"""Tests of scripts/compare_results.py: two result folders, numbers within a tolerance."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import compare_results as CR  # noqa: E402


def _tree(root: Path, scale: float = 1.0, src: str = "runs/summary/exp21_23") -> Path:
    root.mkdir(parents=True)
    pd.DataFrame({"model": ["a", "b"], "rmse": [1.0 * scale, 2.5 * scale], "n": [10, 12]}).to_csv(
        root / "scores.csv", index=False)
    (root / "summary.json").write_text(json.dumps({"r2": 0.5 * scale, "models": ["a", "b"], "nan": None}))
    np.savez(root / "pred.npz", total=np.array([1.0, 2.0]) * scale, ids=np.array([3, 4]))
    (root / "table.tex").write_text(f"% source: {src}/scores.csv\n1 & 2 \\\\\n")
    (root / "fig.pdf").write_bytes(b"%PDF-1.4 " + str(scale).encode())
    return root


def test_identical_trees_pass(tmp_path):
    a, b = _tree(tmp_path / "a"), _tree(tmp_path / "b")
    res = CR.compare(a, b)
    assert res["counts"] == {"identical": 5}


def test_numbers_within_the_tolerance_are_equal_and_beyond_it_differ(tmp_path):
    pub = _tree(tmp_path / "pub")
    near = _tree(tmp_path / "near", scale=1 + 1e-9)
    res = CR.compare(pub, near, rtol=1e-6)
    assert {k: v["result"] for k, v in res["files"].items()} == {
        "scores.csv": "equal", "summary.json": "equal", "pred.npz": "equal", "table.tex": "identical",
        "fig.pdf": "binary"}
    far = _tree(tmp_path / "far", scale=1.01)
    res = CR.compare(pub, far, rtol=1e-6)
    assert res["files"]["scores.csv"]["result"] == "differs" and res["files"]["pred.npz"]["result"] == "differs"


def test_replace_maps_the_reproduced_folder_and_missing_files_are_reported(tmp_path):
    pub = _tree(tmp_path / "pub")
    rep = _tree(tmp_path / "rep", src="/scratch/out")
    assert CR.compare(pub, rep)["files"]["table.tex"]["result"] == "differs"
    assert CR.compare(pub, rep, replace=[("/scratch/out", "runs/summary/exp21_23")])["files"]["table.tex"][
        "result"] == "identical"
    (rep / "extra.csv").write_text("x\n1\n")
    (pub / "scores.csv").rename(pub / "old.csv")
    res = CR.compare(pub, rep)
    assert res["files"]["extra.csv"]["result"] == "only in reproduced"
    assert res["files"]["old.csv"]["result"] == "only in published"
