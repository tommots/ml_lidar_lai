"""Smoke tests — exercise the most error-prone, pure-numpy/pure-torch logic
without touching the actual ~30 GB stand meshes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest


# --------------------------------------------------------------------------- #
# preprocessing                                                               #
# --------------------------------------------------------------------------- #

def test_voxelgrid_indexing():
    from dl_lidar_lai.preprocessing.voxelize import VoxelGrid, compute_grid

    g = compute_grid(
        np.array([0.0, 0.0]),
        np.array([3.0, 4.0, 5.0]),
        resolution=1.0,
    )
    assert g.shape == (3, 4, 5)
    pts = np.array([
        [0.5, 0.5, 0.5],   # -> (0, 0, 0)
        [2.9, 3.9, 4.9],   # -> (2, 3, 4)
        [-0.1, 0.0, 0.0],  # OOB
    ])
    idx = g.index(pts)
    assert idx[0].tolist() == [0, 0, 0]
    assert idx[1].tolist() == [2, 3, 4]
    assert (idx[2] < 0).any()


def test_leaf_aggregation_rule():
    """LAI of a 2x2 footprint = sum(area) / 4 m², not sum of per-voxel LAI."""
    leaf_area_block = np.array([
        [[1.0, 0.5], [0.0, 0.0]],
        [[2.0, 0.0], [3.0, 1.5]],
    ])  # shape (2, 2, 2): sum_xy then /A_g
    A_g = 2 * 2  # 4 m²
    profile = leaf_area_block.sum(axis=(0, 1)) / A_g
    total = float(profile.sum())
    expected_total = float(leaf_area_block.sum() / A_g)
    assert pytest.approx(total) == expected_total


def test_sample_spec_validation():
    from dl_lidar_lai.preprocessing.samples import SampleSpec
    # Full input column to max_height_m, xy stride only.
    s = SampleSpec(
        context_size_xy=6,
        prediction_size_xy=2,
        prediction_size_z=2,
        stride_xy=2,
        max_height_m=50,
    )
    assert s.n_z == 25
    with pytest.raises(ValueError):
        SampleSpec(context_size_xy=6, prediction_size_xy=8,
                   prediction_size_z=2, stride_xy=2, max_height_m=50)
    with pytest.raises(ValueError):
        SampleSpec(context_size_xy=6, prediction_size_xy=3,
                   prediction_size_z=2, stride_xy=2, max_height_m=50)  # asymmetric pad
    with pytest.raises(ValueError):
        SampleSpec(context_size_xy=6, prediction_size_xy=2,
                   prediction_size_z=3, stride_xy=2, max_height_m=50)  # 50 % 3 != 0


def test_zshift_label_consistent(tmp_path: Path):
    """Shift the column by an even +4 m: the points and the profile move up (2 bins
    of 2 m), the origins stay (the profile is anchored at world z = 0), the total is
    unchanged; an odd shift cannot move 2 m bins by whole bins and is refused.

    Full coverage: ``tests/test_zshift.py``.
    """
    from dl_lidar_lai.preprocessing.zshift import ZSHIFT_KEY, shift_sample_npz

    n_z = 25
    prof = np.zeros(n_z, dtype=np.float32)
    prof[0], prof[1] = 0.3, 0.7                     # leaf area at 0-2 m and 2-4 m
    p = tmp_path / "s.npz"
    np.savez_compressed(
        p,
        points_xyz=np.array([[0.0, 0.0, 1.0], [1.0, 1.0, 2.0]], dtype=np.float32),
        prediction_origin_world=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        prediction_size_m=np.array([2.0, 2.0, 4.0], dtype=np.float32),
        context_origin_world=np.array([-2.0, -2.0, 0.0], dtype=np.float32),
        context_size_m=np.array([6.0, 6.0, 4.0], dtype=np.float32),
        profile_partial_lai=prof,
        total_lai=np.array(1.0, dtype=np.float32),
        n_points=np.array(2, dtype=np.int64),
        max_height_m=np.array(50, dtype=np.int64),
        prediction_size_z_m=np.array(2, dtype=np.int64),
        stand_id=np.array("st1"),
        sample_id=np.array("st1__c000_000"),
        augmentation=np.array("none"),
    )
    out = tmp_path / "s_shift.npz"
    shift_sample_npz(p, out, delta_z_m=4.0)
    want = np.zeros(n_z, dtype=np.float32)
    want[2], want[3] = 0.3, 0.7                     # moved up by 4 m = 2 bins
    with np.load(out, allow_pickle=False) as d:
        assert (d["points_xyz"][:, 2] == np.array([5.0, 6.0], dtype=np.float32)).all()
        assert (d["profile_partial_lai"] == want).all()
        assert float(d["total_lai"]) == pytest.approx(1.0)
        assert int(d["n_points"]) == 2
        assert (d["prediction_origin_world"] == 0.0).all()
        assert d["context_origin_world"][2] == 0.0
        assert str(d["sample_id"]) == "st1__c000_000__zshift+4m"
        assert str(d["augmentation"]) == "zshift+4m"
        assert float(d[ZSHIFT_KEY]) == 4.0
    with pytest.raises(ValueError):
        shift_sample_npz(p, tmp_path / "odd.npz", delta_z_m=5.0)
    assert not (tmp_path / "odd.npz").exists()


def test_yaw_rotation_round_trip():
    from dl_lidar_lai.preprocessing.rotate import rotate_points
    pts = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    out = rotate_points(pts, 360.0, center=np.zeros(3))
    np.testing.assert_allclose(out, pts, atol=1e-5)


# --------------------------------------------------------------------------- #
# splits                                                                      #
# --------------------------------------------------------------------------- #

def test_stand_split_no_leakage(tmp_path: Path):
    from dl_lidar_lai.splits.stand_split import build_splits

    # Build 6 fake stands with 2 "samples" each + an "augmented" copy
    roots = []
    for sub in ("samples", "samples_aug"):
        root = tmp_path / sub
        for s in range(6):
            d = root / f"stand_{s:02d}"
            d.mkdir(parents=True)
            for k in range(2):
                p = d / f"stand_{s:02d}__c00{k}.npz"
                np.savez_compressed(
                    p,
                    points_xyz=np.zeros((1, 3), dtype=np.float32),
                    profile_partial_lai=np.zeros(2, dtype=np.float32),
                    total_lai=np.array(0.0, dtype=np.float32),
                    n_points=np.array(1, dtype=np.int64),
                    prediction_origin_world=np.zeros(3, dtype=np.float32),
                    prediction_size_m=np.ones(3, dtype=np.float32),
                    context_origin_world=np.zeros(3, dtype=np.float32),
                    context_size_m=np.ones(3, dtype=np.float32) * 6,
                    stand_id=np.array(f"stand_{s:02d}"),
                    sample_id=np.array(f"stand_{s:02d}__c00{k}{'__aug' if sub != 'samples' else ''}"),
                    augmentation=np.array("none" if sub == "samples" else "aug"),
                )
        roots.append(root)

    out_path = tmp_path / "splits.json"
    summary = build_splits(
        sample_roots=roots,
        ratios={"train": 2/6, "val": 2/6, "test": 2/6},
        seed=0, out_path=out_path,
    )
    # No stand can appear in two splits
    sets = {k: set(v) for k, v in summary["stands"].items()}
    assert sets["train"].isdisjoint(sets["val"])
    assert sets["train"].isdisjoint(sets["test"])
    assert sets["val"].isdisjoint(sets["test"])
    # Augmented files stick to their parent
    parent_of = {}
    for split, files in summary["files"].items():
        for f in files:
            stand = Path(f).parent.name
            assert stand in sets[split]


# --------------------------------------------------------------------------- #
# model (only if torch is available)                                          #
# --------------------------------------------------------------------------- #

def test_pointnet2_forward():
    torch = pytest.importorskip("torch")
    from dl_lidar_lai.models.pointnet2 import build_model
    cfg = {
        "name": "pointnet2_ssg",
        "in_channels": 3,
        "sa_layers": [
            {"npoint": 64, "radius": 0.4, "nsample": 16, "mlp": [32, 32, 64]},
            {"npoint": 16, "radius": 0.8, "nsample": 16, "mlp": [64, 64, 128]},
        ],
        "global_mlp": [128, 256],
        "head_hidden": [128],
        "head_activation": "softplus",
        "separate_total_head": False,
    }
    model = build_model(cfg, n_z=2)
    B, N = 2, 256
    xyz = torch.randn(B, N, 3) * 0.3
    feats = xyz.clone()
    mask = torch.ones(B, N)
    out = model(xyz, feats, mask)
    assert out["profile"].shape == (B, 2)
    assert out["total"].shape == (B,)
    # consistency: total == sum(profile) when separate_total_head=False
    torch.testing.assert_close(out["total"], out["profile"].sum(-1))
    # softplus -> >= 0
    assert (out["profile"] >= 0).all()


def test_pointnet_forward():
    """Vanilla PointNet: flat encoder, same forward contract as PN++."""
    torch = pytest.importorskip("torch")
    from dl_lidar_lai.models import build_model
    cfg = {
        "name": "pointnet",
        "in_channels": 5,
        "use_xyz": True,
        "feat_mlp1": [32, 32],
        "feat_mlp2": [32, 64, 128],
        "use_input_tnet": True,
        "use_feature_tnet": True,
        "global_mlp": [64, 32],
        "head_activation": "softplus",
        "head": {"name": "mlp", "hidden": [64]},
    }
    model = build_model(cfg, n_z=3)
    B, N = 2, 200
    xyz = torch.randn(B, N, 3) * 0.3
    feats = torch.cat([xyz, torch.rand(B, N, 2)], dim=-1)   # 5 channels
    mask = torch.ones(B, N)
    mask[:, 150:] = 0.0                                     # padded tail
    out = model(xyz, feats, mask)
    assert out["profile"].shape == (B, 3)
    assert out["total"].shape == (B,)
    torch.testing.assert_close(out["total"], out["profile"].sum(-1))
    assert (out["profile"] >= 0).all()


def test_kpconv_forward():
    """Rigid KPConv encoder: same forward contract as PN++."""
    torch = pytest.importorskip("torch")
    from dl_lidar_lai.models import build_model
    cfg = {
        "name": "kpconv",
        "in_channels": 5,
        "n_kernel_points": 9,
        "kp_radius_factor": 0.7,
        "sigma_factor": 0.3,
        "stages": [
            {"npoint": 64, "radius": 0.2, "nsample": 16, "out_channels": 32, "n_blocks": 1},
            {"npoint": 16, "radius": 0.4, "nsample": 16, "out_channels": 64, "n_blocks": 0},
        ],
        "global_mlp": [64, 128],
        "head": {"name": "vertical_attention", "d_model": 32, "n_heads": 2, "n_layers": 1},
    }
    model = build_model(cfg, n_z=4)
    B, N = 2, 256
    xyz = torch.randn(B, N, 3) * 0.3
    feats = torch.cat([xyz, torch.rand(B, N, 2)], dim=-1)   # 5 channels
    mask = torch.ones(B, N)
    out = model(xyz, feats, mask)
    assert out["profile"].shape == (B, 4)
    assert out["total"].shape == (B,)
    torch.testing.assert_close(out["total"], out["profile"].sum(-1))
    assert (out["profile"] >= 0).all()


def test_combined_loss():
    torch = pytest.importorskip("torch")
    from dl_lidar_lai.training.losses import loss_from_config
    L = loss_from_config({"kind": "huber", "huber_delta": 0.2,
                          "weight_profile": 1.0, "weight_total": 0.5})
    p_hat = torch.tensor([[0.4, 0.6], [0.1, 0.2]])
    t_hat = p_hat.sum(-1)
    p_gt = torch.tensor([[0.5, 0.5], [0.0, 0.3]])
    t_gt = p_gt.sum(-1)
    out = L(p_hat, t_hat, p_gt, t_gt)
    assert "loss" in out and float(out["loss"]) >= 0.0


# --------------------------------------------------------------------------- #
# config                                                                      #
# --------------------------------------------------------------------------- #

def test_config_include_resolution(tmp_path: Path):
    from dl_lidar_lai.utils.config import load_config

    base = tmp_path / "data.yaml"
    base.write_text("output_root: /tmp/x\nmesh_root: /tmp/m\n")
    sm = tmp_path / "samples.yaml"
    sm.write_text(f"data_config: {base.name}\nsamples:\n  context_size_xy: 6\n")
    cfg = load_config(sm)
    assert cfg["output_root"] == "/tmp/x"
    assert cfg["samples"]["context_size_xy"] == 6


def test_gt_interpolation_does_not_extrapolate():
    """Model dates outside the in-situ span must not be scored.

    The lidar record (2024-04-30 .. 2026-06-23) is much longer than every
    in-situ series, so `numpy.interp`'s constant extrapolation would invent
    ground truth for flights that precede or follow all measurements.
    """
    import pandas as pd
    from dl_lidar_lai.validation.eval import interpolate_ground_truth_to_model_dates

    gt = pd.DataFrame({
        "lt": ["LT11"] * 3,
        "date": ["2024-09-20", "2024-10-20", "2024-12-16"],
        "LTLAI": [4.0, 3.0, 1.0],
    })
    pld = pd.DataFrame({
        "lt": ["LT11"] * 4,
        "date": ["2024-04-30",   # before all GT
                 "2024-10-05",   # inside -> interpolable
                 "2024-12-16",   # exactly the last campaign
                 "2026-06-23"],  # after all GT
        "model_LAI": [1.0, 2.0, 3.0, 4.0],
    })

    out = interpolate_ground_truth_to_model_dates(pld, gt, cols=("LTLAI",))
    got = dict(zip(out["date"], out["LTLAI"]))
    assert pd.isna(got["2024-04-30"]), "extrapolated before the first campaign"
    assert pd.isna(got["2026-06-23"]), "extrapolated after the last campaign"
    assert abs(got["2024-10-05"] - 3.5) < 1e-6, "interior interpolation wrong"
    assert abs(got["2024-12-16"] - 1.0) < 1e-6, "endpoint itself must be kept"

    # extrapolate=True holds the endpoints flat.
    old = interpolate_ground_truth_to_model_dates(
        pld, gt, cols=("LTLAI",), extrapolate=True,
    )
    got_old = dict(zip(old["date"], old["LTLAI"]))
    assert abs(got_old["2024-04-30"] - 4.0) < 1e-6
    assert abs(got_old["2026-06-23"] - 1.0) < 1e-6

    # A lone measurement spans nothing: no pair unless the dates coincide.
    gt1 = gt.iloc[[1]]
    lone = interpolate_ground_truth_to_model_dates(pld, gt1, cols=("LTLAI",))
    assert lone["LTLAI"].notna().sum() == 0


def test_gt_interpolation_max_gap_days():
    """Interpolation across a long campaign gap can be rejected, and is off by default."""
    import pandas as pd
    from dl_lidar_lai.validation.eval import interpolate_ground_truth_to_model_dates

    # 87-day leaf-off gap (2024-12-16 .. 2025-03-13), then a 31-day one.
    gt = pd.DataFrame({
        "lt": ["LT11"] * 3,
        "date": ["2024-12-16", "2025-03-13", "2025-04-13"],
        "LTLAI": [1.0, 0.5, 4.0],
    })
    pld = pd.DataFrame({
        "lt": ["LT11"] * 3,
        "date": ["2025-01-30",   # inside the 87-day gap
                 "2025-03-13",   # exactly on a campaign
                 "2025-03-29"],  # inside the 31-day gap
        "model_LAI": [1.0, 2.0, 3.0],
    })

    off = interpolate_ground_truth_to_model_dates(pld, gt, cols=("LTLAI",))
    assert off["LTLAI"].notna().all(), "max_gap_days must be off by default"

    on = interpolate_ground_truth_to_model_dates(
        pld, gt, cols=("LTLAI",), max_gap_days=60,
    )
    got = dict(zip(on["date"], on["LTLAI"]))
    assert pd.isna(got["2025-01-30"]), "should reject the 87-day gap"
    assert abs(got["2025-03-13"] - 0.5) < 1e-6, "a date ON a campaign is never rejected"
    # 16 days into the 31-day interval: 0.5 + (4.0 - 0.5) * 16/31
    assert abs(got["2025-03-29"] - (0.5 + 3.5 * 16 / 31)) < 1e-6, \
        "should keep the 31-day gap"


def test_hdhp_incomplete_period_carries_previous_baseline(tmp_path):
    """An unfinished season must borrow the previous season's woody baseline.

    Its own minimum is a green-up reading, which would deflate the whole
    period; woody area changes little from one year to the next, so the
    preceding leaf-off minimum is the better estimate.
    """
    import pandas as pd
    from dl_lidar_lai.validation.eval import load_harmonized_dhp

    # period 0 ends at leaf-off (0.5); period 1 is still greening up (1.0 min).
    csv = tmp_path / "pai.csv"
    pd.DataFrame({
        "ID": ["lt11"],
        "20240920": [7.0], "20250310": [0.5],     # period 0, reaches leaf-off
        "20250520": [1.0], "20250715": [8.0],     # period 1, unfinished
    }).to_csv(csv, index=False)
    splits = ["2025-04-01"]

    own = load_harmonized_dhp(csv, period_splits=splits, id_col="ID",
                              incomplete_period_baseline="own")
    prv = load_harmonized_dhp(csv, period_splits=splits, id_col="ID",
                              incomplete_period_baseline="previous")
    g_own = dict(zip(own["date"], own["HDHP_sub"]))
    g_prv = dict(zip(prv["date"], prv["HDHP_sub"]))
    w_prv = dict(zip(prv["date"], prv["woody_min"]))

    # 'own' subtracts the green-up value 1.0 from period 1.
    assert abs(g_own["2025-07-15"] - 7.0) < 1e-6
    # 'previous' subtracts period 0's leaf-off minimum 0.5 instead.
    assert abs(g_prv["2025-07-15"] - 7.5) < 1e-6
    assert abs(w_prv["2025-07-15"] - 0.5) < 1e-6
    # The completed period is untouched by the policy.
    assert abs(g_own["2024-09-20"] - g_prv["2024-09-20"]) < 1e-6
    assert abs(w_prv["2024-09-20"] - 0.5) < 1e-6

    import pytest
    with pytest.raises(ValueError):
        load_harmonized_dhp(csv, period_splits=splits, id_col="ID",
                            incomplete_period_baseline="nonsense")


def test_shortterm_window_clips_to_reference_span():
    """The short-term temporal figures must show the LTLAI/DHPLAI window only.

    The model is predicted on every lidar acquisition (2024-04 .. 2026-06) while
    the short-term references exist only for the leaf-fall season, so plotting
    the full model record squeezes the comparison into a sliver of the axis.
    """
    import pandas as pd
    from dl_lidar_lai.validation.eval import shortterm_window

    merged = pd.DataFrame({
        "lt": ["LT11"] * 5,
        "date": ["2024-04-30", "2024-09-20", "2024-11-15",
                 "2025-08-01", "2026-06-23"],
        "model_LAI": [10.0, 9.0, 2.0, 8.0, 7.0],
        "LTLAI":  [None, 5.0, 1.0, None, None],
        "DHPLAI": [None, 5.5, 0.9, None, None],
    })
    lo, hi = shortterm_window(merged, pad_days=7)
    assert lo == pd.Timestamp("2024-09-13"), lo
    assert hi == pd.Timestamp("2024-11-22"), hi
    # No short-term reference at all -> caller leaves the axis alone.
    assert shortterm_window(merged.drop(columns=["LTLAI", "DHPLAI"])) is None


def test_longterm_outputs_plot_uncalibrated_only(tmp_path):
    """Only the uncalibrated HDHP figures are produced.

    The slope-calibrated HDHPLAI rescales the reference onto the short-term
    in-situ scale, so no figure is drawn from it; its paired CSV is written for
    provenance.
    """
    import pandas as pd
    from dl_lidar_lai.validation.eval import write_longterm_outputs

    dates = ["2024-09-20", "2024-10-20", "2024-11-20"]
    paired = pd.DataFrame({"lt": ["LT11"] * 3, "date": dates,
                           "model_LAI": [9.0, 5.0, 1.5],
                           "HDHPLAI": [5.0, 3.0, 0.8]})
    paired_uncal = paired.rename(columns={"HDHPLAI": "HDHP_sub"})
    hdhp_cal = pd.DataFrame({"lt": ["LT11"] * 3, "date": dates,
                             "HDHP_raw": [5.5, 3.5, 1.3], "woody_min": [0.5] * 3,
                             "HDHP_sub": [5.0, 3.0, 0.8],
                             "HDHPLAI": [4.8, 2.9, 0.76], "period": [0] * 3})
    model_pld = paired[["lt", "date", "model_LAI"]]

    write_longterm_outputs(
        merged_long=paired, merged_long_uncal=paired_uncal, hdhp_cal=hdhp_cal,
        gt_short=None, model_pld_long=model_pld, out_dir=tmp_path,
        calibration={"slope": 0.95, "target": "DHPLAI"},
        date_start=dates[0], date_end=dates[-1], exp_name="unit-test",
    )
    names = {p.name for p in (tmp_path / "plots").glob("*.png")}
    assert "temporal_longterm_uncalibrated_per_lt.png" in names
    assert "scatter_longterm_uncalibrated.png" in names
    # the calibrated companions must not be emitted
    assert "temporal_longterm_per_lt.png" not in names
    assert "scatter_longterm.png" not in names
    assert "scatter_longterm_by_year.png" not in names
    # ...but the calibrated pairing is persisted as provenance
    assert (tmp_path / "predictions_vs_harmonized_dhp.csv").exists()
