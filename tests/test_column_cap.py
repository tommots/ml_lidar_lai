"""Tests for the LAI cap (``models/column_cap.py``) and its wiring.

CPU only, tiny hand-made samples written to ``tmp_path``. Covers:

* the column top bin: the ``min_returns`` threshold, the half-open footprint
  mask, empty / no-qualifying-bin -> -1, bin edges, agreement with the
  hand-crafted descriptor's per-bin counts;
* the mask semantics and total = sum(capped profile) (plus the separate-total
  and fusion-aux variants);
* the identity with the cap off: ``forward_model``, the NPZ / Zarr datasets and
  the Random Forest return exactly what they return without the cap;
* the cap on: neural models via ``build_model`` + ``forward_model`` (gradient
  included), the Random Forest after prediction (total-forest total, 0 when
  ``top_bin == -1``), models pickled without the cap fields;
* the config round trip (parsing, validation, YAML dump/load, shipped defaults,
  the ECOSENSE Random-Forest consistency check).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

N_Z = 25          # 50 m column / 2 m bins, as in every dataset of the project
DZ = 2.0
REPO = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# helpers                                                                     #
# --------------------------------------------------------------------------- #

def _pts(x: float, y: float, z: float, n: int) -> np.ndarray:
    return np.tile(np.array([[x, y, z]], dtype=np.float32), (n, 1))


def _cloud(*parts: np.ndarray) -> np.ndarray:
    return np.concatenate(parts, axis=0).astype(np.float32) if parts else np.zeros((0, 3), np.float32)


PRED_O = np.array([2.0, 2.0, 0.0], dtype=np.float32)   # footprint [2, 4) x [2, 4)
PRED_S = np.array([2.0, 2.0, 50.0], dtype=np.float32)


def _top(xyz: np.ndarray, m: int = 3) -> int:
    from dl_lidar_lai.models.column_cap import column_top_bin
    return column_top_bin(xyz, PRED_O, PRED_S, n_z=N_Z, dz=DZ, min_returns=m)


def _write_sample(path: Path, xyz: np.ndarray, *, sample_id: str, stand_id: str = "standA",
                  profile: np.ndarray | None = None, rng: np.random.Generator | None = None) -> Path:
    """A sample NPZ with the fields LAISampleDataset / pack_zarr / the RF read."""
    rng = rng or np.random.default_rng(0)
    if profile is None:
        profile = np.zeros(N_Z, dtype=np.float32)
        profile[:12] = rng.uniform(0.0, 0.5, 12).astype(np.float32)
    nz = np.flatnonzero(profile > 1e-9)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        points_xyz=xyz.astype(np.float32),
        points_n_returns=rng.integers(1, 4, xyz.shape[0]).astype(np.uint8),
        points_return_number=np.ones(xyz.shape[0], dtype=np.uint8),
        context_origin_world=np.array([0.0, 0.0, 0.0], np.float32),
        context_size_m=np.array([6.0, 6.0, 50.0], np.float32),
        prediction_origin_world=PRED_O,
        prediction_size_m=PRED_S,
        profile_partial_lai=profile.astype(np.float32),
        total_lai=np.float32(profile.sum()),
        n_points=np.int64(xyz.shape[0]),
        canopy_top_bin=np.int64(nz.max() if nz.size else -1),
        max_height_m=np.int64(50),
        prediction_size_z_m=np.int64(2),
        stand_id=np.array(stand_id),
        sample_id=np.array(sample_id),
        augmentation=np.array("none"),
    )
    return path


def _random_column(rng: np.random.Generator, n: int, top_z: float) -> np.ndarray:
    """Points over the 6 x 6 m context with z in [1, top_z)."""
    xyz = np.column_stack([
        rng.uniform(0.0, 6.0, n), rng.uniform(0.0, 6.0, n), rng.uniform(1.0, top_z, n),
    ]).astype(np.float32)
    return xyz


def _tiny_feature_mlp_cfg(**extra) -> dict:
    cfg = {"name": "feature_mlp", "hidden": [16], "head_activation": "softplus",
           "head": {"name": "mlp", "hidden": [16]}}
    cfg.update(extra)
    return cfg


def _tiny_pointnet2_cfg(**extra) -> dict:
    cfg = {
        "name": "pointnet2_ssg", "in_channels": 3,
        "sa_layers": [{"npoint": 32, "radius": 0.4, "nsample": 8, "mlp": [16, 16]}],
        "global_mlp": [32], "head_hidden": [16], "head_activation": "softplus",
        "separate_total_head": False,
    }
    cfg.update(extra)
    return cfg


# --------------------------------------------------------------------------- #
# top bin                                                                     #
# --------------------------------------------------------------------------- #

def test_top_bin_min_returns_threshold():
    xyz = _cloud(_pts(3, 3, 1.0, 5),      # bin 0: 5 returns
                 _pts(3, 3, 10.5, 3),     # bin 5: 3 returns
                 _pts(3, 3, 21.0, 2),     # bin 10: 2 returns
                 _pts(0.5, 0.5, 40.0, 50))  # outside the footprint: ignored
    assert _top(xyz, 3) == 5
    assert _top(xyz, 2) == 10
    assert _top(xyz, 1) == 10
    assert _top(xyz, 4) == 0
    assert _top(xyz, 6) == -1


def test_top_bin_footprint_mask_is_half_open():
    base = _pts(3, 3, 1.0, 3)                                  # bin 0
    # x0 + sx = 4.0 and y0 + sy = 4.0 are outside; x0 = y0 = 2.0 are inside.
    assert _top(_cloud(base, _pts(4.0, 3.0, 30.0, 3))) == 0
    assert _top(_cloud(base, _pts(3.0, 4.0, 30.0, 3))) == 0
    assert _top(_cloud(base, _pts(2.0, 3.0, 30.0, 3))) == 15
    assert _top(_cloud(base, _pts(3.0, 2.0, 30.0, 3))) == 15
    assert _top(_cloud(base, _pts(np.nextafter(np.float32(4.0), np.float32(0.0)), 3.0, 30.0, 3))) == 15
    assert _top(_cloud(base, _pts(np.nextafter(np.float32(2.0), np.float32(0.0)), 3.0, 30.0, 3))) == 0


def test_top_bin_empty_and_edges():
    assert _top(np.zeros((0, 3), np.float32)) == -1
    assert _top(_pts(0.5, 0.5, 10.0, 100)) == -1               # nothing in the footprint
    assert _top(_cloud(_pts(3, 3, 5.0, 2), _pts(3, 3, 9.0, 2))) == -1   # no bin reaches 3
    assert _top(_pts(3, 3, 2.0, 3)) == 1                        # z = 2.0 opens bin 1
    assert _top(_pts(3, 3, np.nextafter(np.float32(2.0), np.float32(0.0)), 3)) == 0
    assert _top(_pts(3, 3, 49.9, 3)) == 24
    # Like the descriptor's count_z features, out-of-column points are clamped
    # into the end bins (documented behavior).
    assert _top(_pts(3, 3, 50.0, 3)) == 24
    assert _top(_pts(3, 3, -0.5, 3)) == 0


def test_top_bin_matches_handcrafted_counts():
    from dl_lidar_lai.models.baselines import handcrafted_feature_vector

    rng = np.random.default_rng(7)
    for trial in range(20):
        xyz = _random_column(rng, int(rng.integers(50, 3000)), float(rng.uniform(4.0, 45.0)))
        counts = handcrafted_feature_vector(xyz, None, PRED_O, PRED_S, N_Z, 0.0, DZ)[1:1 + N_Z]
        for m in (1, 2, 3, 5, 20):
            ok = np.flatnonzero(counts >= m)
            assert _top(xyz, m) == (int(ok[-1]) if ok.size else -1), (trial, m)


# --------------------------------------------------------------------------- #
# mask semantics / total = sum                                                #
# --------------------------------------------------------------------------- #

def test_cap_profile_np():
    from dl_lidar_lai.models.column_cap import cap_profile_np

    prof = np.arange(1, N_Z + 1, dtype=np.float32)
    assert np.array_equal(cap_profile_np(prof, -1), np.zeros(N_Z, np.float32))
    assert np.array_equal(cap_profile_np(prof, N_Z - 1), prof)
    assert np.array_equal(cap_profile_np(prof, 40), prof)
    out = cap_profile_np(prof, 3)
    assert out.dtype == np.float32
    assert np.array_equal(out[:4], prof[:4]) and not out[4:].any()
    batch = np.stack([prof, prof, prof])
    out2 = cap_profile_np(batch, np.array([-1, 0, 24]))
    assert not out2[0].any()
    assert out2[1, 0] == 1 and not out2[1, 1:].any()
    assert np.array_equal(out2[2], prof)
    assert np.array_equal(prof, np.arange(1, N_Z + 1, dtype=np.float32))   # input untouched


def test_column_cap_mask_semantics():
    from dl_lidar_lai.models.column_cap import column_cap_mask

    tb = torch.tensor([-1, 0, 3, 24, 30])
    m = column_cap_mask(tb, N_Z)
    assert m.shape == (5, N_Z) and m.dtype == torch.bool
    assert m.sum(dim=1).tolist() == [0, 1, 4, 25, 25]
    assert m[2, :4].all() and not m[2, 4:].any()


def test_apply_column_cap_total_is_sum_and_aux():
    from dl_lidar_lai.models.column_cap import apply_column_cap

    g = torch.Generator().manual_seed(0)
    prof = torch.rand(4, N_Z, generator=g)
    aux = torch.rand(4, N_Z, generator=g)
    extra = torch.rand(4, 3, generator=g)
    out = {"profile": prof, "total": prof.sum(-1),
           "aux_profile": aux, "aux_total": aux.sum(-1), "extra": extra}
    tb = torch.tensor([-1, 0, 10, 24])
    capped = apply_column_cap(out, tb)
    k = torch.arange(N_Z)
    for i, t in enumerate(tb.tolist()):
        for key in ("profile", "aux_profile"):
            assert torch.equal(capped[key][i, k > t], torch.zeros(int((k > t).sum())))
            assert torch.equal(capped[key][i, k <= t], out[key][i, k <= t])
    torch.testing.assert_close(capped["total"], capped["profile"].sum(-1), rtol=0, atol=0)
    torch.testing.assert_close(capped["aux_total"], capped["aux_profile"].sum(-1), rtol=0, atol=0)
    assert capped["total"][0] == 0
    assert capped["extra"] is extra
    assert torch.equal(out["profile"], prof)                   # input dict untouched
    # Separate total head: the head's total is kept, 0 where top_bin == -1.
    sep = apply_column_cap({"profile": prof, "total": torch.full((4,), 7.0)}, tb,
                           separate_total=True)
    assert sep["total"].tolist() == [0.0, 7.0, 7.0, 7.0]
    with pytest.raises(ValueError):
        apply_column_cap(out, torch.tensor([1, 2]))


# --------------------------------------------------------------------------- #
# neural models: identity when off, cap when on                               #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("cfg_fn", [_tiny_feature_mlp_cfg, _tiny_pointnet2_cfg])
def test_forward_model_is_identity_when_cap_off(cfg_fn):
    from dl_lidar_lai.models import build_model, forward_model

    torch.manual_seed(0)
    m_none = build_model(cfg_fn(), n_z=N_Z).eval()
    m_off = build_model(cfg_fn(column_cap={"enabled": False, "min_returns": 3}), n_z=N_Z).eval()
    m_off.load_state_dict(m_none.state_dict(), strict=True)
    assert not m_none.column_cap.enabled and not m_off.column_cap.enabled
    B, N = 3, 128
    g = torch.Generator().manual_seed(1)
    xyz = torch.rand(B, N, 3, generator=g) - 0.5
    hand = torch.rand(B, N_Z + 10, generator=g) * 10
    tb = torch.tensor([-1, 2, 24])
    with torch.no_grad():
        raw = (m_none(xyz, xyz.clone(), torch.ones(B, N), hand)
               if getattr(m_none, "wants_hand_feats", False)
               else m_none(xyz, xyz.clone(), torch.ones(B, N)))
        for m in (m_none, m_off):
            for top_bin in (None, tb):        # top_bin is ignored when the cap is off
                out = forward_model(m, xyz, xyz.clone(), torch.ones(B, N), hand, top_bin=top_bin)
                assert set(out) == set(raw)
                for key in raw:
                    assert torch.equal(out[key], raw[key]), key


@pytest.mark.parametrize("cfg_fn", [_tiny_feature_mlp_cfg, _tiny_pointnet2_cfg])
def test_forward_model_applies_cap_when_on(cfg_fn):
    from dl_lidar_lai.models import build_model, forward_model

    torch.manual_seed(0)
    model = build_model(cfg_fn(column_cap={"enabled": True, "min_returns": 3}), n_z=N_Z)
    plain = build_model(cfg_fn(), n_z=N_Z)
    # The cap is not part of the weights: checkpoints stay interchangeable.
    assert list(model.state_dict()) == list(plain.state_dict())
    assert model.column_cap.enabled and model.column_cap.min_returns == 3
    B, N = 4, 128
    g = torch.Generator().manual_seed(2)
    xyz = torch.rand(B, N, 3, generator=g) - 0.5
    hand = torch.rand(B, N_Z + 10, generator=g) * 10
    mask = torch.ones(B, N)
    with pytest.raises(RuntimeError, match="top_bin"):
        forward_model(model, xyz, xyz.clone(), mask, hand)
    tb = torch.tensor([-1, 0, 7, 24])
    model.train()
    out = forward_model(model, xyz, xyz.clone(), mask, hand, top_bin=tb)
    k = torch.arange(N_Z)
    above = k.unsqueeze(0) > tb.unsqueeze(1)
    assert torch.equal(out["profile"][above], torch.zeros(int(above.sum())))
    torch.testing.assert_close(out["total"], out["profile"].sum(-1), rtol=0, atol=0)
    assert float(out["total"][0]) == 0.0
    # The loss sees the capped profile and gradients still flow to the weights.
    from dl_lidar_lai.training.losses import loss_from_config
    loss = loss_from_config({"kind": "huber"})(
        out["profile"], out["total"], torch.zeros(B, N_Z), torch.zeros(B))["loss"]
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(gr is not None and gr.abs().sum() > 0 for gr in grads)


_ALL_ARCHS = {
    "pointnet": {"name": "pointnet", "in_channels": 5, "feat_mlp1": [16, 16],
                 "feat_mlp2": [16, 32], "use_input_tnet": True, "global_mlp": [32],
                 "head": {"name": "mlp", "hidden": [16]}},
    "kpconv": {"name": "kpconv", "in_channels": 5, "n_kernel_points": 9,
               "stages": [{"npoint": 32, "radius": 0.3, "nsample": 8, "out_channels": 16,
                           "n_blocks": 1}],
               "global_mlp": [32],
               "head": {"name": "vertical_attention", "d_model": 16, "n_heads": 2, "n_layers": 1}},
    "fusion_with_aux_head": {
        "name": "pointnet2_ssg", "in_channels": 5,
        "sa_layers": [{"npoint": 32, "radius": 0.4, "nsample": 8, "mlp": [16, 16]}],
        "global_mlp": [32], "head_hidden": [16], "fuse_handcrafted": True,
        "handcrafted_mlp": [16], "fuse_point_proj": 16, "fuse_normalize": True,
        "fuse_point_dropout": 0.2, "fuse_aux_head": True,
        "head": {"name": "vertical_attention", "d_model": 16, "n_heads": 2, "n_layers": 1}},
    "pointnext_s": {"name": "pointnext_s", "in_channels": 5,
                    "stages": [{"npoint": 32, "radius": 0.4, "nsample": 8, "out_channels": 16,
                                "n_blocks": 1}],
                    "global_mlp": [32], "head": {"name": "mlp", "hidden": [16]}},
    "pn2_z_hybrid": {"name": "pn2_z_hybrid", "in_channels": 5,
                     "sa_layers": [{"npoint": 32, "radius": 0.4, "nsample": 8, "mlp": [16, 16]}],
                     "head_hidden": [16], "z_min": 0.0, "z_max": 1.0},
}


@pytest.mark.parametrize("arch", sorted(_ALL_ARCHS))
def test_cap_works_for_every_architecture(arch):
    from dl_lidar_lai.models import build_model, forward_model

    torch.manual_seed(0)
    model = build_model({**_ALL_ARCHS[arch], "column_cap": {"enabled": True, "min_returns": 3}},
                        n_z=N_Z).train()
    B, N = 3, 128
    xyz = torch.rand(B, N, 3) - 0.5
    feats = torch.cat([xyz, torch.rand(B, N, 2)], dim=-1)
    hand = torch.rand(B, N_Z + 10) * 10
    tb = torch.tensor([-1, 4, 24])
    out = forward_model(model, xyz, feats, torch.ones(B, N), hand, top_bin=tb)
    above = torch.arange(N_Z).unsqueeze(0) > tb.unsqueeze(1)
    for prefix in ("", "aux_") if "aux_profile" in out else ("",):
        assert torch.equal(out[f"{prefix}profile"][above], torch.zeros(int(above.sum())))
        assert torch.equal(out[f"{prefix}total"], out[f"{prefix}profile"].sum(-1))
    (out["total"].sum() + out.get("aux_total", torch.zeros(1)).sum()).backward()


def test_forward_model_cap_with_separate_total_head():
    from dl_lidar_lai.models import build_model, forward_model

    torch.manual_seed(0)
    model = build_model(_tiny_pointnet2_cfg(separate_total_head=True,
                                            column_cap={"enabled": True, "min_returns": 3}),
                        n_z=N_Z).eval()
    assert model.column_cap_separate_total
    B, N = 3, 128
    xyz = torch.rand(B, N, 3) - 0.5
    tb = torch.tensor([-1, 3, 24])
    with torch.no_grad():
        raw = model(xyz, xyz.clone(), torch.ones(B, N))
        out = forward_model(model, xyz, xyz.clone(), torch.ones(B, N), top_bin=tb)
    assert float(out["total"][0]) == 0.0
    assert torch.equal(out["total"][1:], raw["total"][1:])


# --------------------------------------------------------------------------- #
# datasets                                                                    #
# --------------------------------------------------------------------------- #

def _make_samples(tmp_path: Path) -> list[str]:
    rng = np.random.default_rng(3)
    files = []
    # Footprint tops at different heights; the last one has no qualifying bin.
    for i, top_z in enumerate([12.0, 31.0, 44.0]):
        xyz = _random_column(rng, 4000, top_z)
        files.append(str(_write_sample(tmp_path / "samples" / "standA" / f"standA__c{i:03d}_000.npz",
                                       xyz, sample_id=f"standA__c{i:03d}_000", rng=rng)))
    sparse = _cloud(_pts(0.5, 0.5, 10.0, 200), _pts(3.0, 3.0, 20.0, 2))
    files.append(str(_write_sample(tmp_path / "samples" / "standA" / "standA__c003_000.npz",
                                   sparse, sample_id="standA__c003_000", rng=rng)))
    return files


def _expected_top_bins(files: list[str], m: int = 3) -> list[int]:
    out = []
    for f in files:
        with np.load(f) as d:
            out.append(_top(d["points_xyz"].astype(np.float32), m))
    return out


def test_npz_dataset_top_bin_and_identity(tmp_path: Path):
    from dl_lidar_lai.data.dataset import FeatureConfig, LAISampleDataset, _collate

    files = _make_samples(tmp_path)
    kw = dict(n_points_per_sample=512, point_sampling="random", seed=11)
    feat_off = FeatureConfig(use_number_of_returns=True, use_handcrafted=True)
    feat_on = FeatureConfig(use_number_of_returns=True, use_handcrafted=True,
                            top_bin_min_returns=3)
    ds_off = LAISampleDataset(files, features=feat_off, **kw)
    ds_on = LAISampleDataset(files, features=feat_on, **kw)
    expected = _expected_top_bins(files)
    assert expected[-1] == -1 and len(set(expected)) > 2
    for i in range(len(files)):
        a, b = ds_off[i], ds_on[i]
        assert "top_bin" not in a
        assert int(b["top_bin"]) == expected[i]
        for key in a:       # the cap input changes nothing else (no RNG drawn)
            if isinstance(a[key], torch.Tensor):
                assert torch.equal(a[key], b[key]), key
            else:
                assert a[key] == b[key], key
    batch_on = _collate([ds_on[i] for i in range(len(files))])
    assert batch_on["top_bin"].tolist() == expected
    assert "top_bin" not in _collate([ds_off[i] for i in range(len(files))])


def test_zarr_dataset_matches_npz_dataset(tmp_path: Path):
    pytest.importorskip("zarr")
    from dl_lidar_lai.data.dataset import FeatureConfig, LAISampleDataset
    from dl_lidar_lai.data.pack_zarr import pack_split_to_zarr
    from dl_lidar_lai.data.zarr_dataset import LAISampleZarrDataset

    files = _make_samples(tmp_path)
    store = pack_split_to_zarr([Path(f) for f in files], tmp_path / "zarr" / "train",
                               n_z=N_Z, num_workers=1)
    feat = FeatureConfig(use_number_of_returns=True, use_handcrafted=True,
                         top_bin_min_returns=3)
    kw = dict(n_points_per_sample=512, point_sampling="random", seed=11)
    ds_npz = LAISampleDataset(files, features=feat, **kw)
    ds_zarr = LAISampleZarrDataset(store, features=feat, **kw)
    expected = _expected_top_bins(files)
    for i in range(len(files)):
        a, b = ds_npz[i], ds_zarr[i]
        assert int(a["top_bin"]) == int(b["top_bin"]) == expected[i]
        torch.testing.assert_close(a["hand_feats"], b["hand_feats"], rtol=0, atol=0)
    off = LAISampleZarrDataset(store, features=FeatureConfig(use_number_of_returns=True), **kw)
    assert "top_bin" not in off[0]


# --------------------------------------------------------------------------- #
# Random Forest                                                               #
# --------------------------------------------------------------------------- #

def _fitted_rf(**kw):
    from dl_lidar_lai.models.baselines import RandomForestFeatureBaseline, handcrafted_feature_dim

    rf = RandomForestFeatureBaseline(n_z=N_Z, z0=0.0, dz=DZ, n_estimators=5, n_jobs=1,
                                     random_state=0, **kw)
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 100, (60, handcrafted_feature_dim(N_Z))).astype(np.float32)
    yp = rng.uniform(0.0, 1.0, (60, N_Z)).astype(np.float32)      # mass in every bin
    rf._fit_features(X, yp.sum(1).astype(np.float32), yp)
    return rf


def _today_rf_prediction(rf, s: dict) -> tuple[float, np.ndarray]:
    """The Random Forest's uncapped prediction."""
    from dl_lidar_lai.models.baselines import _features_from_sample
    x = _features_from_sample(s, rf.n_z, rf.z0, rf.dz).reshape(1, -1)
    prof = np.clip(rf.rf_profile_.predict(x)[0], 0.0, None).astype(np.float32)
    tot = float(np.clip(rf.rf_total_.predict(x)[0], 0.0, None))
    return tot, prof


def test_random_forest_cap_off_is_identity_and_on_masks(tmp_path: Path):
    from dl_lidar_lai.models.baselines import _load_sample, score_baseline

    files = _make_samples(tmp_path)
    expected = _expected_top_bins(files)
    rf_off = _fitted_rf()
    rf_on = _fitted_rf(column_cap_enabled=True, column_cap_min_returns=3)
    for f, tb in zip(files, expected):
        s = _load_sample(Path(f))
        tot, prof = _today_rf_prediction(rf_off, s)
        r_off = rf_off.predict_from_sample(s)
        assert "top_bin" not in r_off
        assert r_off["pred_total"] == tot and np.array_equal(r_off["pred_profile"], prof)
        r_on = rf_on.predict_from_sample(s)
        assert r_on["top_bin"] == tb
        k = np.arange(N_Z)
        assert not r_on["pred_profile"][k > tb].any()
        assert np.array_equal(r_on["pred_profile"][k <= tb], prof[k <= tb])
        assert r_on["pred_total"] == (0.0 if tb < 0 else tot)
    rows_off = score_baseline(rf_off, files)
    rows_on = score_baseline(rf_on, files)
    assert "top_bin" not in rows_off
    assert rows_on["top_bin"].tolist() == expected
    curve_on = rf_on.tree_convergence_from_samples(files, n_points=5)
    assert np.isfinite(curve_on["mae"]).all()


def test_random_forest_pickled_before_the_cap_loads_with_cap_off(tmp_path: Path):
    from dl_lidar_lai.models.baselines import RandomForestFeatureBaseline

    rf = _fitted_rf(column_cap_enabled=True, column_cap_min_returns=4)
    path = tmp_path / "model.joblib"
    rf.save(path)
    back = RandomForestFeatureBaseline.load(path)
    assert back.column_cap_config.to_dict() == {"enabled": True, "min_returns": 4}
    old = _fitted_rf()
    del old.__dict__["column_cap_enabled"], old.__dict__["column_cap_min_returns"]
    assert not old.column_cap_config.enabled


def test_ecosense_rf_cap_must_match_the_fitted_model():
    from dl_lidar_lai.cli.ecosense_evaluate import _check_rf_column_cap
    from dl_lidar_lai.models.baselines import RandomForestFeatureBaseline

    off = RandomForestFeatureBaseline(n_z=N_Z, dz=DZ)
    on = RandomForestFeatureBaseline(n_z=N_Z, dz=DZ, column_cap_enabled=True)

    def cfg(block):
        return {"baselines": {"random_forest": ({"column_cap": block} if block else {})}}

    assert not _check_rf_column_cap(off, cfg(None), Path("m")).enabled          # no block
    assert _check_rf_column_cap(on, cfg(None), Path("m")).enabled               # no block
    assert not _check_rf_column_cap(off, cfg({"enabled": False, "min_returns": 5}), Path("m")).enabled
    assert _check_rf_column_cap(on, cfg({"enabled": True, "min_returns": 3}), Path("m")).enabled
    with pytest.raises(ValueError, match="does not match"):
        _check_rf_column_cap(off, cfg({"enabled": True}), Path("m"))
    with pytest.raises(ValueError, match="does not match"):
        _check_rf_column_cap(on, cfg({"enabled": True, "min_returns": 1}), Path("m"))


# --------------------------------------------------------------------------- #
# config                                                                      #
# --------------------------------------------------------------------------- #

def test_config_parsing_and_validation():
    from dl_lidar_lai.models.column_cap import (
        ColumnCapConfig, column_cap_from_cfg, column_cap_from_model_cfg,
        top_bin_min_returns_from_model_cfg)

    assert column_cap_from_cfg(None) == ColumnCapConfig(enabled=False, min_returns=3)
    assert column_cap_from_cfg({}) == ColumnCapConfig()
    cap = column_cap_from_cfg({"enabled": True, "min_returns": 2})
    assert cap.enabled and cap.min_returns == 2
    assert column_cap_from_cfg(cap.to_dict()) == cap
    assert column_cap_from_model_cfg({"name": "feature_mlp"}) == ColumnCapConfig()
    assert top_bin_min_returns_from_model_cfg({"column_cap": {"enabled": False}}) is None
    assert top_bin_min_returns_from_model_cfg({"column_cap": {"enabled": True}}) == 3
    assert ColumnCapConfig(False, 5).effective() == ColumnCapConfig(False, 3).effective()
    with pytest.raises(ValueError, match="unknown"):
        column_cap_from_cfg({"enable": True})
    with pytest.raises(TypeError):
        column_cap_from_cfg({"enabled": "yes"})
    with pytest.raises(TypeError):
        column_cap_from_cfg({"enabled": True, "min_returns": 2.5})
    with pytest.raises(ValueError):
        column_cap_from_cfg({"enabled": True, "min_returns": 0})
    with pytest.raises(TypeError):
        column_cap_from_cfg(True)


def test_config_round_trip_through_resolved_yaml(tmp_path: Path):
    from dl_lidar_lai.models import build_model
    from dl_lidar_lai.models.column_cap import column_cap_from_model_cfg
    from dl_lidar_lai.utils.config import dump_yaml, load_config

    cfg = {"model": _tiny_feature_mlp_cfg(column_cap={"enabled": True, "min_returns": 4})}
    dump_yaml(cfg, tmp_path / "config_resolved.yaml")
    back = load_config(tmp_path / "config_resolved.yaml")
    assert back["model"]["column_cap"] == {"enabled": True, "min_returns": 4}
    model = build_model(back["model"], n_z=N_Z)
    assert model.column_cap == column_cap_from_model_cfg(cfg["model"])
    # The shipped configs carry the keys of the study's runs, enabled, with min_returns 3 (raw YAML,
    # so the check does not depend on the working directory for their includes).
    from dl_lidar_lai.utils.config import load_yaml
    train_cfg = load_yaml(REPO / "configs" / "train.yaml")
    assert train_cfg["model"]["column_cap"] == {"enabled": True, "min_returns": 3}
    base_cfg = load_yaml(REPO / "configs" / "baselines.yaml")
    assert base_cfg["baselines"]["random_forest"]["column_cap"] == {"enabled": True,
                                                                    "min_returns": 3}
