"""Real-world transferability validation subsystem.

Mirrors the synthetic preprocessing -> samples -> evaluate pipeline for
real UAV LiDAR cubes acquired around in-situ litter traps (Ecosense site,
University of Freiburg). The flow is:

    1. ``ecosense.make_samples``  — LAS cubes (18x18x50 m around each LT,
       per acquisition date) -> per-sample NPZ files compatible with
       ``LAISampleDataset``. No ground truth at this stage; the GT
       profile/total fields are written as zeros.
    2. ``ground_cut.cut_floor``   — drop the lowest N m of each cube to
       compensate for terrain that is not flat (training data has a fixed
       1 m flat ground cutoff). Optionally re-floor z to 0 afterwards.
    3. ``viz.plot_cube_views``    — multi-view diagnostic plots to verify
       the ground cut.
    4. ``eval.run_validation``    — load a trained checkpoint, predict
       total LAI per sample, average over the 2 x 2 m footprints touched by
       the litter-trap crown buffer (radius ``eval.buffer_radius_m``) per
       (LT, date) cube, and compare to litter-trap LAI (LTLAI) and
       hemispherical-photo LAI (DHPLAI).
"""
