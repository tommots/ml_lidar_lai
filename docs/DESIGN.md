# Design

This document defines what the pipeline estimates and why it is built the way it is: the label
definition, preprocessing and augmentation, loss, splits, models, baselines, metrics, and the
assumptions behind the transfer to real data. Commands are in `docs/WORKFLOW.md`, the synthetic data
layout and the real ECOSENSE data in `docs/DATA.md`, and the trained model series in
`docs/EXPERIMENTS.md`. Configuration keys refer to the files in `configs/`; quoted values
are those of the committed configs unless a section names the model series.

## 1. Objective and targets

The pipeline estimates the Leaf Area Index (LAI) of forest from UAV LiDAR point clouds:

```
LAI = one-sided leaf area in a column / ground area of the column      [m² m⁻²]
```

The models are trained on synthetic stands, for which the leaf area is known exactly from the tree
meshes, and are applied to real acquisitions (§9).

The unit of prediction is a 2 × 2 m prediction footprint (`samples.prediction_size_xy`), extruded
from z = 0 to `samples.max_height_m` = 50 m. For each footprint a model predicts

1. the vertical LAI profile: partial LAI in n_z = `max_height_m / prediction_size_z` = 25 height
   bins of 2 m (`samples.prediction_size_z`), where bin k covers z ∈ [2k, 2k + 2) m, and
2. the total LAI, the sum of the profile.

| Term | Meaning |
|---|---|
| Stand | One synthetic forest scene: a mesh and its simulated scan. The unit of the data splits (§5). |
| Return | One recorded echo of a laser pulse. A pulse can produce several returns (LAS fields `number_of_returns`, `return_number`). |
| Base voxel | A 1 × 1 × 1 m cell of the per-stand grid on which leaf area and points are stored (§3.1). |
| Prediction footprint | The 2 × 2 m column for which LAI is labeled and predicted. |
| Context window | The 6 × 6 m column (`samples.context_size_xy`) centered on the footprint; its points are the model input. |
| Sample | One context window with its points, the label profile and the total LAI of its footprint (§3.3). |
| z-bin (height bin) | A 2 m interval of the profile, aggregated from two layers of base voxels. |

### 1.1 Leaf-area definition

Only mesh faces with a leaf material count toward leaf area; bark, twig, wood, stem and fruit
materials do not. Each material of the `.mtl` file is classified in this order
(`voxelize.leaf_identification` in `configs/preprocess.yaml`):

1. The `helios_classification` directive, when present and `use_helios_classification: true`: first
   digit 1 is leaf, 2 is wood.
2. Otherwise the material name: a leaf material contains a leaf keyword (`leaves`, `leaf`,
   `foliage`, `needle`) and no wood keyword (`twig`, `bark`, `branch`, `wood`, `stem`, `trunk`,
   `fruit`).

The classification code is the primary signal because material names differ between species
(conifer materials, for example, are named after needles), and name matching alone misclassifies
some of them.

Leaves are exported as one-sided polygons, so the area of a face is its one-sided leaf area and no
factor is applied (`leaves_double_sided: false`). For meshes that model both sides of each leaf,
`leaves_double_sided: true` halves the area.

The point clouds contain returns from leaves and wood alike; the labels contain leaf area only.

### 1.2 Aggregation rule

Leaf area is stored as absolute area per base voxel, A_leaf[i, j, k] in m², never as per-voxel LAI.
A footprint of N_x × N_y m gets

```
partial_lai[k'] = Σ_{i ∈ I, j ∈ J, k ∈ K(k')} A_leaf[i, j, k] / (N_x · N_y)
total_lai       = Σ_k' partial_lai[k']
```

where I and J are the voxel columns of the footprint and K(k') are the voxel layers of z-bin k'.
Summing areas first and dividing once by the ground area is exact for every footprint size;
averaging per-voxel LAI values would be wrong whenever the footprint area differs from 1 m². The
pipeline therefore never materializes per-voxel LAI.

### 1.3 Grid resolution

The two grids serve different purposes.

- The 1 m base grid is the storage grid. The expensive pass over the multi-gigabyte meshes runs
  once per stand. Every footprint and bin size that is a whole number of meters is then aggregated
  from the stored grid by summation, without reading the meshes again. Sample sizes are therefore
  integers (§3.3), and the ground cutoff is an integer number of meters (§3.2).
- The 2 × 2 m footprint and the 2 m bins are the prediction grid: cubic 2 m label cells nested in
  the base grid. Coarser products are built from the footprint predictions; on real data the
  references describe a plot, and the prediction for a plot is the mean over its footprints (§9.2).

All model series use the same grid (6 m context, 2 × 2 m footprint, 2 m bins); the grid resolution
is not varied between experiments.

### 1.4 Profile and total

Both outputs are stored, plotted and scored. For every neural model the total is the sum of the
predicted profile (§6.2). The Random Forest predicts total and profile with two independent forests,
so its total is not the sum of its profile (§7.1). The profile is evaluated on synthetic data only,
because the real-data references integrate over the whole canopy (§9.3).

## 2. Data sources and checks

Each synthetic stand has two upstream inputs:

| | Mesh | Point cloud |
|---|---|---|
| Producer | Procedurally grown tree models (The Grove, through the `growpy` wrapper) | Virtual laser scanning (VLS) of the mesh with HELIOS++, emulating the UAV sensor (DJI Zenmuse L2) |
| File | `<mesh_root>/<stand>/forest_combined.obj` and `forest_combined.mtl` | `<scan_root>/<scan_dir>/combined/combined_points_classified.las` (or `.laz`) |

Each scan is simulated from its mesh in the same coordinate frame, over a flat virtual ground at
z = 0. `mesh_root` and `scan_root` come from the version contract, the file names from `configs/data.yaml`. The scan run of
each stand (`scan_dir`) is pinned in the stands table of its data version
(`configs/datasets/<v>/stands.csv`), and the upstream settings are recorded in the version spec
(`configs/datasets/<v>.yaml`, docs/DATA.md §3).

`dl-lidar-lai-check-data` pairs meshes and scans by stand folder name. It checks that every stand
has its mesh file and exactly one point cloud in its pinned scan run, writes the problems to
`<log dir>/discovery_problems.json` and the matched pairs to `data/<v>/checks/paired_stands.json`,
and exits non-zero if it finds a problem.

The check uses file names only. A geometric check (bounding boxes, overlap) would open meshes of
several gigabytes on every run, and spatial agreement holds by construction because each scan is
simulated from its mesh. Mesh and scan share one voxel grid (§3.1); the sample QC plots overlay
points, leaf voxels and the leaf mesh of a sample (docs/WORKFLOW.md §12).

## 3. Preprocessing

### 3.1 Base voxelization

`dl-lidar-lai-voxelize` voxelizes each stand once at `voxelize.resolution` = 1.0 m.

- Grid origin: (min x, min y, 0) of the stand, shared by the leaf-area grid and the point index, so
  both grids are co-aligned.
- Leaf area: each leaf face (quads are split into two triangles) is assigned with its full area to
  the voxel that contains its barycenter. Leaf faces are much smaller than a voxel, so the
  assignment shifts area only for faces that straddle a voxel boundary, and stand totals are
  conserved; clipping every triangle against the voxel planes would be exact but would multiply the
  cost of the mesh pass.
- Storage: one Zarr group per stand with the leaf-area grid (float32, m²), the point-count grid
  (uint32), the points in a CSR layout (`points_xyz` and per-voxel `point_offsets`) and, when the
  LAS provides them, the per-point `number_of_returns` and `return_number`
  (`store_number_of_returns`, `store_return_number`). A metadata file per stand and a stand index
  accompany it (file layout: docs/DATA.md §2).
- The stand-level `overall_lai` in the metadata divides the total leaf area by the area of the whole
  grid. It is not the mean of the footprint labels, because footprints exclude the stand margin
  (§3.3).

### 3.2 Ground filter

`dl-lidar-lai-filter-ground` removes returns below `ground_filter.z_min` (1 m in
`configs/preprocess.yaml`): keep = z ≥ z_min. A height cutoff is sufficient because the synthetic
scenes have a flat ground at z = 0; real data need a terrain-following cut (§9.2). The filter is a
function from heights to a keep mask (`preprocessing/ground_filter.py`), so another filter can take
its place.

`z_min` must be a positive integer number of meters; other values raise a `ValueError`. The label
is cut at the same height: sample generation sets the leaf area of the lowest z_min / resolution
voxel layers to zero (`samples.zero_profile_below_z_min_m: from_preprocess` reads the value from
`configs/preprocess.yaml`, so input and label cannot disagree). An integer cutoff falls on a voxel
boundary. A fractional cutoff would cut through a voxel layer whose leaf area cannot be split, and
the label would either keep leaf area below the lowest input point or lose leaf area above it. With
z_min = 1 m, bin 0 holds the leaf area between 1 and 2 m.

### 3.3 Sample generation

`dl-lidar-lai-make-samples` cuts each stand into samples (`configs/samples.yaml :: samples`; keys
and the sample file schema in docs/WORKFLOW.md §5):

- Context window of 6 × 6 m (`context_size_xy`) with the 2 × 2 m footprint (`prediction_size_xy`)
  at its center. The context adds the surroundings of the footprint: off-nadir pulses that reach
  the footprint enter the canopy outside it, and crowns extend across footprint boundaries. All
  sizes are whole meters (§1.3), the footprint is centered (context minus footprint is even), and
  `max_height_m` is a multiple of `prediction_size_z`.
- Full columns: every sample spans z from 0 to `max_height_m` (50 m), with no vertical window or
  stride, so a bin index is the same absolute height in every sample.
- Horizontal stride `stride_xy` = 2 m from the stand's minimum voxel corner. With the stride equal
  to the footprint size, the footprints tile the stand without overlap; the context windows
  overlap.
- A context window must lie inside the stand grid, so at least the outer (6 − 2) / 2 = 2 m of each
  stand never becomes a footprint.
- A sample is dropped when its context column holds fewer than `min_points_per_sample` (100) points.
- The label is the §1.2 aggregation over the footprint. `canopy_top_bin` is the highest bin with a
  non-zero label (−1 for an empty profile); it sets the loss weights (§4). Augmented copies keep the
  `stand_id` of their source (§5).

### 3.4 z-shift

The tallest synthetic canopy top is 31 m (`canopy_top_m` in the stands tables), so unshifted labels
hold no leaf area in the upper bins, while real canopies can be taller. The z-shift adds copies of
footprints of tall stands whose whole column, points and label, sits Δz higher, so that the models
see leaf area at heights the synthetic stands do not reach.

Points and label move together because the frame is anchored at z = 0: bin k always covers
z ∈ [2k, 2k + 2) m, the loader scales z from z = 0 (§6.3), and the hand-crafted descriptor bins
heights from z = 0. Raising only the points would pair a raised canopy with a label at its original
height.

The transform (`preprocessing/zshift.py`):

| Field | Change |
|---|---|
| `points_xyz[:, 2]` | + Δz |
| `profile_partial_lai` | shifted up by Δz / `prediction_size_z_m` bins, zero-filled below |
| `canopy_top_bin` | + Δz / `prediction_size_z_m` (−1 stays −1) |
| `total_lai`, `n_points`, return channels, footprint and context origins | unchanged |
| `sample_id`, `augmentation` | suffix `__zshift+<D>m`, value `zshift+<D>m` |
| `augmentation_zshift_m` | added: Δz; thinned and rotated copies of a shifted sample keep it |

Δz must be a positive integer multiple of the bin height, that is an even number of meters. A shift
that would push leaf area past the top bin or a return to or above `max_height_m` raises an error,
and a sample that is already shifted is refused.

The z-shift training data are a z-shift subset: a spec with `extends: <parent>` and a `zshift` block
in `configs/datasets/<v>/<s>.yaml`, built by `dl-lidar-lai-subset build` (docs/DATA.md §5).

- Every footprint of the train and validation stands with a nominal height of at least
  `zshift.min_height_m` (25 m) gets one shifted copy, with Δz drawn per footprint from the set for
  its stand height (`shift_sets_m`; the values per subset are in docs/DATA.md §2.4), plus five
  thinned and three rotated copies of that copy.
- Only the tall stands are shifted, so the shifted copies remain a minority of the training set.
- The test split is unchanged. One shifted copy of every test-stand footprint (`probe_shifts_m`)
  forms a probe set (`probe_files.json`) that belongs to no split and serves diagnostics.

The transform changes elevation, not biology. A shifted column has no returns between the ground cut
and z_min + Δz, where a real stand of that height has stems and understory, and its crown
architecture, occlusion, multiple-return statistics and beam divergence remain those of the shorter
stand. The z-shift is therefore not part of the default recipe (`configs/augment.yaml ::
zshift.enabled: false`). `dl-lidar-lai-augment-zshift` shifts every stand, test stands included,
into a separate folder (`--out`) outside the data versions; it does not build training data.

### 3.5 Random thinning

`dl-lidar-lai-augment-thin` writes copies with 10, 20, 30, 40 and 50 % of the points removed at
random (`thinning.remove_percent_list`), seeded per file. The label is unchanged because leaf area
does not depend on point density.

The thinned copies matter mainly for the hand-crafted descriptor, which contains absolute point
counts (§6.3). The point encoders read a fixed-size subsample (§6.3), so thinning changes their input
only for samples it pushes below `data.n_points_per_sample`: 3.76 % of the samples at the strongest
level (`runs/summary/new_foliage_max75_paper/thinning_reach.csv`, computed on `v1/foliage_max75`).

### 3.6 Yaw rotation

`dl-lidar-lai-augment-rotate` writes copies rotated about the vertical axis by 90°, 180° and 270°
(`rotate.angles_deg`). Only yaw is used, because pitch or roll would break the alignment of z with
gravity on which the height bins rest. The points rotate about their centroid, and the footprint
and context centers rotate with them. For multiples of 90° the square footprint maps onto an
axis-aligned square of the same size that holds the rotated points of the original footprint, so
the label is unchanged. The angle and the rotation center are stored with the copy.

### 3.7 Loader-side augmentation

`data.on_the_fly` provides three augmentations applied at load time: continuous yaw
(`random_yaw`), thinning with a random keep fraction (`random_thinning`) and Gaussian jitter
(`random_jitter`). The runs of the model series set all three to `false` and use the stored copies
of §3.5 and §3.6 instead:

- `random_jitter` adds noise after normalization (§6.3), where the xy unit is the 6 m context width
  and the z unit is the 50 m column height. A `sigma` of 0.02 is 0.12 m horizontally but 1 m
  vertically, half a height bin, on every point.
- `random_yaw` rotates the points about the footprint center by an arbitrary angle, while the label
  belongs to the axis-aligned footprint. Except at multiples of 90° the footprint then holds other
  points than the label describes, and the descriptor computed on it no longer matches the label.
- `random_thinning` rarely changes the encoder input, for the reason given in §3.5.

## 4. Loss

`training/losses.py`, configured in `configs/train.yaml :: loss`:

```
L = weight_profile · L_profile + weight_total · L_total   (+ fuse_aux_weight · L_aux)
```

- Element loss: Huber with δ = 0.2 (`kind: huber`, `huber_delta`), less sensitive than the squared
  error to the few footprints with extreme LAI. `kind: mse` is available.
- L_profile: the per-bin loss, averaged with the weights of the canopy-top mask
  (`canopy_top_mask`). Bins at or below `canopy_top_bin` have weight 1, bins above it weight 0.05
  (`above_weight`). Above the canopy the label is zero by definition, and these bins are the
  majority in most samples: at full weight they would dominate the profile term, and at weight 0
  nothing would penalize LAI placed above the canopy. Computed in linear space
  (`profile_log_space: false`).
- L_total: the loss of the total in log1p space (`total_log_space: true`). Total LAI is long-tailed;
  in linear space the tail dominates the gradient and the cheapest direction is toward the batch
  mean (range collapse). In log1p space the loss weighs relative rather than absolute errors.
- Weights: `weight_profile` = 5, `weight_total` = 2. The profile term is a mean over 25 bins and
  numerically small; the weighting makes the optimizer fit the shape of the profile, not only its
  integral.
- The predicted total is the sum of the predicted profile (§6.2), so L_total is a second view of the
  same outputs that weighs the integral. With `model.separate_total_head: true`, a separate head
  predicts the total.
- With the auxiliary head of the fusion models (§6.2), the loss of that head's outputs is added with
  weight `model.fuse_aux_weight`.
- With the LAI cap on (§6.4), the loss is computed on the capped profile.

## 5. Splits

- Splits are made at stand level. All footprints of a stand and all augmented copies of them
  (thinning, rotation, z-shift and their combinations) are in the split of that stand. Neighboring
  footprints of a stand overlap the same crowns and share most of their context; a footprint-level
  split would place near-duplicates of test footprints in the training data and overstate the
  scores.
- Augmented copies carry the `stand_id` of their source, which places them in the right split.
- Ratios train : val : test = 0.70 : 0.15 : 0.15 of the stands, drawn with seed 1337 (the sorted
  stand ids are shuffled, then cut).
- The stand assignment of a subset is fixed in its spec (`configs/datasets/<v>/<s>.yaml`, drawn by
  `dl-lidar-lai-subset draft`), and `dl-lidar-lai-subset build` writes the file lists
  `data/<v>/subsets/<s>/splits.json` (docs/DATA.md §3, §5). A z-shift subset keeps the stand
  assignment and the test list of its parent. `dl-lidar-lai-make-splits` builds lists for sample
  folders outside `data/`.
- The validation split selects the checkpoint (§10.3); the test split serves only the reported
  synthetic scores (§8.3).

Training sampler (`train.sampling`): `kind: uniform`, the default of `configs/train.yaml`, shuffles
the training list every epoch. `kind: inverse_freq` counters the long tail of total LAI: it draws
samples with replacement, with weights (1 / size of the sample's total-LAI bucket)^`power`, normalized
to a mean of 1 and clamped to [`min_weight`, `max_weight`] (`configs/train.yaml`: buckets `bins`,
`power` 0.5, that is the inverse square root of the bucket size, `min_weight` 0.2, `max_weight` 20).
The weighted sampler is available only on the single-GPU path. Under DDP (§10.2) the trainer samples
uniformly, and the run manifest records the sampler that ran (docs/WORKFLOW.md §8.3). The run
configurations of the model series set `inverse_freq`; the series trained on two GPUs and therefore
sampled uniformly.

## 6. Models

### 6.1 Constraints

- Resource budget: two GPUs (NVIDIA RTX A6000, 48 GB each), 40 CPU cores and 500 GB RAM.
- Sample size: a sample spans 6 × 6 × 50 m (1,800 base voxels), and a stored sample holds a median
  of 201,930 points (`runs/summary/new_foliage_max75_paper/thinning_reach.csv`, `v1/foliage_max75`).
  Every sample is reduced to a fixed budget of 16,384 points (§6.3); the default PointNet++ then
  trains with 32 samples per GPU (`train.batch_size` is per rank).
- Output: 25 values per sample. The cost lies in the encoder, so the architectures differ there and
  share the output heads.
- Portability: every model is implemented in plain PyTorch without compiled extensions (§10.1).

### 6.2 Architectures

All models share one interface: `forward(xyz, feats, mask[, hand_feats])` returns `profile`
(B, n_z) and `total` (B,). The profile passes through a softplus (`head_activation`), so partial LAI
is non-negative, and the total is the sum of the profile unless `separate_total_head: true`.
`model.name` selects the architecture (`models/__init__.py :: build_model`); "model series" marks the
models trained in the series of docs/EXPERIMENTS.md:

| `model.name` | Model | Input | Use |
|---|---|---|---|
| `feature_mlp` | Feature-MLP | hand-crafted descriptor (§6.3) | model series |
| `pointnet2_ssg` | PointNet++ (single-scale grouping) | points | default; model series |
| `pointnet` | PointNet | points | model series |
| `kpconv` | KPConv with rigid kernels | points | model series |
| `pointnet2_ssg` with `fuse_handcrafted: true` | Fusion of PointNet++ and the descriptor | points and descriptor | model series |
| `pointnext_s` | PointNeXt-S (InvResMLP blocks) | points | available |
| `pn2_z_hybrid` | PointNet++ encoder, pooling per z-slab, 1-D head along z | points | available |
| `voxel3d_cnn` | 3-D CNN on the base-voxel occupancy and count grid | voxel grid | model class only; the data loaders provide no voxel-grid input |

The models of the series vary the representation and the encoder operator:

- PointNet++ (`models/pointnet2.py`): three set-abstraction layers with 2048, 512 and 128 centroids
  chosen by farthest-point sampling, ball radii 0.10, 0.20 and 0.40, 32 neighbors per ball, and
  shared MLPs [64, 64, 128], [128, 128, 256] and [256, 256, 512]; then a global max-pool, a global
  MLP [512, 1024] and the output head. The radii are in the normalized frame (§6.3), where 0.10 is
  0.6 m horizontally and 5 m vertically, so each ball is an ellipsoid elongated along z.
- PointNet (`models/pointnet.py`): per-point shared MLPs ([64, 64], then [64, 128, 1024]) and a
  masked max-pool, with no local grouping. The input 3 × 3 transform is on; the feature transform is
  off because its orthogonality regularizer is not part of the loss. The global feature width (1024),
  the global MLP and the head match PointNet++, so the difference between the two measures what local
  geometric context contributes.
- KPConv (`models/kpconv.py`): rigid kernel-point convolution with 15 kernel points (the center and
  14 points on a Fibonacci shell at 0.7 of the ball radius) and linear influence with σ = 0.3 of the
  ball radius. Each stage is a strided KPConv layer followed by one residual KPConv block, with the
  PointNet++ sampling schedule (centroids, radii, neighbors) and widths 64, 128 and 256; a global MLP
  [512, 1024] follows the stages. Both encoders therefore see the same points at the same scales and
  differ in the operator: PointNet++ max-pools an MLP over the neighbors, KPConv weights each
  neighbor by its position relative to the kernel points.
- Feature-MLP (`models/feature_mlp.py`): batch normalization of the hand-crafted descriptor, an MLP
  [256, 256, 128] and the output head; it ignores the raw points. It uses the same features as the
  Random Forest (§7.1) with a learned regressor, so the two separate the effect of the regressor from
  that of the representation.
- Fusion (`fuse_handcrafted: true`): the descriptor, encoded by an MLP (`handcrafted_mlp`,
  [64, 64]), is concatenated with the PointNet++ global feature before the head. The 1024-wide point
  feature can drown out the 64-wide descriptor branch, so four options rebalance the branches:
  `fuse_point_proj` projects the point feature to a smaller width, `fuse_normalize` applies layer
  normalization to both branches, `fuse_point_dropout` zeroes the whole point branch for a random
  share of samples during training, and `fuse_aux_head` adds an auxiliary head on the descriptor
  branch alone, whose loss enters with `fuse_aux_weight` (§4). The fusion runs of the series differ in
  these options (docs/EXPERIMENTS.md).

Output heads (`model.head.name`):

- `vertical_attention`, used by every run of the series: a two-layer pre-norm Transformer encoder
  (4 heads, width 128, dropout 0.1) over one token projected from the global feature and n_z bin
  tokens, each the sum of a learned bin embedding and a sinusoidal height embedding. Each bin token
  is projected to one value, so each bin can draw on different parts of the global feature.
- `mlp`: an MLP trunk (`head_hidden`) and a linear projection to n_z values.

Point Transformer variants, deformable KPConv and sparse 3-D CNNs (MinkowskiEngine, TorchSparse) are
not implemented. They need compiled extensions or much more memory per sample, a cost not justified
on the budget of §6.1 for an output of 25 values.

### 6.3 Inputs and point sampling

Coordinates (`data/dataset.py :: normalize_to_footprint`):

- x and y relative to the footprint center, divided by `context_size_xy` (6 m): xy ∈ [−0.5, 0.5].
- z from z = 0, divided by `max_height_m` (50 m): z ∈ [0, 1].

The axes are scaled separately because the column is 50 m tall and 6 m wide. With one common scale
the ball neighborhoods of the encoders would be local in xy but span most of the column in z, and
the vertical structure would be lost. Each sample keeps its absolute footprint origin, so predictions
can be mapped back.

Per-point channels (`data.features`):

| Key | Channels |
|---|---|
| `use_xyz` | normalized x, y, z (3) |
| `use_number_of_returns` | LAS `number_of_returns` / 7 (1) |
| `use_return_number` | LAS `return_number` / 7 (1) |

The point models of the series use all five channels (`model.in_channels: 5`); the return-channel
ablation uses xyz only (`in_channels: 3`). `model.in_channels` must equal
3 · `use_xyz` + `use_number_of_returns` + `use_return_number`; a mismatch fails at the first forward
pass. A requested channel that the samples do not contain raises a `RuntimeError` that names the
preprocessing flag (`voxelize.store_*`).

Point budget: every sample is reduced to `data.n_points_per_sample` = 16,384 points. The subsample
is random (`data.point_sampling` and `eval.point_sampling`: `random`; `fps` selects farthest-point
sampling) and seeded per sample (seed + sample index), so a sample gets the same subset in every
epoch and every evaluation. Samples with fewer points are zero-padded, and a binary mask excludes the
padding from every pooling and neighbor search. Farthest-point sampling is used inside the encoders
to choose the set-abstraction centroids. Because each encoder reads a fixed number of points drawn
from the whole context column, the absolute point density of an acquisition largely drops out of the
point-model input; the distribution of the points over height and position remains.

Hand-crafted descriptor (`models/baselines.py :: handcrafted_feature_vector`): computed from all
points inside the 2 × 2 m footprint (not from the subsample), in world meters, with the bins of the
label (n_z bins of 2 m from z = 0):

| Feature | Count |
|---|---|
| number of points in the footprint | 1 |
| number of points per bin | n_z |
| height percentiles 5, 25, 50, 75, 95 | 5 |
| mean and standard deviation of height | 2 |
| entropy of the per-bin counts | 1 |
| fraction of points with `number_of_returns` > 1 | 1 |

The width is n_z + 10 = 35. For the return-channel ablation,
`data.features.handcrafted_use_n_returns: false` (Random Forest:
`baselines.random_forest.use_n_returns: false`) drops the last feature (width 34). The descriptor
feeds the Random Forest, the Feature-MLP and the fusion models; selecting `feature_mlp` or
`fuse_handcrafted: true` enables `data.features.use_handcrafted` automatically. Unlike the encoder
input, the descriptor contains absolute point counts, which is why the thinned copies (§3.5) matter
for these models.

### 6.4 LAI cap

Leaf area can only be present where the scan recorded returns, but unconstrained models leak small
amounts of LAI into empty bins above the canopy. The LAI cap (`models/column_cap.py`) enforces the
constraint:

```
top_bin    = highest bin k (z ∈ [2k, 2k + 2) m) that holds at least min_returns of the
             sample's points inside the 2 × 2 m footprint, counted over all points
             before the subsample; −1 if no bin qualifies
profile[k] = 0 for every k > top_bin                 (top_bin = −1: the whole profile is 0)
```

The footprint mask and the binning are those of the descriptor (§6.3), so `top_bin` is the highest
per-bin count feature that reaches `min_returns`. `top_bin` (from the points) is distinct from
`canopy_top_bin` (from the label, §3.3).

- Neural models (`model.column_cap: {enabled, min_returns}`): `models.forward_model` applies the cap
  directly after the forward pass, and every path calls it: training loss, validation, synthetic test
  evaluation and real-data inference. The total is the sum of the capped profile, and the capped bins
  receive no gradient. Applying the cap during training, rather than only after prediction, lets the
  model learn the constraint instead of having its output truncated.
- Random Forest (`baselines.random_forest.column_cap`): the output of the profile forest is masked
  after prediction; the total stays the prediction of the total forest and is set to 0 when
  `top_bin` is −1. The setting is fixed at fit time and stored in `model.joblib`; the ECOSENSE
  evaluation refuses a `column_cap` block that disagrees with it. Out-of-bag metrics are uncapped.
- The model series uses the cap with `min_returns: 3`; the committed configs have it off. Unknown keys
  in the block raise an error, so a misspelled key cannot leave the cap off silently. Without the
  block, or with `enabled: false`, predictions are unchanged.
- `top_bin` is computed after loader-side thinning and before loader-side rotation (§3.7). With the
  cap on, `metrics.json` records the setting and `predictions_profile.npz` stores `top_bin` per
  sample.

### 6.5 Comparison protocol

Within a model series only the `model:` block changes. The series holds fixed (docs/EXPERIMENTS.md):

- Data: the subset and its stand-level lists, the five point channels (three in the return-channel
  ablation), 16,384 points with random subsampling, no loader-side augmentation.
- Loss: §4 with its weights and canopy-top mask, and the LAI cap with `min_returns: 3`.
- Optimization: AdamW (learning rate 5 × 10⁻⁴, weight decay 10⁻⁴), cosine schedule with 5 warm-up
  epochs, 40 epochs, gradient clipping at 5, bf16 mixed precision, EMA weights with decay 0.999, a
  per-rank batch of 32 on two GPUs, seed 1337.
- Head: `vertical_attention`.

KPConv reuses the PointNet++ sampling schedule and PointNet matches its global feature width and
head, so differences between the encoders are attributable to the operator. Every training run
writes `runs/<exp>/config_resolved.yaml` and `runs/<exp>/run_manifest.json` (configuration and
split-list hashes, parameter count), and all models are scored by the same evaluators (§8, §9).

## 7. Baselines

### 7.1 Random Forest

A supervised reference on the hand-crafted descriptor (§6.3):
`models/baselines.py :: RandomForestFeatureBaseline`, run by `dl-lidar-lai-baselines` with
`configs/baselines.yaml`.

- Two scikit-learn `RandomForestRegressor`s: one for the total and one multi-output forest for the
  profile. The total is therefore not the sum of the profile. Both predictions are clipped at zero.
- Hyperparameters: `n_estimators` 300, `max_depth` null (no depth limit), `min_samples_leaf` 2,
  seed 1337.
- Fitted on the descriptors of every sample in the training list, augmented copies included,
  computed from all footprint points of the stored samples. A random forest has no epochs and uses no
  validation split.
- The out-of-bag (OOB) estimate of the total forest is a fitting diagnostic, not a generalization
  score: bagging resamples footprints, not stands, and footprints of one stand are correlated. For
  `runs/v2_foliage_max75_zshift_exp21b_baselines/random_forest/` the OOB R² of the total is 0.99
  (`fit_summary.json`), against an R²(1:1) of 0.67 on the stand-disjoint test split
  (`eval/metrics.json`). Reported scores come from `eval/`.
- The real-data evaluations load the fitted `model.joblib`; they never refit it.

A random forest models non-linear interactions between the features, needs no GPU and little
tuning, which makes it a strong off-the-shelf reference.

### 7.2 Gap-fraction baseline

The label-free physics reference for ECOSENSE (`validation/plot_gap_baseline.py`, run by
`scripts/run_plot_gap_baseline.py`; options and outputs in docs/WORKFLOW.md §13.7). It needs no
training and gives one LAI per reference position and acquisition date, without a profile, from a
single inversion over a circular plot. It follows Zeng et al. (2026, *Remote Sensing of Environment*
344, 115512, Eqs. 1–2) for the gap fraction and Chen (1996, *Agricultural and Forest Meteorology* 80,
135) for the correction to LAI. Per position and date (constants in `baselines.plot_gap` of
`configs/ecosense.yaml`):

1. **Plot.** All returns of the cube within `plot_radius_m` (10.9 m, the crown-buffer radius of
   docs/WORKFLOW.md §13.5) of the position.
2. **Height above ground.** z minus the DTM elevation beneath each return (nearest neighbor).
   Returns more than `max_height_m` (50 m) above ground and returns without a DTM value are dropped.
3. **Gap fraction.** Gap = N(z_agl < `ground_threshold_m`) / N, counted over returns, with
   `ground_threshold_m` = 1.8 m.
4. **Effective PAI.** PAI_eff = −ln(max(Gap, `min_gap_fraction`)) / k with k = G / cos θ. G = 0.5
   (spherical leaf-angle distribution). θ is the mean absolute `scan_angle_rank` of the returns in
   the plot (`use_measured_scan_angle: true`; `fallback_scan_zenith_deg` 21° when the field is
   missing).
5. **LAI.** PAI = PAI_eff / Ω with the clumping index Ω = `omega` (0.85), and LAI = (1 − α) · PAI with
   the woody-to-total area ratio α = `alpha` (0.35).

The missed-gap correction of Zeng et al. (2026, Eqs. 3–15) and a needle-to-shoot correction are not
applied.

- One bulk inversion per plot. A layer-by-layer (MacArthur–Horn) inversion counts a pulse that is
  intercepted in one layer again in the layers below, which discrete-return data do not support,
  and its sum telescopes to the bulk value anyway.
- The baseline reads the clipped cubes, not the packed samples: the context windows of the samples
  overlap, the footprints quantize the disk into squares, and `min_points_per_sample` drops the
  sparse footprints that carry the most sky.
- Only the factor (1 − α) / Ω = 0.765 is identifiable from the data; Ω and α are provisional values
  chosen a priori. G, Ω and α scale every value by the same factor, so they change the uncalibrated
  metrics only; the linear calibration of §8.2 absorbs them, and R²(fit), MAE(fit) and RMSE(fit) do
  not depend on them.

### 7.3 Footprint-level gap-fraction inversion

`models/baselines.py :: BeerLambertBaseline` (`--baseline beer_lambert` of
`dl-lidar-lai-ecosense-evaluate`) inverts each footprint bin by bin from the canopy top down: for
each 2 m height bin of the 2 × 2 m footprint, the gap fraction is the share of the returns entering
the bin from above that pass through it, and the bin's LAI is −ln(gap fraction) / k, with
k = `G_theta_over_cos_theta` (1.0, horizontal leaves viewed at nadir). The lowest occupied bin is the
ground reference and carries no LAI, so the profile sums to −ln(N_ground / N) / k, the bulk value of
the footprint. `clumping_factor` Ω (1.0) divides the result; with 1.0 the estimate is an effective
LAI. The inversion needs the ground returns and therefore runs on the samples before the ground cut;
it builds them first when they are missing. It is the physics reference for evaluations that work
per footprint.

## 8. Evaluation

### 8.1 Metrics

All evaluators use one set of definitions (`training/metrics.py :: regression_summary` for synthetic
data and the training history, `validation/eval.py :: _metrics` for real data). For predictions ŷ
and references y over n pairs, with non-finite pairs dropped:

| Key | Definition | Notation |
|---|---|---|
| `n` | number of pairs | |
| `mae` | mean(\|ŷ − y\|) | MAE(1:1) |
| `rmse` | sqrt(mean((ŷ − y)²)) | RMSE(1:1) |
| `bias` | mean(ŷ − y) | |
| `r2` | 1 − Σ(y − ŷ)² / Σ(y − ȳ)², the agreement with the 1:1 line (Nash–Sutcliffe efficiency); penalizes offset and scale errors and can be negative | R²(1:1) |
| `pearson_r` | Pearson correlation of ŷ and y | |
| `fit_slope`, `fit_intercept` | OLS fit ŷ ≈ a · y + b | |
| `fit_r2` | R² of that fit, equal to `pearson_r`²; unchanged by any linear calibration | R²(fit) |
| `cal_slope`, `cal_intercept` | OLS fit y ≈ c · ŷ + d, the calibration of §8.2 | |
| `mae_fit`, `rmse_fit` | MAE and RMSE of c · ŷ + d against y | MAE(fit), RMSE(fit) |

The summary tables under `runs/summary/` name the two R² columns `R2_1to1` and `R2_fit`. Profile
metrics pool all bins of all samples (`profile_overall`) or are computed per bin
(`profile_per_bin`: MAE, RMSE, R², bias).

### 8.2 Calibration

A linear calibration maps predictions onto the reference with two parameters, ŷ_cal = c · ŷ + d,
fitted by ordinary least squares of y on ŷ. Every method gets the same calibration, the gap-fraction
baseline included, so constant factors such as the baseline's Ω and α are absorbed alike. The
calibration is fitted and scored on the same pairs (in-sample), separately for every method, reference and
set of reference positions: MAE(fit) and RMSE(fit) describe the
agreement after the best linear rescaling of a method and are an optimistic bound for a calibration
transferred to new data. Because the fit minimizes the squared error and the identity is one of the
candidate maps, RMSE(fit) ≤ RMSE always holds, while MAE(fit) can exceed MAE when the errors are
skewed. R²(fit) needs no calibrated counterpart, because a linear map does not change it.

Calibrated scores measure agreement after rescaling, uncalibrated scores agreement on the 1:1 line;
every result states which one it is, and the two are not compared with each other. No real-data
reference enters training; the calibration is the only adjustment to real data.

### 8.3 Synthetic test evaluation

`dl-lidar-lai-evaluate` scores a checkpoint and `dl-lidar-lai-baselines` the Random Forest on the
test list of the subset; both write the same outputs to `runs/<exp>/eval/` (Random Forest:
`runs/<exp>/random_forest/eval/`).

- The test list holds every stored variant of the test-stand footprints: the original, five thinned
  and three rotated copies (no z-shift copies). Each footprint therefore enters the synthetic scores
  nine times. The originals can be selected from the predictions by their `sample_id`
  (docs/WORKFLOW.md §11.3).
- Besides the pooled metrics, the evaluation reports metrics per height bin, per range of true total
  LAI and per stand, with a linear fit of prediction on truth for each stand, and draws the matching
  plots (files: docs/WORKFLOW.md §11.3). An overall MAE can hide a model that is biased in opposite
  directions in different stands, which the per-stand calibration shows, or whose error concentrates
  in one height range, which the per-bin metrics show.
- Model selection never uses the test list: `best.pt` is the epoch with the lowest validation
  total-LAI MAE (§10.3).

Training-history and sample QC plots: docs/WORKFLOW.md §12.

## 9. Transfer to real data

### 9.1 Assumptions

The models are trained on synthetic data only and applied to real acquisitions without fine-tuning.
The transfer rests on these assumptions, each a potential source of error:

- The virtual scans emulate the sensor and flight pattern of the UAV acquisitions. They contain no
  atmospheric noise, no multiple-time-around artifacts, no GNSS or IMU drift and no terrain.
- The synthetic tree models represent the structure of the real stands closely enough. Species and
  heights outside the synthetic library (canopy tops up to 31 m, extended by the z-shift of §3.4) are
  outside what the models have seen.
- The real point clouds are brought into the synthetic sample frame (§9.2), and their sample
  geometry and return channels match the training configuration of the model.
- The position coordinates are horizontal trap centers, and the field references describe the canopy
  above the trap. The models are averaged over the 109 footprints touching the 10.9 m disk (436 m²),
  the gap-fraction baseline over the disk itself (373 m²).
- The DTM and the LAS share the vertical datum; no offset is applied.
- A sample keeps the terrain shape inside its 6 × 6 m window. The synthetic training samples stand on
  flat ground, so residual relief inside a window is a difference between the domains.
- The references change linearly between two campaigns; outside a position's campaigns no reference
  is assumed.
- The calibrated metrics are fitted in-sample (§8.2) and describe the agreement after an ideal linear
  calibration, not the performance of a calibration transferred to new positions.

### 9.2 Real-data samples

- Geometry: the real-data sample builder uses the synthetic sample geometry (6 m context, 2 × 2 m
  footprints, 2 m stride, 50 m column, 2 m bins, at least 100 points; `samples` block of
  `configs/ecosense.yaml`).
- Height frame and ground cut: synthetic heights are heights above a flat ground. On the sloped
  ECOSENSE terrain each sample gets its own vertical origin, the lowest DTM elevation inside its
  context window (`samples.ground_reference: dtm`), and the ground cut follows the terrain: returns
  less than 1 m above the DTM are removed (`ground_cut.cut_floor_m: 1.0`, evaluated per 1 m cell),
  the counterpart of the synthetic 1 m cutoff. Details: docs/WORKFLOW.md §13.2, §13.3.
- Models: each checkpoint is rebuilt from the configuration archived with its run
  (`config_resolved.yaml`), so architecture, inputs and LAI cap match training. The Random Forest is
  loaded from its `model.joblib`.
- Aggregation: the ECOSENSE references describe a plot around a reference position, not a footprint.
  The prediction for a position and date is the mean over all footprints whose square touches a disk
  around the position (`eval.buffer_radius_m`, 10.9 m in `configs/ecosense.yaml`); if a touched
  footprint lacks its full context, the run stops.

### 9.3 Validation targets

The target is the absolute total LAI per reference position and date of the ECOSENSE forest against
the field references LT-LAI, DHP-LAI and HDHP-LAI (docs/DATA.md §9), reported uncalibrated and
calibrated (§8.2). The field references integrate over the canopy, so the vertical profile is validated
on synthetic stands alone. Commands and outputs: docs/WORKFLOW.md §13.

## 10. Implementation choices

Constraints that the code enforces:

| Constraint | Enforced by | Section |
|---|---|---|
| `ground_filter.z_min` is a positive integer | `zmin_filter`, `dl-lidar-lai-filter-ground` (`ValueError`) | §3.2 |
| Sample sizes are positive integers; context minus footprint is even; `max_height_m` is divisible by `prediction_size_z` | `SampleSpec` | §3.3 |
| A z-shift moves points and label by whole bins | `preprocessing/zshift.py` | §3.4 |
| Unknown `column_cap` keys are rejected | `column_cap_from_cfg` | §6.4 |
| No compiled extensions | | §10.1 |
| Multi-GPU training through DDP only, no `nn.DataParallel` | `training/train.py` | §10.2 |

### 10.1 Pure-PyTorch point operations

Farthest-point sampling, ball query and grouping are implemented in PyTorch (`models/pointnet2.py`)
and shared by PointNet++, KPConv and PointNeXt-S. There is no dependency on `torch_cluster`,
`pytorch3d`, `torch_geometric`, MinkowskiEngine or compiled CUDA operators, so the environment
installs from conda and pip alone, without a CUDA build step. The ball query processes the query
points in chunks (`BALL_QUERY_CHUNK` = 1024), which bounds the (B, chunk, N) distance matrix.
Neighbors are taken in order of distance; a query with fewer than `nsample` neighbors inside its
radius repeats its nearest one, as in the original PointNet++. Padded points are excluded from
sampling and grouping.

### 10.2 Multi-GPU training

Multi-GPU training uses DistributedDataParallel (`torch.distributed`), one process per GPU,
launched with `torchrun`; `nn.DataParallel` is not supported. DDP keeps one model replica per
process and synchronizes gradients, which scales to several GPUs without the single-process
bottleneck of `DataParallel`. Launch, GPU selection and the per-rank settings are in
docs/WORKFLOW.md §8.3. Two consequences for the design:

- Validation is computed on the full validation set: each rank scores its shard, and the gathered
  predictions, without the sampler's padding, give the metrics on every rank. Model selection
  (§10.3) therefore does not depend on the number of GPUs.
- The weighted training sampler is not available, and DDP runs sample uniformly (§5).

### 10.3 Training loop and checkpoints

- Optimization: AdamW, a cosine learning-rate schedule after a linear warm-up, gradient-norm
  clipping, and bf16 mixed precision (`train.amp_dtype`; `fp16` adds a gradient scaler).
- EMA: with `train.ema.enabled`, an exponential moving average of the weights (`decay` 0.999) is
  validated and saved as the model of `best.pt`; it smooths the validation curve and the selected
  checkpoint.
- Model selection: `best.pt` holds the epoch with the lowest validation total-LAI MAE. `last.pt` is
  written after every epoch and resumes a run (docs/WORKFLOW.md §8.4). Both checkpoints are loaded
  with `torch.load(..., weights_only=True)`; the run bundle is listed in docs/WORKFLOW.md §8.5.
- Write order: after each epoch rank 0 writes `best.pt` (when the epoch improves), then `last.pt`,
  then `history.json`, each to a temporary file that is renamed into place. A stopped trainer
  therefore leaves complete files, and `best.pt` is never behind the epoch that `last.pt` records as
  done. A stop between the two checkpoints leaves a `last.pt` whose best epoch is older than the one
  `best.pt` holds, so a resume takes the best epoch from `best.pt`. `history.json` comes last because
  both checkpoints carry the history up to their epoch, which a resume continues.

### 10.4 Sample storage

Every stage reads and writes one NPZ file per sample. For training, each split of a subset can be
packed into one Zarr store (`data.storage: zarr`; built by `dl-lidar-lai-subset build --pack` or
`dl-lidar-lai-pack-zarr`): the points in a CSR layout (one point array and per-sample offsets), the
per-sample fields as chunked arrays, Blosc compression (zstd, level 3, byte shuffle). One store per
split gives near-constant random access with a few files, works with any shuffling and with
`DistributedSampler`, and needs no shard scheduler. Sharded formats such as WebDataset read shards
sequentially and shuffle within a buffer, which conflicts with per-sample random access over lists
defined by stands. Each store's `store_info.json` records the hash of its list, which the trainer
checks (docs/DATA.md §7).

### 10.5 CPU budget and resumable stages

- `TOTAL_CPU_BUDGET` = 40 (`cli/_pool.py`) caps the worker processes of the per-stand stages
  (voxelization, sample generation, augmentation, packing). Workers are spawned, not forked, and
  each limits the thread pools of OpenMP, OpenBLAS, MKL, NumExpr, BLIS, vecLib and Blosc to one
  thread (`OMP_NUM_THREADS` and the related variables). Voxelization is further limited by
  `voxelize.max_workers` (8), because one stand can need several gigabytes of RAM.
- The stage, training and evaluation CLIs accept `--cpu-limit` (thread cap of the parent process)
  and `--log-dir` (`<command> --help` lists the flags of each).
- Stages are resumable: complete outputs are detected and skipped. Existing data files are never
  rewritten (docs/DATA.md §4).
