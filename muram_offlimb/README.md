# muram_offlimb: GNN populations for the off-limb Ca II K modelling

Ivan Milić's off-limb modelling of Ca II K ([arXiv:2609.38575](https://arxiv.org/abs/2609.38575), code in
[offlimb_3D_modeling](https://github.com/ivanzmilic/offlimb_3D_modeling)) works in six steps: (1) the Ca II level
populations of a MURaM cube, so far with Lightweaver column by column (1.5D); (2) the cube with its populations;
(3) the cube extended along one axis; (4) curved rays with their opacity and emissivity; (5) the intensity; (6) the paper.
The scripts of this folder replace steps 1 and 2 with the 3D GNN. Steps 3 to 5 stay in Ivan's repository and read the
file written here.

## Scripts

| Script | From | What it does |
| --- | --- | --- |
| `offlimb_inference.py` | `muram_comparison/muram_inference.py` | GNN populations of one snapshot of one of the three MURaM runs, on the levels of the vertical grid of the network |
| `offlimb_pack.py` | new | Those populations on the native MURaM levels, in the layout of Ivan's 1.5D files (the input of his `extend_cube.py` and `extend_cube_parallel.py`) |
| `offlimb_compare.py` | `muram_comparison/compare_populations.py` | GNN against the 1.5D Lightweaver populations of the paper (`en` and `ssd`) |

They import `graphnet.py`, `Dataset.py`, `normalization.py`, `vertical_grids.py` and `muram_comparison/muram.py` as they
are. `muram_comparison/` is a different study (the generalization of the network, against SNAPI 1.5D populations) and
is not changed.

### What changed with respect to the original scripts

* **Simulation and snapshot are arguments.** `en` = enhanced network (`/dat/milic/MURaM_enhanced_network`, snapshot
  499000), `ssd` = small-scale dynamo (`/dat/milic/MURaM_SSD_che`, 399000), both 1024 x 1024 x 800 at 23.4 x 23.4 x 20 km;
  `series` = the time series (`/dat/milic/MURAM_SSD_ch_co_25x25x25Mm/3D`, 768^3 at 32 km, a snapshot every 50 iterations
  = 2 s). The pixel size, the stride and the units come from the MURaM header as before (stride 10 = 234 km hops for
  `en` and `ssd`, 7 = 224 km for the series).
* **Vertical grid `dense:125:10`.** `dense:125` and `dense:60` keep only 7 levels above 4.5 Mm, because the training
  atmosphere (Bifrost) has no Ca II there. These MURaM runs do: 26 to 59 % of their columns are cooler than 20 000 K at
  4 Mm and 3 to 26 % at 6 Mm (Bifrost: 2 % and 0 %), and that plasma is what emits off the limb. The third field of the
  grid name is the height in Mm up to which the grid stays dense (a new optional field of `vertical_grids.fixed_grid`,
  the only change outside this folder): 125 km steps from -0.575 to 10 Mm, then 7 levels up to 12.5 Mm, 93 levels.
  Below 3.5 Mm the levels are those of `dense:125` and the predictions agree with it to the fourth decimal.
* **One tau500 = 1 level for the whole time series** (that of snapshot 000250; it moves by 14 km in the 30 min), so that
  every snapshot is sampled at the same native heights.
* **One output folder per simulation and snapshot**, next to the checkpoint:
  `offlimb_<simulation>_<snapshot>_stride<s>_<grid>_<crop>/`, with the six populations on the grid in float32
  (`muram_predictions_stride_<s>_full.npy`, cm^-3, axes z, y, x, level) and `muram_grid.npz`.
* **Native levels for Ivan** (`offlimb_pack.py`): the fractions of the six levels are interpolated linearly in log10
  from the grid to the native heights, renormalized and multiplied by the total Ca of the native level
  (9.65e14 x rho [kg m^-3] cm^-3). The native levels outside the height range of the network (-0.575 to 12.5 Mm above
  tau500 = 1: the four lowest levels of the `en` and `ssd` files) get the LTE populations of MURaM's T and n_e.

## How to run

From the repository folder, in the `gph` environment, on a free GPU.

```bash
CK=checkpoints/v3_lte_seed777/best.pth

# 1. populations of a whole snapshot: 14 ms per column on one H100, 4.1 h for en or ssd, 2.4 h for a snapshot of the
#    series (about 430 GPU hours for the 180 snapshots)
#    python muram_offlimb/offlimb_inference.py <checkpoint> <en|ssd|series> [snapshot] [stride|auto] [full | y0,y1,x0,x1] [device] [grid]
CUDA_VISIBLE_DEVICES=0 python muram_offlimb/offlimb_inference.py $CK en 499000 auto full cuda
CUDA_VISIBLE_DEVICES=1 python muram_offlimb/offlimb_inference.py $CK ssd 399000 auto full cuda

# the time series, every 5th snapshot (000250, 000500, ... 045000: 180 snapshots), here every third of them on one GPU
for s in $(seq 250 750 45000); do CUDA_VISIBLE_DEVICES=0 python muram_offlimb/offlimb_inference.py $CK series $s auto full cuda; done

# 2. the file for extend_cube*.py:   python muram_offlimb/offlimb_pack.py <run folder> <z0> <z1> [levels]
python muram_offlimb/offlimb_pack.py checkpoints/v3_lte_seed777/offlimb_en_499000_stride10_dense_125_10_full 15 515
python muram_offlimb/offlimb_pack.py checkpoints/v3_lte_seed777/offlimb_series_000250_stride7_dense_125_10_full 186 554

# 3. against the 1.5D Lightweaver populations (en and ssd)
python muram_offlimb/offlimb_compare.py checkpoints/v3_lte_seed777/offlimb_en_499000_stride10_dense_125_10_full
```

A crop (`384,640,384,640`) runs in minutes and is enough to test the three steps.

## The file for Ivan

`gnn_pops_<simulation>_<snapshot>_z<z0>-<z1>.fits`, in the run folder:

* HDU 0: no data; the header describes the file (`ZOFFSET`, `LEVELS`, `TAU1IDX`, `LTEFILL`, `GRID`, `CHECKPT`, ...).
* HDU 1: heights of the levels above tau500 = 1 [Mm], in the order of the last axis of HDU 2.
* HDU 2: populations [m^-3], axes (x, y, level, z) as in HDU 2 of the `*_lwsynth_*.fits` files: x and y are the MURaM cube
  axes 1 and 2, and the levels run from the top down (index k = MURaM level z1 - 1 - k).

`extend_cube_parallel.py <muram folder> <snapshot> <this file> <z0> <output.h5>` reads it in place of the 1.5D file.
By default only the two levels of Ca II K are written, 4s and 4p3/2, in the positions 0 and 1 that `extend_cube*.py` read
as lower and upper level. With `all` the file holds the six levels in the order of the 1.5D files (4s, 3d3/2, 3d5/2,
4p1/2, 4p3/2, Ca III), where the upper level of Ca II K is index 4, not 1. The populations of the grid are kept with all
six levels, so that another choice of levels or heights does not need a new inference.

Level ranges: `15 515` for `en` and `ssd` (the 1.5D files start at level 15; 500 heights, -0.65 to 9.35 Mm);
`186 554` for the series (368 heights, -0.27 to 11.5 Mm).

## What to keep in mind

* The network was trained on one Bifrost snapshot without cool plasma above about 4 Mm. Where these MURaM runs have Ca II
  above that height the network extrapolates, and there is no 3D reference for MURaM to measure the error. The 1.5D
  populations are not such a reference: on Bifrost, 1.5D and 3D differ by 0.2 to more than 1 dex above 1 Mm.
* On the Bifrost held-out columns the populations interpolated to the native levels are within 0.105 dex (RMS, all
  levels) of the 3D reference with `dense:125:10` (`dense:125`: 0.119, `dense:60`: 0.098). Most of that error is the
  interpolation between levels 125 km apart, and most of the gain of a 60 km grid is below 1 Mm and at the transition
  region. `dense:60:10` as last argument of `offlimb_inference.py` selects a 60 km grid: 58 ms per column, 4.1 times
  the cost (17 h for `en` or `ssd`).
