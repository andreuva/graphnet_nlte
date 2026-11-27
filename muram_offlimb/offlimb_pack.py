# offlimb_pack.py
# Packs the GNN populations of an offlimb_inference.py run for Ivan's off-limb code (offlimb_3D_modeling): the populations
# on the native MURaM levels z0 ... z1 - 1, in the layout of HDU 2 of his 1.5D Lightweaver files (*_lwsynth_*.fits),
# so that extend_cube.py / extend_cube_parallel.py read the file in their place, with z_offset = z0:
#   HDU 0: no data, the description of the file in the header
#   HDU 1: heights of the levels above tau500 = 1 [Mm], in the order of the last axis of HDU 2
#   HDU 2: populations [m^-3], (x, y, level, z): x, y = MURaM cube axes 1 and 2, and the levels from the top down
#          (index k of the last axis = MURaM level z1 - 1 - k)
#
#   python muram_offlimb/offlimb_pack.py <offlimb_inference output folder> <z0> <z1> [levels]
# z0, z1: the native MURaM levels to write (en and ssd: 15 515, the 1.5D files start at level 15; series: 186 554);
# levels: the levels of the Ca II atom to write, in this order. Default 0,4 = 4s and 4p3/2, the lower and the upper level
# of Ca II K, which extend_cube*.py read as levels 0 and 1; 'all' = the six levels in the order of the 1.5D files
# (4s, 3d3/2, 3d5/2, 4p1/2, 4p3/2, Ca III).

import numpy as np
import os
import sys
from astropy.io import fits

# Add the repository folder to path (normalization, vertical_grids) and the MURaM reader
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'muram_comparison'))
import muram as mio
from normalization import CA_TOTAL_PER_RHO, lte_log_fractions
from vertical_grids import to_levels

results_dir = sys.argv[1]
z0, z1 = int(sys.argv[2]), int(sys.argv[3])
levels = sys.argv[4] if len(sys.argv) > 4 else '0,4'
levels = list(range(6)) if levels == 'all' else [int(l) for l in levels.split(',')]
level_names = ['4s', '3d3/2', '3d5/2', '4p1/2', '4p3/2', 'CaIII']

# The run: its grid (heights above MURaM's tau500 = 1 [Mm]), the heights of all the MURaM levels, the MURaM column
# (y, x) of the first predicted column and the snapshot
muram_grid = np.load(os.path.join(results_dir, 'muram_grid.npz'))
zz_grid_muram = muram_grid['z']
muram_z_grid = muram_grid['z_native']
oy, ox = muram_grid['origin']
simulation, snap_number = str(muram_grid['simulation']), int(muram_grid['snapshot'])

# GNN populations [cm^-3] (z, y, x, level) on the levels of the grid
pred_path = os.path.join(results_dir, f"muram_predictions_stride_{int(muram_grid['stride'])}_full.npy")
pred = np.load(pred_path, mmap_mode='r')
ny_p, nx_p = pred.shape[1:3]

# The native levels asked for and the ones inside the height range of the network (the range of the training atmosphere)
heights = muram_z_grid[z0:z1]
inside = (heights >= zz_grid_muram[0]) & (heights <= zz_grid_muram[-1])
print(f"{simulation} {snap_number}: MURaM levels {z0} to {z1 - 1}, {heights[0]:.3f} to {heights[-1]:.3f} Mm above tau500 = 1; "
      f"{inside.sum()} inside the range of the network ({zz_grid_muram[0]:.3f} to {zz_grid_muram[-1]:.3f} Mm), {(~inside).sum()} filled with LTE")

cube = mio.MuramSnap(str(muram_grid['pathsource']), snap_number)

def native(q, k0, k1):          # the MURaM levels k0 ... k1 - 1 of the predicted columns, read in the order of the file (y, x, z) -> (z, y, x)
    return np.asarray(q.transpose(2, 1, 0)[oy:oy + ny_p, ox:ox + nx_p, k0:k1], dtype=np.float64).transpose(2, 0, 1)

# Inside the range of the network: the fractions of the six levels on the grid, interpolated linearly in log10 to the
# native heights and renormalized (as Dataset.py does with the targets). On the Bifrost held-out columns this is 5 %
# closer to the native populations than interpolating log10 of the populations (0.113 against 0.119 dex on dense:125),
# and the total Ca of every native level is exact
print("   Interpolating the fractions of the six levels to the native levels...")
pred_total = pred.sum(-1)
fractions = np.empty((inside.sum(), ny_p, nx_p, 6), dtype=np.float32)
for lvl in range(6):
    fractions[..., lvl] = to_levels(np.clip(pred[..., lvl] / pred_total, 1e-30, None), zz_grid_muram, heights[inside], log=True)
fractions /= fractions.sum(-1, keepdims=True)

# Total Ca of the native levels: CA_TOTAL_PER_RHO [cm^-3 per kg m^-3] times MURaM's rho [g cm^-3 -> kg m^-3]
print("   Reading rho of the native levels...")
totals = CA_TOTAL_PER_RHO * native(cube.rho, z0, z1) * 1e3

pops = np.empty((z1 - z0, ny_p, nx_p, len(levels)), dtype=np.float32)       # cm^-3
pops[inside] = fractions[..., levels] * totals[inside][..., np.newaxis]

# Outside it (the levels of en and ssd below -0.575 Mm, any level above 12.5 Mm): the LTE (Saha-Boltzmann) fractions of
# MURaM's T and n_e, as the LTE baseline of compare_populations.py. Below the photosphere the non-LTE populations are
# the LTE ones; in the corona above 12.5 Mm there is no Ca II
if not inside.all():
    print("   Reading T and n_e of the levels outside the range of the network for the LTE populations...")
    k_out = np.flatnonzero(~inside)                            # counted from z0
    temp = native(cube.Temp, z0 + k_out[0], z0 + k_out[-1] + 1)[k_out - k_out[0]]              # K
    n_e = native(cube.ne, z0 + k_out[0], z0 + k_out[-1] + 1)[k_out - k_out[0]] * 1e6           # cm^-3 -> m^-3
    lte = 10.0 ** lte_log_fractions(temp[..., np.newaxis], n_e[..., np.newaxis])       # (z, y, x, 6)
    pops[~inside] = lte[..., levels] * totals[~inside][..., np.newaxis]

# Ivan's layout: (x, y, level, z) in m^-3 with the levels from the top down (contiguous: astropy writes a view slowly)
pops_out = np.ascontiguousarray((pops * 1e6).transpose(2, 1, 3, 0)[..., ::-1])

header = fits.Header()
header['SIMUL'] = (simulation, 'MURaM run (offlimb_inference.py)')
header['SNAPSHOT'] = (snap_number, 'MURaM iteration')
header['ZOFFSET'] = (z0, 'MURaM level of the lowest level (z_offset)')
header['NZ'] = (z1 - z0, 'levels, stored from the top down')
header['TAU1IDX'] = (float(-muram_z_grid[0] / (muram_z_grid[1] - muram_z_grid[0])), 'fractional MURaM level of tau500 = 1')
header['LEVELS'] = (','.join(level_names[l] for l in levels), 'Ca II levels of axis 3 of HDU 2')
header['BUNIT'] = ('m^-3', 'populations of HDU 2; HDU 1: heights [Mm]')
header['X0'] = (int(ox), 'MURaM cube axis 1 of the first column')
header['Y0'] = (int(oy), 'MURaM cube axis 2 of the first column')
header['LTEFILL'] = (int((~inside).sum()), 'levels outside the GNN range, filled with LTE')
header['GRID'] = (str(muram_grid['grid']), 'vertical grid of the GNN')
header['STRIDE'] = (int(muram_grid['stride']), 'hops of the GNN stencil [px]')
header['CHECKPT'] = (str(muram_grid['checkpoint']), 'GNN checkpoint')

save_path = os.path.join(results_dir, f"gnn_pops_{simulation}_{snap_number:06d}_z{z0}-{z1}.fits")
print(f"   Writing {pops_out.shape} populations to {save_path}...")
fits.HDUList([fits.PrimaryHDU(header=header), fits.ImageHDU(heights[::-1]), fits.ImageHDU(pops_out)]).writeto(save_path, overwrite=True)
print(f"Saved the populations of levels {header['LEVELS']} [m^-3] to {save_path}")
