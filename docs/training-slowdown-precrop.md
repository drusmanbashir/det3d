# Training slow-down from the nnDetection-sized crop

Commit 167bb92 increased training time by about 2.6× in the original run. The patch-sized affine is implemented for the prezoom item path, and the loader replay below measures its effect.

## Main factor

The rotate/scale augmentation resamples the whole big crop, and most of that result is then thrown away.

- **Train chain** (`det3d/managers/data/main.py:476`): `Ld, Rtr, L2, E, Norm, Affine, ResizePC, ...`
- **Bigger read:** 167bb92 sized the crop that `L2` reads with nnDetection's `get_patch_size`, which leaves room for the rotation and scaling. It grew from 192×128×80 to 294×295×190, or 2.0M to 16.5M voxels (8.4x).
- **Old full-size output:** `IndependentRandAffinedBox` built its affine without an output size, so augmentation resampled all 294×295×190 voxels.
- **Discarded work:** `ResizePC` then cuts out the 192×128×80 patch, so 88% of the resampled voxels are discarded.
- **nnDetection's way:** nnDetection reads the same big region, but its spatial transform only computes the voxels of the final patch.

## Solution

`IndependentRandAffinedBox` and FRAN's `IndependentRandAffined` sample a patch-sized grid from the full prezoom crop. FRAN uses this path only for `L2` followed by the `Affine,ResizePC` pair where `prezoom_scale > 1`. Whole-image `Affine,ResizeW` chains keep the full output.

- det3d passes `patch_size` for the prezoom `Affine,ResizePC` pair when the input fits the patch on every axis. `ResizePC` remains in the chain for box/label handling and performs no crop or pad on the patch-sized output.
- FRAN's `IndependentRandAffinedBatch` uses MONAI's `AffineGrid` matrix composition and voxel coordinates. `AffineTransform` samples continuous images in batch. Nearest-neighbour labels use MONAI's item grid and `Resample` to preserve the item path's tie-breaking. This batch path uses patch-sized sampling for prezoom `Mir,Affine,ResizePC` chains.

## Must hold

- **Boxes still line up:** the box tracker warps boxes with the image's affine metadata. A box test at the new output size must show the boxes landing on the patch.
- **Same centre:** if input and patch parity differ, apply the half-voxel offset to the output grid before rotation and scale. The metadata maps the patch back to the same input coordinates as the integer `ResizePC` crop.
- **Real image at the edges:** the output grid samples the patch from inside the original prezoom crop. If that crop crosses an actual scan boundary, the loader's existing scan-boundary padding still applies.

## Measured replay

One pass over six LIDC detection cases and 20 FRAN test-project cases. Each pass reads the same fixed crops from the real HDF5 shards and applies the same seeded draws. Item paths run on CPU, and the FRAN batch path includes transfer and augmentation on an RTX 5090. Times exclude model execution.

| Path | Old → new loader time | Max / mean absolute image difference | Label voxel agreement | Max box coordinate difference |
| --- | ---: | ---: | ---: | ---: |
| det3d item, identity | | 7.20e-12 / 5.37e-16 | 100% | 0 voxels |
| det3d item, rotate and scale | 11.669 → 2.664 s | 0 / 0 | 100% | 7.63e-6 voxels |
| FRAN item, identity | | 1.82e-12 / 1.85e-19 | 100% | |
| FRAN item, rotate and scale | 4.204 → 3.448 s | 0.01636 / 4.40e-5 | 100% | |
| FRAN batch, legacy → MONAI geometry | 1.236 → 1.289 s | 3864.97 / 79.20 | 93.35% | |

The timing passes use mixed draws. Batch labels agreed with new MONAI item labels on every measured voxel for full-size and patch-size outputs, including mixed-parity sizes. The FP32 batched images differed by up to 0.00225 intensity units at full size and 0.000367 at patch size. The corresponding mean differences were at most 2.04e-5 and 1.38e-5. In the separate legacy batch comparison, agreement on voxels labelled foreground by either path was 80.36%.
