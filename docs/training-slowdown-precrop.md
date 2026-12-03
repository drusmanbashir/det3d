# Training slow-down from the nnDetection-sized crop

Commit 167bb92 (2026-12-03) made training about 2.6x slower, as measured in the session that made the change. This brief comes from reading the code; nothing here was re-timed.

## Main factor

The rotate/scale augmentation resamples the whole big crop, and most of that result is then thrown away.

- **Train chain** (`det3d/managers/data/main.py:476`): `Ld, Rtr, L2, E, Norm, Affine, ResizePC, ...`
- **Bigger read:** 167bb92 sized the crop that `L2` reads with nnDetection's `get_patch_size`, which leaves room for the rotation and scaling. It grew from 192×128×80 to 294×295×190, or 2.0M to 16.5M voxels (8.4x).
- **Full-size output:** `RandAffineBoxSyncd` (`det3d/transforms/gpu_det.py:85`) builds its affine without an output size, so it resamples all 294×295×190 voxels.
- **Discarded work:** `ResizePC` then cuts out the 192×128×80 patch, so 88% of the resampled voxels are discarded.
- **nnDetection's way:** nnDetection reads the same big region, but its spatial transform only computes the voxels of the final patch.

## Solution

Make the affine output only the patch: pass `spatial_size=patch_size` through to MONAI's `RandAffined`. That is how nnDetection does it.

- **fran:** `IndependentRandAffined` (`fran/transforms/spatialtransforms.py:634`) gains a `spatial_size` argument and passes it to `super().__init__`.
- **det3d:** `RandAffineBoxSyncd` passes `patch_size`, which comes from `create_transforms` in `det3d/managers/data/main.py`.
- **Result:** the affine samples only the 2.0M patch voxels out of the big crop. `ResizePC` has nothing left to do, and the resampling cost drops back to what it was before 167bb92. The larger, correct crop stays.
- **Unchanged:** reading the bigger crop from disk still costs extra. nnDetection pays that too.

## Must hold

- **Boxes still line up:** the box tracker warps boxes with the image's affine metadata. A box test at the new output size must show the boxes landing on the patch.
- **Same centre:** MONAI centres its output grid, and `ResizePC` cut from the centre too. Draws that skip rotation and scaling then still produce the same centred cut.
- **Speed check:** time the data loader alone before and after the change, over one epoch's worth of samples.
