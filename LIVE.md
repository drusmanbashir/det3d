# Inference migration from nnU-Net to FRAN to det3d

**FRAN segmentation uses nnU-Net's tile starts and Gaussian weights inside its existing inferer classes.** `BaseInferer.load_run()` builds `NNUNetSlidingWindowInferer` for a prepared scan or crop. MONAI's `PatchInferer` batches the tiles and calls FRAN's `window_forward()`. The splitter uses nnU-Net's tile grid and the merger accumulates Gaussian-weighted scores. FRAN owns checkpoint loading, transforms, mirror views, and output geometry. [FRAN run setup](../fran/fran/inference/base.py#L194) · [Sliding-window implementation](../fran/fran/inference/sliding_window.py)

FRAN uses `compute_steps_for_sliding_window()` with `tile_step_size = 1 - patch_overlap` and `compute_gaussian()` with nnU-Net's peak scaling. It keeps its configured tile batch size and accumulation dtype. In `safe_mode`, batches run on GPU and stitch on CPU. [Sliding-window implementation](../fran/fran/inference/sliding_window.py) · [nnU-Net helpers](../nnUNet/nnunetv2/inference/sliding_window_prediction.py#L12)

det3d selects its coordinate-aware sliding-window engine in `DetPatchInfererBase`. Its fitted Retina U-Net box-merge migration is a separate step. [Detector engine](det3d/inference/patch.py#L39)

## FRAN inference rulings

Compare one loaded checkpoint per model, with the same patch size, nominal overlap, and mirror axes. All three paths get the patch size from the trained configuration and zero-pad inputs smaller than a tile. FRAN already flips, unflips, and averages logits over the same mirror combinations as nnU-Net. FRAN can also save individual views. The upstream comparison uses revision `14f5d89d`. [FRAN tile setup](../fran/fran/inference/base.py#L211) · [FRAN mirror logic](../fran/fran/inference/helpers.py#L153) · [nnU-Net tiled inference](../nnUNet/nnunetv2/inference/predict_from_raw_data.py#L604)

### FRAN settings

| Existing setting | Resolution |
| --- | --- |
| `patch_overlap` and `mode` | Keep the `0.5` fallback overlap (nnU-Net's default step of half a tile), Gaussian weighting, and `sigma_scale=0.125`. Keep explicit overlap ahead of the saved value. `TotalSegInferer` uses a step of `0.8` for its pretrained tasks. [FRAN settings](../fran/fran/inference/base.py#L211) · [nnU-Net defaults](../nnUNet/nnunetv2/inference/predict_from_raw_data.py#L47) · [TotalSeg settings](../fran/fran/inference/totalseg.py#L83) |
| `bs` and `plan_train.infer_sw_batch_size` | An explicit `bs` wins, then the saved batch size, then the fallback of `8`. The per-scan planner can reduce this batch to fit available GPU memory. [Batch default](../fran/fran/inference/base.py#L126) · [Batch resolution](../fran/fran/inference/base.py#L221) |
| `mirror_axes` and `save_views` | Omitted axes or `()` use the original view. Explicit axes flip inside `mirror_tta_views()` from `BaseInferer.window_forward()`. With `save_views=True`, each view is stitched separately and their mean becomes the prediction. [Tile forward](../fran/fran/inference/base.py#L609) · [Mirror implementation](../fran/fran/inference/helpers.py#L165) |
| `safe_mode` | The default is `False`, with GPU stitching when it fits. In segmentation safe mode, `memory_plan()` selects CPU stitching and budgets only GPU tile memory. [Memory plan](../fran/fran/inference/base.py#L589) |

### Computational differences before the tiling migration

| Difference | Stock nnU-Net (`nnUNetPredictor`) | Stock FRAN (`BaseInferer` and cascade) | FRAN `TotalSegInferer` | My ruling |
| --- | --- | --- | --- | --- |
| Tile placement | Spreads starts across the usable axis length. A length of 110, patch of 64, and 50% overlap gives `0, 23, 46`. [Tile starts](../nnUNet/nnunetv2/inference/sliding_window_prediction.py#L37) | Uses regular strides and shifts the last tile to the edge, giving `0, 32, 46`. [Sliding-window call](../fran/fran/inference/base.py#L621) | Uses nnU-Net's placement with the adapter's own overlap setting. [Predictor settings](../fran/fran/inference/totalseg.py#L83) | |
| Gaussian weights and accumulation | A 64-voxel window peaks at index `32`. Stitches with FP16 accumulation buffers. [Gaussian](../nnUNet/nnunetv2/inference/sliding_window_prediction.py#L12) · [Buffers](../nnUNet/nnunetv2/inference/predict_from_raw_data.py#L646) | MONAI centres the Gaussian between indices `31` and `32`. Its accumulation dtype follows the input tensor. [Stitch settings](../fran/fran/inference/base.py#L237) | Uses nnU-Net's Gaussian and accumulation. [Predictor call](../fran/fran/inference/totalseg.py#L83) | |
| GPU memory handling | Attempts GPU stitching by default on CUDA and retries with CPU stitching on a GPU-path `RuntimeError`. [Fallback](../nnUNet/nnunetv2/inference/predict_from_raw_data.py#L721) | Estimates whether stitching and the tile batch fit before running. Retries CUDA out-of-memory with one tile and CPU stitching. [Memory plan](../fran/fran/inference/base.py#L587) · [Retry](../fran/fran/inference/base.py#L624) | Stitches on CPU from the start. [Predictor settings](../fran/fran/inference/totalseg.py#L83) | |
| Preprocessing and crop | Reorders axes, crops to nonzero voxels, normalizes, then resamples. Its cascade adds the previous segmentation as input channels. [Preprocessing](../nnUNet/nnunetv2/preprocessing/preprocessors/default_preprocessor.py#L81) · [Cascade input](../nnUNet/nnunetv2/inference/predict_from_raw_data.py#L536) | Source and patch paths resample then normalize with `NormaliseClipd`. The cascade crops to the localiser box. Whole-image mode resizes to the model patch. [FRAN transforms](../fran/fran/inference/base.py#L423) · [Cascade crop](../fran/fran/inference/cascade.py#L282) · [Whole-image resize](../fran/fran/inference/cascade.py#L103) | Canonicalizes and resamples to 3 or 1.5 mm, optionally splits a large multi-task scan into slabs, and then runs each task's nnU-Net preprocessing. [Adapter input](../fran/fran/inference/totalseg.py#L63) | |
| Resampling scores vs labels | Resamples logits to the pre-resampling crop grid, then converts them to labels and restores the crop and axis order. [Export](../nnUNet/nnunetv2/inference/export_prediction.py#L25) | Source mode takes `argmax` before nearest-neighbour resize. The normal cascade already inverts crop spacing on scores before `argmax`. Safe mode converts to labels early. [Source transforms](../fran/fran/inference/base.py#L437) · [Crop inversion](../fran/fran/inference/cascade.py#L164) · [Safe mode](../fran/fran/inference/base.py#L655) | Resamples logits to each task's scan or slab input grid. The adapter then combines the labels and nearest-neighbour resizes them back to the original CT. [Task prediction](../fran/fran/inference/totalseg.py#L87) · [Final resize](../fran/fran/inference/totalseg.py#L103) | |
| Component cleanup | Fits largest-component rules on validation cases, then applies them as a separate step. [Fit cleanup](../nnUNet/nnunetv2/postprocessing/remove_connected_components.py#L84) · [Apply cleanup](../nnUNet/nnunetv2/postprocessing/remove_connected_components.py#L281) | Uses optional per-organ keep-k-largest and touching-label rules from FRAN's configuration. [Cleanup transforms](../fran/fran/inference/base.py#L264) | Combines and resizes task labels directly. Its localiser route filters components when calculating the crop box. [Task labels](../fran/fran/inference/totalseg.py#L89) · [Localiser crop](../fran/fran/inference/totalseg.py#L132) | |

### Where the logic fits

- Select tile starts in `BaseInferer.load_run()` and reuse that same grid to count windows in `memory_terms()`. Keep `window_forward()` as the place that runs the model and handles mirror views. Verify the grid change with identical axis and batch settings on both sides. [Memory estimate](../fran/fran/inference/base.py#L515) · [Tile forward](../fran/fran/inference/base.py#L609)
- If adopting nnU-Net's scores-first restoration later, use `keys_postproc="Sq,Re,A,Int"` for normal source mode and configure `Re` for score interpolation in `create_postprocess_transforms()`. Check affine, shape, and small structures. Safe mode uses its existing early label conversion and nearest-neighbour label resize. The normal cascade already inverts crop spacing before `A` (argmax). [Source transforms](../fran/fran/inference/base.py#L437) · [Crop inversion](../fran/fran/inference/cascade.py#L164)

**LITS-EERIE, verified from `last.ckpt` and the live resolver.** `NVSEG-CT` localises the liver. `CascadeInferer` crops the CT and `PatchInferer` runs the `ResUNet` (`resenc`) network through FRAN’s MONAI sliding window. The checkpoint records nnU-Net augmentation and loss as training settings. The cascade never calls `TotalSegInferer` for this default route. [best_runs.yaml:46](/s/fran_storage/conf/best_runs.yaml#L46) · [cascade.py:35](../fran/fran/inference/cascade.py#L35) · [cascade.py:250](../fran/fran/inference/cascade.py#L250) · [create_network.py:81](../fran/fran/architectures/create_network.py#L81) · [base.py:621](../fran/fran/inference/base.py#L621)

## Detection plan switch (proposed)

**Propose `plans.use_nn_inference` in the detection workbook.** Save the selected plan's boolean as `configs.plan_train.use_nn_inference`. A blank cell or an older checkpoint without the field means `False`. An explicit inference override takes precedence, so LIDC-PANGS can opt in with its checkpoint intact.

| Checked workbook keys | What they select today |
| --- | --- |
| FRAN `model_params.arch`, `plans.encoder` | Model architecture. FRAN's workbook defaults to `ResUNet`. |
| FRAN `loss_params.loss_fn`, `plans.loss_fn` | Training loss. Defaults to `nnunet`. Some plans use `bicc` loss. |
| det3d `model_params.arch`, `data_params.inference_tta`, `postprocess` | Architecture, mirror count, and box filtering. The workbook defaults to `retinaunet` and TTA 0. |

None selects the inference path. The cascade and lung runner already use the same Retina U-Net network with different box merging. Use architecture to validate support for the selected path. [FRAN workbook](../fran/configurations/experiment_configs.xlsx) · [Detection workbook](../fran/configurations/experiment_configs_det.xlsx) · [Checkpoint loader](../fran/fran/inference/helpers.py#L185)

## Class responsibilities

| Class | Role |
| --- | --- |
| [FRAN `BaseInferer`](../fran/fran/inference/base.py#L133) | Selects its nnU-Net-style segmentation sliding window and runs the model callback for each tile batch. |
| [FRAN `CascadeInferer`](../fran/fran/inference/cascade.py#L182) | Runs the localiser, crops the CT, calls the patch inferer, and restores outputs to the full scan. The localiser and patch inferer take their settings from their own checkpoints. |
| [det3d `DetPatchInfererBase`](det3d/inference/patch.py#L38) | Selects the coordinate-aware detector engine. Shares detector input transforms and batching. |
| [`DetPatchRetinaUNet`](det3d/inference/patch.py#L133) | Runs Retina U-Net. With `True`, use nnDetection's box ensembler with the fitted merge parameters, including crops that fit in one tile. Fold [`NNDetInferer`](det3d/inference/patch.py#L482) into this class. |
| [`DetPatchRetinaNet`](det3d/inference/patch.py#L734) | Runs MONAI RetinaNet. Reject `True` with a clear message until there is a supported rule for this model. |
| [det3d cascade classes](det3d/inference/cascade.py#L38) | Choose RetinaNet for boxes or Retina U-Net for boxes and segmentation. The patch inferer applies the switch. |
| [`DetPatchLBD`](det3d/inference/patch.py#L776) · [`DetLBDRunner`](det3d/inference/lbd.py#L12) | Read and save preprocessed crops. Candidate for a saved-crop input mode after the shared Retina U-Net path works. |

## Order

1. **FRAN first.** Verify the nnU-Net starts and Gaussian weights, safe-mode CPU stitching, early label conversion, saved views, and output shape and affine. Keep FRAN's per-organ component cleanup. [Tile starts](../nnUNet/nnunetv2/inference/sliding_window_prediction.py#L37) · [FRAN cleanup transforms](../fran/fran/inference/base.py#L264)
2. **det3d second.** Apply the proposed detection flag inside `DetPatchRetinaUNet`. Use one unflipped view when TTA is off so nnDetection applies the ensemble parameters even on one tile. Keep the fitted merge file tied to the exact checkpoint and report the parameters actually used. Preserve the post-fit sweep and explicit opt-in for lung callers. The upstream predictor used in full-volume validation is a reuse candidate once its outputs match the cascade's geometry and view handling. [Current merge paths](det3d/inference/patch.py#L373) · [Validation predictor](det3d/inference/retinaunet_nifti.py#L124)
3. **Verify before trimming.** With `False`, reproduce existing outputs. With `True`, confirm LIDC-PANGS uses its matching whole-scan parameters on one-tile and multi-tile crops, and compare against upstream replay. Its fitted limit is 100 boxes, so check effective parameters and box coordinates, including after padding and inverse transforms. Compare the migrated lung runner on two held-out cases and explain differences from applying the previously bypassed merge. [LIDC-PANGS merge file](/s/fran_storage/checkpoints/lidc/det3d/LIDC-PANGS/checkpoints/inference_plans/epoch0047-snapshot_whole-scan.json)
