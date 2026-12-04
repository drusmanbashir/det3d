# Lung consolidations and large masses: public data, size ranges, detector fit

2026-12-03. Companion to [lung_lesion_sota_2026.md](lung_lesion_sota_2026.md) (2026-11-13), which covers nodule-scale recipe, sampling and the lung metrics; not repeated here.

Status key: **Verified** = read in the source text (fetched). **Snippet** = seen only in a search result summary, not opened. **Blocked** = page would not load. **Inference** = my reasoning, not a source claim.

## Summary

- LIDC-IDRI asked readers to outline nodules with greatest in-plane dimension 3-30 mm. Its scan selection capped nodules below 30 mm. No source found says LIDC outlined masses > 30 mm.
- No public set found with voxel-level, per-class consolidation labels at scale. COVID-19-20 has 3D masks but merges consolidation with GGO. LongCIU separates them but has 9 patients, 2D.
- No public lung-tumour set found with stated size distributions. NSCLC-Radiomics and MSD Lung are the largest open voxel-level tumour sets, and their size statistics were not found.
- No paper found that trains a separate nodule detector and large-mass segmenter for lung CT and compares them to a single model. The closest evidence is the nnDetection/MELA low-resolution pass for large objects.
- nnDetection's own text gives no per-size results and only a vague trigger for its low-resolution model.

---

## a) Public CT datasets with consolidation labels

| Dataset | URL | CTs | Labels | Consolidation separate from GGO? | Access / licence | Status |
|---|---|---|---|---|---|---|
| COVID-19-20 challenge, training set (199 + 50 validation, plus 23 unseen test) | [paper, PMC9444848](https://pmc.ncbi.nlm.nih.gov/articles/PMC9444848) | 295 images from two sources (paper) | 3D voxel masks, one abnormal class | No. Lesions listed as consolidation, GGO, septal thickening, crazy paving, bronchiectasis, all one label | Challenge data via grand-challenge; a Hugging Face mirror says images CC BY 4.0 (Snippet, not checked on the challenge page) | Verified (paper). Paper's text gives "test set had 23 images from each source" and "Dataset 2 contributed 23 images", which conflict; I did not resolve it |
| COVID-19 CT Lung and Infection Segmentation (Zenodo, Ma et al.) | [zenodo.org/records/3757476](https://zenodo.org/records/3757476) | 20 | Left lung, right lung, infection masks (ZIP) | No | CC BY 4.0, direct download, no registration seen | Verified |
| LongCIU (Long COVID Iowa-UNICAMP) | [Iowa Research Online DOI 10.25820/data.007301](https://doi.org/10.25820/data.007301); code [MICLab-Unicamp/LongCIU](https://github.com/MICLab-Unicamp/LongCIU) | 9 scans, 90 axial slices (2D) | 2D masks per rater (3) + STAPLE consensus, 360 masks | **Yes**: label 1 GGO, label 2 consolidation | Article CC BY 4.0; dataset licence not stated in text | Verified (article fetched via PMC) |
| MosMedData (COVID-19 CT, 1,110 scans) | [mosmed.ai/datasets/covid19_1110](https://mosmed.ai/datasets/covid19_1110); paper [arXiv 2005.06465](https://arxiv.org/pdf/2005.06465) | 1,110 total; only a small subset annotated | Binary pixel masks for GGO and consolidation (subset) | Stated as "ground-glass opacifications and consolidations"; whether separate mask files per class not confirmed | CC BY-NC-ND 3.0 (Snippet from arXiv search summary). NoDerivs limits derived consolidated sets | Snippet |
| COVID-19 CT segmentation set, Italian radiology society (three labels: GGO, consolidation, effusion) | not located on Zenodo | 9 volumes, 829 slices (Dataset 2); 100 2D slices (Dataset 1) (Snippet) | 3-class per-slice | Yes, per description | Unknown | Snippet; not found on an open host. Not usable without a source check |

Notes:
- The earlier survey covers no consolidation sets, so no repeat is needed.
- All consolidation sets here are 2020-2023 and small. The LongCIU paper reports "strong disagreements among raters in the delineation of consolidations" and a consolidation Dice of 0.42 vs consensus for a model (Verified, PMC11889079).

---

## b) Public CT datasets with large lung tumours or masses

| Dataset | URL | CTs / patients | Labels | Size range stated | Access / licence | Status |
|---|---|---|---|---|---|---|
| NSCLC-Radiomics (Lung1) | [TCIA wiki](https://wiki.cancerimagingarchive.net/x/PIgvB) | 422 patients; segmentations for 318 (Snippet) | GTV-1 DICOM RTSTRUCT/SEG (Snippet) | Not found | CC BY-NC 3.0 (Snippet; matches existing survey). Open TCIA download | Blocked on TCIA collection page; Snippet only |
| NSCLC-Radiogenomics | [TCIA](https://wiki.cancerimagingarchive.net/x/jIfuBw) | 211 participants; CT, PT, SEG (Snippet) | Segmentations, AIM, clinical CSV; 97.6 GB | Not found | Licence not confirmed in snippet (existing survey: CC BY 3.0) | Snippet |
| MSD Task06 Lung (NSCLC) | [registry.opendata.aws/msd](https://registry.opendata.aws/msd/) | 63 CT (Snippet) | Single tumour label | Not found | CC-BY-SA 4.0 per AWS registry (secondary). Open | Snippet |
| LOTUS benchmark (NSCLC-Radiomics amended) | [arXiv 2201.00458](https://arxiv.org/pdf/2201.00458) | 300 patients: 260 train, 40 val (Snippet) | GTV, CTV, PTV; lungs | Not stated | Derived from NSCLC-Radiomics; licence follows parent | Snippet |
| Lung-PET-CT-Dx | [TCIA wiki](https://wiki.cancerimagingarchive.net/x/WIkvB); [Zenodo 16989820](https://zenodo.org/records/16989820) | 355-363 participants (sources conflict) | **Bounding boxes**, PASCAL VOC XML; harmonised DICOM SR on Zenodo. Not voxel masks | Not stated | CC BY 4.0 (TCIA general policy, Snippet) | Snippet. Not a voxel-level tumour set |
| LNDb | [Zenodo 6613713](https://zenodo.org/record/6613713); [arXiv 1911.08434](https://arxiv.org/pdf/1911.08434v3.pdf) | 294 CT (CHUSJ, Porto, 2016-2018) | Nodules >= 3 mm segmented | Nodule-scale only; no large masses stated | Zenodo record v2 says CC BY-NC-ND; later versions changed licence (Snippet). Check current page | Snippet. Not a mass set |
| LIDC-IDRI (for reference) | see section d | 1,010 patients | Nodule outlines | 3-30 mm, see below | Open | Verified (protocol) |
| DeepLesion | [PMC6052252](https://pmc.ncbi.nlm.nih.gov/articles/PMC6052252) | 32,735 lesions, 32,120 slices, 10,594 studies, 4,427 patients (Snippet) | RECIST bookmarks, all body regions | Lung masses are a subset; size distribution not extracted | Licence and access not checked | Snippet |

Other evidence on large lung tumours (not datasets):
- A 2025 Radiology study trained a 3D U-Net ensemble on 1,504 CTs and tested on 150. Coverage reports underestimated volume and poorer results on very large tumours (Snippet; [RSNA news](https://www.rsna.org/news/2025/january/ai-aids-lung-tumor-detection-on-ct); full paper blocked).
- A 2022 Nature Communications study on 1,328 thoracic CTs reports performance by tumour size, with a Dice-by-size figure. Not read: the page redirected to a login ([link](https://www.nature.com/articles/s41467-022-30841-3)).

### LIDC-IDRI size protocol (verified)

Source: Armato et al. 2011, Medical Physics, [PMC3041807](https://pmc.ncbi.nlm.nih.gov/articles/PMC3041807), Materials and Methods, "Image annotation process":
- "greatest in-plane dimension in the range 3–30 mm regardless of presumed histology"
- Radiologists were asked to "construct outlines around the nodule in each CT section in which it appeared". Smaller lesions and non-nodules received only a centre-of-mass point, "only if such a lesion was of an indeterminate nature".
- Patient image data section: scans were chosen to hold nodules with "longest dimension less than 30 mm".

Masses above 30 mm: the page does not say whether they were excluded or labelled as non-nodule. The 30 mm cap is on the selection criteria, so I infer large masses were not targeted (inference).

---

## c) Separate models vs single multi-scale vs cascade (nodule and large mass)

No paper found that trains a separate small-nodule detector and a large-mass segmenter on lung CT and compares them against one model. Searches returned:

| Work | URL | What it does | Size range / effect | Status |
|---|---|---|---|---|
| 3D multi-scale attention detector + FP reduction, LUNA16 (Sci Rep, 2022) | [s41598-022-05372-y](https://www.nature.com/articles/s41598-022-05372-y.pdf) | 3D multi-scale attention encoder-decoder with Faster R-CNN candidates; second-stage 3D CNN for FP | CPM 0.927 on LUNA16 (Snippet). Nodules only | Snippet |
| Multi-step cascaded nodule detection (2020) | [PMC7435753](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7435753/) | Cascade: lung parenchyma, candidates, true nodules | Nodule scale; no large-mass arm | Snippet |
| Joint nodule segmentation + detection, dual-head pyramid decoder (2024-2025) | [PMC12827329](https://pmc.ncbi.nlm.nih.gov/articles/PMC12827329) | One shared model, segmentation and centre heatmap | Nodules; not stated for large lesions | Snippet |
| MELA mediastinal lesions with nnDetection (2023) | [arXiv 2303.11214](https://arxiv.org/html/2303.11214v1) | Large lesions handled by low-resolution dataset (below) | Qualitative: "MELA has particularly large lesions, requiring large patch sizes" | Verified |

Multi-scale and FPN lesion detection is common (for example [Xie et al., arXiv 1807.05972](https://arxiv.org/pdf/1807.05972), a single-stage FPN nodule detector), but none of these reports results split by mass size.

---

## d) Is Retina U-Net / nnDetection suited to ~3 mm to > 5 cm lesions?

### What nnDetection says (verified, ar5iv HTML of [arXiv 2106.00817](https://ar5iv.labs.arxiv.org/html/2106.00817), section 2)
- Anchors: "Following Zlocha et al., we iteratively maximize the intersection over union (IoU) between anchors and ground-truth boxes" on the training split. "We fit three anchor sizes per axis" and "increased the number of anchors per position from one to 27."
- Small objects: anchor centres no longer need to lie inside the ground-truth box, since this "often resulted in the removal of all positive anchors for small objects."
- Patch: "Due to limited GPU memory, nnDetection uses sliding window inference with overlapping patches." No explicit patch-to-object rule given.
- Large objects: "an additional low-resolution model is triggered to account for otherwise missing context", applied to "data sets with very large objects or high resolution images". No numeric trigger is given in this text.
- Per-size results: none. The only size remark is about small aneurysms and the true-positive tolerance.
- **Conflict:** an earlier search summary claimed a 99.5th-percentile trigger. The ar5iv text does not contain one. The arXiv PDF was not readable through the tool, so this is unresolved.

### Large-object evidence (verified)
- MELA paper ([arXiv 2303.11214](https://arxiv.org/html/2303.11214v1)): "Lesion bounding boxes can only be predicted accurately when the entire lesion is visible in the image patches" (introduction). "Since many lesions exceed the patch size of the full resolution models, all of our experiments used the automatically created low resolution data set" (section 2). Patch raised from [160,128,128] to [192,192,192] for large objects (section 2.1). Pseudo masks were ellipsoids fitted to box centre and size (section 2). This is the nearest published nnDetection-family evidence for large lesions. It is qualitative, no size-stratified numbers.

### Retina U-Net (2020)
- [Jaeger et al., PMLR v116 jaeger20a](https://proceedings.mlr.press/v116/jaeger20a.html): RetinaNet fused with U-Net; segmentation supervision; tested on "lung lesions in CT and breast lesions in MRI". The abstract says the gain from segmentation supervision "grows in the limit of small data sets". Anchor sizes, FPN levels and lesion size range were not extracted (full PDF not read).

### Detection vs segmentation for large lesions
- No paper found that reports both Dice and detection F1 for ResEnc segmentation and a detector on one set, stratified by size. Searches for this returned only adjacent results:
  - A liver benchmark (CT, not lung): lesions < 100 mm³ had mean per-lesion F1 < 0.35 in venous-phase CT; global Dice exceeded per-case Dice, so large lesions dominate volume overlap ([arXiv 2605.16572](https://arxiv.org/pdf/2605.16572), Snippet).
  - COVID-19-20 challenge: metrics are Dice, NSD, volume error only. "The ranking does not provide a measurement of the algorithm on the lesion level." (Verified, [PMC9444848](https://pmc.ncbi.nlm.nih.gov/articles/PMC9444848)).
- Inference: a segmentation model with Dice around 0.7-0.8 on a 3 cm mass can still produce one detection per mass, so comparing segmentation and detection needs a lesion-level metric, which the public consolidation sets do not provide.

---

## Options for this project

- **Measure the size gap first (inference).** LIDC caps lesions at 30 mm (verified, Armato 2011), so the training set has essentially no masses above 3 cm. Add a > 30 mm stratum to the evaluation using NSCLC-Radiomics or MSD Lung GTVs (both open; size stats not yet extracted). Check the licence first: NSCLC-Radiomics is CC BY-NC.
- **Check anchors before the architecture (inference from nnDetection section 2).** Anchors are fitted to training object sizes by IoU. If large masses are absent from training, the fitted anchors will not cover them. Refit anchors with any large-lesion data added, and log per-lesion anchor IoU for the missed case.
- **Use the low-resolution pass for large lesions (MELA evidence).** MELA needed low-resolution data because many lesions exceeded the full-resolution patch. A 3 cm lesion plus margin may exceed the det3d patch. Test whether the detector sees the whole lesion in one patch before changing the model.
- **Consolidation: segmentation supervision, not a separate detector (inference).** Only COVID-19-20 (3D, merged label, CC BY 4.0) and LongCIU (separate labels, 2D, 9 patients) are usable. Their size is too small to train a separate consolidation detector. Use them as a segmentation-head or pretraining source with a merged abnormal class, and evaluate on the failing case as a single example.
- **Do not claim a separate nodule-plus-mass model is supported (evidence gap).** No source found compares a cascade, separate models and a single model for lung lesions by size. If comparing, the only published evidence is the MELA low-resolution pass and the Retina U-Net claim about segmentation supervision on small data. Treat a separate large-mass segmenter as an untested option.

## Not verified / open

- COVID-19-20 Dataset 2 image count conflicts within the challenge paper (23 test images, "23 from each source").
- NSCLC-Radiomics, NSCLC-Radiogenomics, MSD Lung: tumour size distributions not extracted. TCIA collection pages did not load.
- MosMedData separate GGO and consolidation masks: not confirmed beyond the abstract-level description.
- Retina U-Net and nnDetection anchor and FPN specifics for lung CT: the PMLR and arXiv PDF texts were not readable.
- The 2022 Nature Communications and 2025 Radiology lung-tumour papers: size-stratified figures not read.
- Licence for LNDb (current version), DeepLesion, MSD Lung, NSCLC-Radiogenomics: check on each source page before any commercial use.

---

## Measured: MSD Task06 Lung

2026-12-03. Measured with the existing label_analysis tool `run/dataset_stats.py --mode stats` (per-lesion connected components, ITK geometry). LIDC numbers are read from the existing sheet, not recomputed.

- Dataset: `/t/datasets/msd-lung/Task06_Lung/` (`images/`, `lms/`, 63 labelled CTs; already extracted, the source tar is no longer on disk).
- Stats sheet: `/t/datasets/msd-lung/Task06_Lung/dataset_stats/dataset_stats.csv` (164 lesion rows), `label_bboxes.csv` (empty).
- Labels: `dataset.json` says 0 = background, 1 = cancer. Files contain only values 0 and 1.
- Voxel spacing: in-plane 0.598–0.977 mm; slice thickness 0.625–2.5 mm.
- Cases: 63 with lesions (1–14 per case, median 1). Total lesions 164.

Command (labelmap folder holds symlinks to the 63 real `lms/lung_*.nii.gz`; see note):

```
systemd-run --user --scope -q bash -c 'conda run -n dl --no-capture-output python /home/ub/code/label_analysis/label_analysis/run/dataset_stats.py <dir-of-symlinks-to-lms> --mode stats --output-folder /t/datasets/msd-lung/Task06_Lung/dataset_stats'
```

Note: the tool globs `*` in the folder, and the dataset's `lms/` holds 63 macOS `._lung_*.nii.gz` sidecars that error out. The run therefore used a folder of symlinks to the 63 real files. `lm_filename` was rewritten to the real `lms/` paths afterwards.

| Statistic | MSD Task06 (164 lesions, 63 cases) | LIDC-IDRI (1,932 lesions, 660 cases) |
|---|---|---|
| Major axis mm: min / Q1 / median / Q3 / max | 0.72 / 1.44 / 2.89 / 22.47 / 91.95 | 2.12 / 5.53 / 7.25 / 10.58 / 55.17 |
| Volume mL: min / Q1 / median / Q3 / max | 0.0002 / 0.0008 / 0.0023 / 3.61 / 370.4 | 0.0018 / 0.053 / 0.107 / 0.319 / 25.1 |
| Major axis < 10 mm | 99 (60.4%) | 1,404 (72.7%) |
| 10–20 mm | 16 (9.8%) | 379 (19.6%) |
| 20–30 mm | 19 (11.6%) | 111 (5.7%) |
| 30–50 mm | 18 (11.0%) | 36 (1.9%) |
| > 50 mm | 12 (7.3%) | 2 (0.1%) |
| Fraction > 30 mm | 30 / 164 = 18.3% | 38 / 1,932 = 2.0% |

Caveat on MSD: 94 of 164 lesions have volume < 0.01 mL (a few voxels), including 94 of the 99 sub-10 mm rows. They look like specks or fragments, not lesions. Dropping them (`volume_cc >= 0.01`, computed from the same sheet, no rerun) leaves 70 lesions in 63 cases. Their major axis: median 25.7 mm, Q1 18.1, Q3 39.3, max 91.95. Bins: <10 mm 7.1%, 10–20 22.9%, 20–30 27.1%, 30–50 25.7%, >50 17.1%. Fraction > 30 mm: 30 / 70 = 42.9%. LIDC was not filtered this way.

Reading: MSD Task06 has a much larger share of lesions above 30 mm than LIDC (18% raw, 43% after dust removal, vs 2%). The sample is 63 cases, so treat the percentages as rough. The specks are a labelling or dusting question for the set, not a size finding.
