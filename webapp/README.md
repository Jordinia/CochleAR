# CochleAR · Gamma Knife dose review

This local research demo compares a plan's mean cochlear dose with a historical upper bound and a 4.00 Gy planning reference. The upper bound is exploratory. The models estimate historical planned dose. The cohort has no hearing outcome or replan quality labels for this comparison.

![CochleAR Axial T1 view on VS-SEG-052 with GCAG on RTX 3060](docs/screenshot-main.png)

*`Axial T1` view (`VS-SEG-052`, `GCAG` on RTX 3060, `3.44 ms`): `2.16 Gy` planned vs. `2.17 Gy` expected (`2.63 Gy` upper bound).*

![CochleAR 3D contours view on VS-SEG-052](docs/screenshot-3d-contours.png)

*`3D contours` view (`VS-SEG-052`): tumor and cochlea contour stacks with the shortest tumor–cochlea gap (`6.33 mm`).*

![CochleAR 3D U-Net dose-map overlay on VS-SEG-052](docs/screenshot-dose-map.png)

*`Dose map (U-Net)` view (`VS-SEG-052`, `129.40 ms` on RTX 3060): predicted dose wash (`≥ 1.5 Gy`) with dashed `4 Gy` and solid `Rx` contours overlaid on the axial T1 MRI.*

![CochleAR flagged below 4 Gy example VS-SEG-008](docs/screenshot-flagged-below-4gy.png)

*`VS-SEG-008` (`Higher than expected for this anatomy`, `Below 4 Gy`): `3.55 Gy` planned exceeds the `3.25 Gy` upper bound while staying below `4.00 Gy`.*

![CochleAR flagged above 4 Gy example VS-SEG-012](docs/screenshot-flagged-above-4gy.png)

*`VS-SEG-012` (`Higher than expected for this anatomy`, `Above 4 Gy`): pre-plan warning triggered (`4.87 Gy` bound > `4.00 Gy`) and `6.66 Gy` planned exceeds both references.*

At the original prescription, each cohort case uses a model that held it out. The bound uses errors from other folds whose training sets overlap. Uploads and edited prescriptions use the average of five models with calibration based on individual fold errors. Coverage for that average remains unverified. The API retains the empirical residual score `p_gt_4gy` for compatibility.

CochleAR uses the selected prediction model for two checks. Before planning, an 80% historical upper bound above 4 Gy triggers a warning. After planning, a mean cochlear dose strictly above that bound reads “Higher than expected for this anatomy.” The badge separately shows whether the dose is above, at or below 4 Gy. Both checks use unrounded values. Tumor coverage and the need to replan remain part of standard plan review.

Start with VS-SEG-008 and G3. The original 3.55 Gy plan reads “Higher than expected for this anatomy” and “Below 4 Gy.” Drag the dot to 2.75 Gy for the within-range example, then to 2.30 Gy for the below-mean example. The slider simulates a GammaPlan TMR10 result without running the dose calculation. Changing the prescription clears the comparison until a matching dose is entered. Reset restores a matching original dose when available. For the pre-plan example, load `VS-SEG-004_t1_preplan.zip` with a 13 Gy prescription.

Use the de-identified study examples. The server listens on all IPv4 interfaces and accepts uploads without authentication. The importer accepts T1 MR slices, RTSTRUCT and at most one RTDOSE in the same frame. The research workflow assumes the intended cochlea was contoured. It does not validate RTPLAN linkage or select the ipsilateral side from bilateral cochlear contours.

The MR crops and contour overlays derive from [TCIA Vestibular-Schwannoma-SEG](https://doi.org/10.7937/TCIA.9YTJ-5Q73) (Shapey et al., 2021), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Run locally

```bash
pip install -r requirements.txt -r webapp/requirements.txt
# Optional: install PyTorch (CUDA or CPU build) for GCAG, PointNet, and 3D U-Net dose maps.

python webapp/build_artifacts.py
python -m uvicorn webapp.app:app --host 127.0.0.1 --port 8765
```

Set `AIIM_GK_DATA_DIR` to your local `Vestibular-Schwannoma-SEG` data directory (`<dir>/idc/vestibular_schwannoma_seg` and `<dir>/supplementary/DirectoryNamesMappingModality.csv`) if you want to generate MRI previews, sample ZIPs, point clouds, or U-Net cubes from raw DICOMs.

Open `http://127.0.0.1:8765/` in your browser.

## Enable GCAG, PointNet, and 3D U-Net checkpoints (GPU-accelerated)

The app loads the 5-fold × 5-seed `.pt` checkpoints (`GCAG`, `PointNet`, and dense `3D U-Net`) on CUDA GPU when available (with automatic CPU fallback):

```bash
python webapp/fetch_weights.py        # pulls the 75 .pt files from feat-cochlear-dose into webapp/artifacts/weights/
python webapp/build_artifacts.py      # builds point_clouds_142.npz, unet_cubes_142.npz, previews, and checks OOF parity
```

`GCAG` becomes the default model when its 25 checkpoints and `point_clouds_142.npz` are present. Clicking `Dose map (U-Net)` in the Anatomy view bar projects the 3D U-Net predicted axial dose wash (≥1.5 Gy) and `4 Gy` / `Rx` isodose lines onto the T1 MRI slice (research visualization of historical dose, not a deliverable GammaPlan shot plan).

## Verify

```bash
python webapp/test_webapp.py
```

## Endpoints

- `GET /api/health`
- `GET /api/cohort`
- `POST /api/predict-case`
- `POST /api/predict-dicom`
- `GET /` (offline static UI)

`webapp/artifacts/` and `webapp/sample_uploads/` are gitignored.
