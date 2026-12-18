# Cochlear Mean-Dose Prediction from Tumour–Cochlea Geometry in Gamma Knife Radiosurgery: Literature Review, Measurement Validation, and Baseline Reference

## 1. Scope and Benchmark Summary

> **Independent Adversarial Audit (December 17, 2026):** See [geometry-baseline-independent-audit-and-acceptance.md](geometry-baseline-independent-audit-and-acceptance.md) for the complete 5-gate adversarial audit covering `242`-patient DICOM lineage, the expanded `51`-check synthetic/IBSI-1/negative-control suite, solver convergence diagnostics, leak-free cross-fitted hybrids, coherent `v2` signed-EDT/IBSI re-extraction, the `VS-SEG-009` zero-voxel stray polygon finding, and the unified Bobby & Lee baseline contract.

This document establishes the scientific validity, measurement provenance, and independent reproduction of the classical and geometry-based baselines for **patient-specific mean cochlear dose prediction** in Gamma Knife radiosurgery for vestibular schwannoma (`CommE5064` Group 4, National Taiwan University). All experiments operate on the curated `n = 142` cohort from the public TCIA `Vestibular-Schwannoma-SEG` archive using frozen 5-fold patient-level splits (`fold` `0..4`) defined in [datasets/patient_feature_inventory_142.csv](../datasets/patient_feature_inventory_142.csv).

The benchmark addresses the operational research question framed around Professor Che Lin's feedback: **can pre-planning tumour–cochlea geometry and prescription dose accurately predict the planned mean cochlear dose, and which geometric representations capture the physical dose falloff best before testing whether neural networks or MRI intensities add signal?** Pending final clinical framing, the primary application is post-planning quality assessment, comparing a completed clinical plan's cochlear mean dose (`co_dmean_gy`) against an anatomy-conditioned expectation computed independently of shot placement. Pre-planning screening at the 4 Gy reference serves as a secondary risk-stratification check.

The models predict retrospective clinical practice on delivered Leksell GammaPlan `TMR10` plans (`12–13 Gy` margin dose). They do **not** optimize treatment plans, establish the minimum physically achievable cochlear dose, generate Gamma Knife sector/isocenter parameters, declare an individual plan clinically unacceptable, or predict patient hearing preservation.

| Result Category | Key Verified Finding | Source Artifact |
| :--- | :--- | :--- |
| **Target dose validation (`n = 142`)** | Independent C++/ITK `plastimatch 1.10.0` agrees with stored `co_dmean_gy` within `0.000021 Gy` max (`MAE = 0.000003 Gy`); pure `pydicom` native trilinear interpolation agrees within `0.000001 Gy` max. | [geometry-dose-validation.csv](../evaluation/geometry-dose-validation.csv) |
| **Synthetic geometry verification** | `50/51` checks pass across official IBSI-1 phantom descriptors (`10/10`, `ddof=1`), disjoint/overlapping spheres, exact triangle mesh distance, anisotropic `1.5 mm` vs `1.0 mm` slice spacing, `SE(3)` rotation, L/R mirroring, DICOM GFOV Option a/b synthetic readers, and negative controls (`1` un-widened coarse `0.5x0.5x1.0 mm` `S2 ovh_0mm` quantization note paired with a passing `0.25 mm` finer grid). | [geometry-audit-v2-measurement-validation.csv](../evaluation/geometry-audit-v2-measurement-validation.csv) |
| **Literature volume discrepancy hypotheses** | Shin et al. (2026) reported median TV `0.881 cc` (`max 7.183 cc`, `VS-SEG-234 = 7.18 cc`) vs our `1.342 cc` (`max 10.783 cc`). Two documented hypotheses — snapping `1.5 mm` contours onto `1.0 mm` `RTDOSE` planes (`med 0.897 cc`, `VS-SEG-234 = 7.1850 cc`) or multiplying planar shoelace area by `1.0 mm` (`med 0.897 cc`, `7.1899 cc`) — both reproduce the `2/3` scaling against their closed-source web platform. | [geometry-dose-validation.csv](../evaluation/geometry-dose-validation.csv) |
| **Frozen baseline reproduction** | `30/30` comparisons against `classical_v2_oof_142.csv` and `phase2_master_oof_142.csv` match within `1.54e-13 Gy` across all `10` core models plus `5` appendix classical models (`B0..G3`, `G4..G7`, `H_Hybrid`). | [geometry-baseline-reproduction-comparison.csv](../evaluation/geometry-baseline-reproduction-comparison.csv) |
| **Classical baseline ladder** | Distance-only linear regression (`B1 = 0.7908 Gy`) and 1D dose-distance curves (`B2 Wang = 0.7493 Gy`, `Vaniqui = 0.7508 Gy`, `Landers 1D SVDL = 0.7303 Gy`, `Petit = 0.7332 Gy`, `B3 Falloff = 0.7202 Gy`) are outperformed by multi-feature geometry regression (`G3 GPR = 0.6211 Gy`, `G2 ElasticNet = 0.6167 Gy`, `G2b NormRx = 0.6134 Gy`, leak-free `H_CrossFit = 0.6132 Gy`; Wilcoxon `p < 1e-5` vs `B1`). | [geometry-baseline-comparison.csv](../evaluation/geometry-baseline-comparison.csv) |
| **Primary mechanistic discovery** | Adding target/cochlea volume (`+Vol`) to `Rx + MinDist + DTH + OVH` drops nested Elastic Net MAE from `0.7498 Gy` to `0.6002 Gy` (`-0.1496 Gy`), whereas dropping volume degrades `Full 19` MAE by `+0.0747 Gy`. Larger tumours have shallower external dose gradients, so 1D distance-only priors underpredict large-tumour cochlear exposure. | [geometry-feature-group-ablation.csv](../evaluation/geometry-feature-group-ablation.csv) |

---

## 2. Breadth-First Literature Review and Clinical Context

A structured six-layer literature survey traced primary papers across Gamma Knife radiosurgery, non-GK intracranial stereotactic radiosurgery (SRS), general radiotherapy knowledge-based planning (KBP), standardized geometry and contour discretization, small-sample classical regression, and cross-validation statistics. The full structured inventory is recorded in [geometry-baseline-literature-matrix.csv](../evaluation/geometry-baseline-literature-matrix.csv) and logged sequentially (`Q037–Q049`) in [research-query-log.md](https://github.com/Jordinia/Knowledge/blob/main/20-courses/2026-fall/Artificial%20Intelligence%20and%20Intelligent%20Medicine/project/research/gamma-knife/references/research-query-log.md).

### 2.1 Layer A: Direct Gamma Knife and TCIA `VS-SEG` Precedents

The closest identified precedent in our documented literature search for predicting ipsilateral cochlear mean dose directly from pre-planning tumour–cochlea geometry in Gamma Knife vestibular schwannoma radiosurgery is [Wang et al. (2020)](https://arxiv.org/abs/2009.06813) (`arXiv:2009.06813`, an unrefereed preprint). Wang et al. built a database of 22 Leksell Gamma Knife ICON plans (`12.5 Gy` prescribed at `50%` isodose, tumour volume `0.093–2.779 cc`), replanned each case to optimize quality (`cochlea Dmean < 4 Gy`), and fitted a three-parameter power law (Eq. 4) from the Overlap Volume Histogram (OVH) 50% expansion distance $d_{50\%}$ (`1.33–20.39 mm` in their cohort):

$$D_{\mathrm{co,mean}}(d_{50\%}) = a_2 \, d_{50\%}^{b_2} + c_2$$

When applied to 5 held-out cases (`4` flagged and replanned with improved selectivity and beam-on time), Wang et al. explicitly cautioned that their cochlear power law becomes unreliable above $d_{50\%} > 3.3\text{ mm}$ due to sparse training cases at larger distances, and noted that their volume + 2D Patton `SHAPE` retrieval rule can match targets whose OAR distances differ completely. No public code accompanied the preprint. The Emory group later used the same OVH descriptor (`26` VS cases, $d_{50\%}$ range `1.33–20.39 mm`) inside a deep reinforcement learning priority tuner for inverse planning ([Liu et al., 2022](https://doi.org/10.1002/mp.15576)).

Other Gamma Knife and `VS-SEG` studies address distinct endpoints or lack cochlear dose prediction:
- **TCIA dataset & T2 cochlear validity:** [Shapey et al. (2021)](https://doi.org/10.1038/s41597-021-01064-w) released the 242-patient Gamma Knife Perfexion dataset (`RTSTRUCT` + `RTDOSE` + `RTPLAN` + `T1`/`T2` MRI; patients treated October 2012 – January 2018) and evaluated 2.5D U-Net segmentation. [Faramand et al. (2018)](https://doi.org/10.3174/ajnr.a5808) demonstrated across 50 consecutive VS patients that T2-MRI cochlear delineation agrees closely with CT for Gamma Knife cochlear `Dmean` (`3.40 Gy` MRI vs `3.50 Gy` CT, concordance correlation coefficient `0.86`, $r^2 = 0.90$), supporting T2-derived contours in this archive. [Ma et al. (2017; epub Aug 2016)](https://doi.org/10.1016/j.prro.2016.08.005) established tight functional coupling across cochlear point `Dmax`, central modiolus dose, and whole-cochlea `Dmean`.
- **Shape irregularity & gradient audits:** [Sümer et al. (2022)](https://doi.org/10.1038/s41598-022-25422-9) analyzed `234` Gamma Knife VS plans to predict binary plan quality indices (`PCI`, `GI`, `SI`, `EI`) from tumour shape irregularity (`VioS`), not cochlear `Dmean`. [Shin et al. (2026)](https://doi.org/10.3389/fonc.2026.1826856) evaluated the exact same `n = 142` TCIA `VS-SEG` subset (`Rx 13 Gy n=120`, `12 Gy n=22`), reporting cochlear `Dmean = 3.10 +/- 1.06 Gy` (median `2.83 Gy`) and strong tumour-volume dependence of the differential dose-gradient index (`dDGI vs TV Pearson r = 0.885`). That result explains physically why larger schwannomas cast shallower external dose falloff.
- **Deep 3D Gamma Knife dose prediction:** [Zhang, Ruschin & Chan (2023)](https://doi.org/10.1016/j.ejmp.2023.102533) (`322` patients: `272` train / `50` test) and their subsequent MILP inverse-planning study ([Zhang et al., 2026](https://doi.org/10.1002/mp.70463), `349` train / `20` test) predicted 3D voxel dose distributions using target and MRI tensors without explicit OAR contour channels (Zhang et al. 2026 explicitly state that `0/20` test patients had OARs in proximity to their targets), and [Bojrab et al. (2021)](https://pubmed.ncbi.nlm.nih.gov/33443360/) (*Otol. Neurotol.* `42(2):294–299`, `106` VS patients) examined 2D fundal CSF fluid caps (`r = -0.130, p = 0.184` in Bojrab et al.'s own clinical cohort, not a TCIA audit result).

### 2.2 Layers B & C: Related SRS and General Radiotherapy Knowledge-Based Planning

Outside Gamma Knife, related SRS studies establish transferable principles alongside clear modality limits:
- **CyberKnife and proton VS planning:** [Koetsier et al. (2023)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10585330/) studied `24` `1x12 Gy` VS patients on robotic CyberKnife photon and intensity-modulated proton systems, fitting `CochlearDmean = 10.5 - 1.0 * dist_mm` ($R^2 = 62\%$). Because CyberKnife and proton beams produce higher baseline cochlear doses in their cohort (`median 8.7–9.8 Gy`) than 192-source Gamma Knife PFX (`mean 3.13 Gy`), that slope and intercept do not transfer numerically to Gamma Knife.
- **Skull-base proton/LINAC KBP and scalar endpoints:** [Hall et al. (2017)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5377911/) predicted cochlea, brainstem, and optic DVHs and `gEUD` in `41` skull-base proton cases (`r = 0.93` across organs) by pooling symmetric OARs (`left + right` cochlea) and fitting skew-normal dose parameters inside `3 mm` signed distance-to-target shells ([Appenzoller et al., 2012](https://doi.org/10.1118/1.4761864)). [Du et al. (2018)](https://doi.org/10.1002/mp.12852) applied LASSO variable selection (`repeated 2-fold CV`) on `n = 40` LINAC trigeminal neuralgia SRS cases, finding that multi-feature combinations of nerve–brainstem incidence angle, distance, and cone size outperformed univariate distance ($r = -0.51$). [Yang et al. (2025)](https://doi.org/10.1002/mp.17748) predicted scalar normal-brain SRS dosimetric endpoints (`V50%/V60%/V66.7%`) directly on `106` patients (`5-fold CV` + `21` test) via spherical projections; their ablation showed that 3D Cartesian CNNs overfit small SRS cohorts relative to compact geometric representations.
- **Foundational IMRT/VMAT OVH and population dose–distance methods:** [Wu et al. (2009)](https://doi.org/10.1118/1.3253464) (*Med. Phys.* `36(12):5497–5505`) and [Kazhdan et al. (2009)](https://pure.johnshopkins.edu/en/publications/a-shape-relationship-descriptor-for-radiation-therapy-planning-7) introduced the signed Overlap Volume Histogram (OVH) and historical OVH case retrieval (no official author code was released; [`glucee/OVH`](https://github.com/glucee/OVH) is a third-party Python 2 implementation). [Yuan et al. (2012)](https://doi.org/10.1118/1.4757927) (`64` prostate + `82` H&N IMRT train, `24 + 24` val) and [Wall et al. (2018)](https://doi.org/10.1088/1361-6560/aa9a30) proved that secondary size and directional extent factors explain large interpatient OAR dose scatter beyond 1D OVH distance (`R = 0.76–0.86` for in-field fractions in VMAT, analogous to our directional tumour projection toward the cochlea).
- **Population dose–distance benchmarks:** [Petit & van Elmpt (2015)](https://doi.org/10.1016/j.radonc.2015.07.040) derived cohort mean OAR voxel dose versus distance-to-PTV curves (`n=50` train, `39` val, lung `MLD` error `-0.1 +/- 1.9 Gy`). [Wang et al. (2016)](https://doi.org/10.1088/0031-9155/61/11/4268) and [Vaniqui et al. (2020)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7807565/) (*Phys. Imaging Radiat. Oncol.* `16:74–80`) computed per-patient dose–distance curves first and took cohort `25th / 50th / 75th` percentiles across `22` re-optimized plans to audit `188` clinical plans. Critically, [Landers et al. (2018)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6240972/) compared Statistical Voxel Dose Learning (SVDL), Spectral Regression, and $\nu$-SVR in `n = 20`-per-site 4-fold CV cohorts and demonstrated that non-parametric dose–distance statistics often beat complex ML below ~15–20 samples. At `n = 142`, our empirical tests show parameterized regularized geometry overtakes both Vaniqui (`0.7508 Gy`) and a 1D-distance adaptation of Landers voxel-median SVDL (`0.7303 Gy`).

### 2.3 Layers D, E, F and Clinical Justification of the 4 Gy Reference

- **Geometric and DVH standardization:** The Image Biomarker Standardization Initiative ([Zwanenburg et al., 2020](https://doi.org/10.1148/radiol.2020191145); [IBSI Features Docs](https://ibsi.readthedocs.io/en/latest/03_Image_features.html)) warns explicitly that voxel counting (`YEKZ`) overestimates volume for tiny ROIs containing `10s–100s` of voxels (`~40–170` voxels for our cochleas) relative to 0-padded Marching Cubes closed meshes (`RNU0`), that 6-neighbor voxel boundary faces inflate surface area relative to triangle meshes (`C0JK`), and defines PCA major axis length (`TDIC`) as $4\sqrt{\lambda_{\mathrm{major}}}$. [Sunderland et al. (2016)](https://doi.org/10.1117/12.2216310) and [Nelms et al. (2015)](https://pubmed.ncbi.nlm.nih.gov/26233174/) demonstrated that binary voxelization without sub-voxel interpolation or end-cap consistency distorts DVH metrics in small structures on steep SRS gradients, motivating our `0.25 mm` sub-voxel dose check alongside [`dicompyler-core`](https://github.com/dicompyler/dicompyler-core) and [SlicerRT](https://doi.org/10.1118/1.4754659) conventions.
- **Clinical basis and caveats for 4 Gy:** Single-fraction cochlear sparing around `4 Gy` is grounded in the UK 2022 Consensus ([Diez et al., 2022](https://doi.org/10.1016/j.clon.2022.02.010), *Clin. Oncol.* `34(5):288–300`, recommending `< 4 Gy` mean optimal constraint without compromising PTV coverage), the [ISRS Practice Guideline (Balossier et al., 2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10912008/) (`Table 5`: weak recommendation, low-quality evidence to keep maximum or mean cochlear dose `< 4 Gy`), and the [CNS Systematic Review & 2025 Update](https://pubmed.ncbi.nlm.nih.gov/40470956/) (`Level III` recommendation to apply a cochlear constraint without compromising tumour control). In contrast, the QUANTEC cochlear review ([Bhandare et al., 2010](https://doi.org/10.1016/j.ijrobp.2009.04.096)) explicitly concluded that a single universal threshold for sensorineural hearing loss cannot be determined, [Kano et al. (2009)](https://doi.org/10.3171/2008.12.JNS08611) evaluated `<= 4.2 Gy` at the **central cochlea/modiolus** rather than whole-cochlea mean dose, and [Govindaraj et al. (2022)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9677188/) advised a practical target range `< 4–6 Gy`. Thus, `4 Gy` is retained solely as a literature-supported clinical reference point.
- **Statistical validation principles:** [Varoquaux (2018)](https://doi.org/10.1016/j.neuroimage.2017.06.061), [Nadeau & Bengio (2003)](https://jjcurtin.github.io/book_iaml/pdfs/nadeauC2003.pdf), and [Bengio & Grandvalet (2004)](https://jmlr.org/papers/v5/grandvalet04a.html) prove that cross-validation folds share training overlap, causing fold-SD error bars to underestimate generalization uncertainty and limiting statistical power when `n = 142`. Following [Cawley & Talbot (2010)](https://jmlr.csail.mit.edu/papers/volume11/cawley10a/cawley10a.pdf) and [TRIPOD+AI (Collins et al., 2024)](https://doi.org/10.1136/bmj-2023-078378), scalers and hyperparameter grids (`alpha`, `l1_ratio`) must remain nested strictly inside each training fold.

**Eight core literature synthesis conclusions for this project:**
1. *Gaps in direct GK KBP:* No peer-reviewed Gamma Knife model identified in our documented search predicts patient-specific whole-cochlea `Dmean`; Wang et al. (2020) remains a 22-case preprint with an uncalibrated `> 3.3 mm` tail.
2. *Transferability:* CyberKnife (`Koetsier 2023`) and proton (`Hall 2017`) dose magnitudes differ substantially; OVH (`Wu 2009`), dose-distance bands (`Petit 2015`, `Vaniqui 2020`), and multi-feature geometry (`Yuan 2012`, `Du 2018`) transfer cleanly.
3. *Missing strong classical baselines:* Prior GK deep-learning proposals omitted `Petit/Vaniqui` population dose–distance models and `Wu` OVH case retrieval, which belong directly alongside `B2`, `B3`, `Ridge`, `ElasticNet`, and `GPR`.
4. *Dose calculation physics:* TCIA `VS-SEG` plans use `Leksell GammaPlan TMR10` (homogeneous water-head model, validated within `< 0.5 Gy` mean vs `TMR Classic` by [Xue et al., 2012](https://www.redjournal.org/article/S0360-3016(12)03145-8/fulltext)); thus MRI-derived electron density proxies are unnecessary.
5. *Anatomy beyond pure distance:* Literature across IMRT and SRS (`Shin 2026`, `Wall 2018`) predicts that target volume (`gradient shallowing`) and directional tumour extent toward the OAR explain major residual scatter beyond minimum gap.
6. *Measurement fidelity:* Small cochleas (`~40–170` voxels) require sub-voxel dose checking (`Sunderland 2016`) and explicit distinction between IBSI mesh volume (`RNU0`), voxel counting (`YEKZ`), staircase faces, and signed 3D EDT vs unsigned planar contours.
7. *Regularized regression in `n = 142`:* Elastic Net ([Zou & Hastie, 2005](https://doi.org/10.1111/j.1467-9868.2005.00503.x)) handles strongly collinear OVH/DTH bins, while Gaussian Process Regression (`Matérn 3/2`, [Rasmussen & Williams, 2006](http://gaussianprocess.org/gpml/chapters/RW.pdf)) captures smooth low-dimensional nonlinearities with closed-form marginal likelihood tuning.
8. *Small-sample inference hygiene:* Paired OOF Wilcoxon tests and bootstrap CIs reflect observed cohort differences on `n = 142`, not independent out-of-sample certainty (~`±0.09–0.10 Gy` finite-sample CI width).

---

## 3. Cohort Curation, Target-Dose Validation, and Geometry Audit

### 3.1 Cohort Curation (`242 -> 142`), Contour Provenance, and Edge Cases

Auditing all `242` subjects in [cohort_ledger_242.csv](../datasets/cohort_ledger_242.csv) and raw DICOM headers confirmed every inclusion and exclusion rule without altering the frozen cohort. Inspecting `contours.json` `original_contour_created_on_image_name` tags across all `142` included cases also confirmed that **all `143` cochlea ROI entries (`141` single + `2` in `VS-SEG-236`) were originally delineated on T2 MRI**, whereas tumour ROIs were delineated primarily on T1 MRI (`MR T1 Gd`, `MR T1`, `T1+`; only `7` entries on T2/CISS) and rigidly co-registered via `.tfm` matrices (`inv_T1_LPS_to_T2_LPS.tfm`) to populate paired `T1` and `T2` `RTSTRUCT` sets. Across all `142` cases, tumour centroid and cochlea centroid laterality agree `142/142` times (`0` laterality mismatches).

```mermaid
flowchart TD
    A["TCIA Vestibular-Schwannoma-SEG (n = 242)"] --> B{"Cochlea contour present?"}
    B -- "No: 94 lacking cochlea, 2 Modiolus-only (177, 181)" --> E1["Excluded (n = 96)"]
    B -- "Yes (n = 146)" --> C{"VS target ROI & clean Rx/RTDOSE?"}
    C -- "Meningioma only: VS-SEG-063, 073" --> E2["Excluded (n = 2)"]
    C -- "T1/T2 RTDOSE scaling mismatch: VS-SEG-001" --> E3["Excluded (n = 1)"]
    C -- "Relative % scale outlier (Rx=100): VS-SEG-222" --> E4["Excluded (n = 1)"]
    C -- "Clean included cohort (n = 142)" --> D["Frozen 5-Fold Stratified CV\nfolds 0-4 (29, 29, 28, 28, 28)\nRx: 13 Gy (120), 12 Gy (22) | >4 Gy: 26 (18.3%)"]
```

| Subset / Edge Case | Count | Raw DICOM Verification |
| :--- | ---: | :--- |
| **Total TCIA `VS-SEG` subjects** | 242 | Paired T1/T2 MRI, `RTSTRUCT`, `RTPLAN`, `RTDOSE`, plus `.tfm` and `contours.json`. |
| Excluded: No cochlea annotation | 94 | No cochlea contour in `RTSTRUCT` (`Brainstem` appears in only `1/242`, `VS-SEG-032`). |
| Excluded: Meningioma only | 2 | `VS-SEG-063` (`Men`, `13 Gy`) and `VS-SEG-073` (`Men`, `15 Gy`), non-VS targets. |
| Excluded: Modiolus point/substructure only | 2 | `VS-SEG-177` and `VS-SEG-181` contour `Modiolus` rather than whole cochlea (`<0.02 cc`). |
| Excluded: `T1/T2 RTDOSE` scaling mismatch | 1 | `VS-SEG-001` has corrupted T1 `DoseGridScaling = 0.00016398` (`Dmax = 10.75 Gy`) vs T2 `0.00042313` (`27.73 Gy`). |
| Excluded: Relative `%` dose scale outlier | 1 | `VS-SEG-222` stores `TargetPrescriptionDose = 100` and `Dmax = 101.1 Gy` (`%` export). |
| **Clean included cohort** | **142** | `Rx`: `13.0 Gy` (`n = 120`), `12.0 Gy` (`n = 22`). MRI slice: `1.5 mm` (`n = 128`), `1.0 mm` (`n = 14`). Laterality: `Right` (`81`), `Left` (`61`). |

Cohort dosimetry and spatial statistics across the `142` cases ([Fig. 1](#fig-1)):
- **Planned cochlea `Dmean`:** `3.129 ± 1.072 Gy` (median `2.857 Gy`, range `1.255–6.926 Gy`); `26/142` (`18.31%`) exceed `4.0 Gy`.
- **Minimum tumour–cochlea surface gap (`min_dist_mm`):** `2.537 mm` mean (median `2.055 mm`); `104/142` (`73.24%`) have `min_dist_mm < 3.0 mm`, yet `104/142` (`73.24%`) have median DTH `dth_p50_mm > 3.3 mm` (exceeding Wang et al.'s `3.3 mm` reliable range).
- **Distance regimes:** `Near (<2 mm)` `n = 68` (`3.50 ± 1.28 Gy`, `32.4% > 4 Gy`), `Mid (2–4 mm)` `n = 50` (`2.87 ± 0.72 Gy`, `8.0% > 4 Gy`), `Far (>=4 mm)` `n = 24` (`2.61 ± 0.60 Gy`, `0.0% > 4 Gy`).

### 3.2 Multi-Engine Target Dose Validation (`n = 142`)

Scanning all `242` `RTDOSE` headers revealed `0` embedded DICOM `DVHSequence` `(3004,0050)` records, making `RTDOSE + RTSTRUCT` integration essential. Our script [audit_geometry_dose_validation.py](../scripts/audit_geometry_dose_validation.py) validated `co_dmean_gy` across **all `142` clean patients** using independent software stacks ([geometry-dose-validation.csv](../evaluation/geometry-dose-validation.csv)):

| Validation Comparison vs Stored `co_dmean_gy` | Cohort `n` | Mean Bias (Gy) | MAE (Gy) | Max `|Diff|` (Gy) | Pearson $r$ | Key Mechanism / Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **C++/ITK `plastimatch 1.10.0`** (`--referenced-ct` -> T1 grid) | 142 | `+0.000001` | `0.000003` | `0.000021` | `1.000000` | Independent C++/ITK contour-to-labelmap/RTDOSE conversion; SimpleITK voxel mean. |
| **Pure `pydicom` native `RTDOSE` trilinear** (`RegularGridInterpolator`, zero SimpleITK) | 142 | `+0.000000` | `0.000000` | `0.000001` | `1.000000` | Confirms `GridFrameOffsetVector` negative-`z` orientation & `DoseGridScaling` once. |
| **0.25 mm contour-interpolated sub-voxel grid** (Sunderland check) | 142 | `+0.0062` | `0.0281` | `0.1630` | `0.999377` | Deduplicated sub-voxel error (`<= 0.16 Gy`, `VS-SEG-051`) is `< 5%` of model MAE (`0.617 Gy`). |
| **T2 `RTSTRUCT` on T2 `RTDOSE`** vs T1 `pydicom` | 142 | `+0.0090` | `0.0962` | `1.1492` | `0.9895` | Single max outlier `VS-SEG-128` (`6.926 T1` vs `5.776 Gy T2`) due to an extra inferior `1.5 mm` T2 slice. |

### 3.3 Resolution of `Shin et al. (2026)` Discrepancy and Edge Cases (`VS-SEG-234`, `VS-SEG-236`, `VS-SEG-128`)

1. **Why Shin et al. (2026) underreported Target Volume (`0.881 cc` vs `1.342 cc`):** In `128/142` (`90.1%`) clean patients, MRI and `RTSTRUCT` contours sit on `1.5 mm` axial planes whereas GammaPlan `RTDOSE` sits on `1.0 x 1.0 x 1.0 mm` planes (`GridFrameOffsetVector = [0, -1, -2, ...]`). When planar `RTSTRUCT` polygons are rasterized directly onto nearest `1.0 mm` `RTDOSE` slices without 3D inter-slice interpolation, every third dose slice remains empty (`1.0 / 1.5 = 2/3` sampling). Replicating that plane-snapping on all `142` cases converts our stored T1 volume (`mean 2.196 cc`, `median 1.342 cc`, `VS-SEG-234 = 10.7826 cc`, `VS-SEG-023 = 0.5649 cc`) directly to **`mean 1.481 cc`, `median 0.897 cc`, `max 7.1850 cc` (`VS-SEG-234`)**, matching Shin et al.'s published Table 2 (`mean 1.467 cc`, `median 0.881 cc`, `max 7.183 cc`, Fig. 4B `VS-SEG-234 = 7.18 cc`, `VS-SEG-023 = 0.55 cc`) while `1.0 mm` MRI scans (`n = 14`, including `VS-SEG-023`) fall on the `1:1` identity line ([Fig. 1C](#fig-1)). Meanwhile, intensive averages (`co_dmean_gy`) remain consistent (`3.10 Gy` Shin vs `3.13 Gy` stored).
2. **`VS-SEG-236` (`Cochlea_c | Cochlea_d` dual ROI anomaly):** Across all `142` cases, `VS-SEG-236` is the sole patient containing two separate cochlear structures (`Cochlea_c`: `0.0439 cc`, `Dmean = 2.2602 Gy`, `Dmax = 4.1719 Gy`; `Cochlea_d`: `0.0409 cc`, `Dmean = 2.5283 Gy`, `Dmax = 4.5867 Gy`, shifted ~`1.0 mm` in Z). Both `plastimatch` and the frozen extractor unioned them (`Cochlea_c | Cochlea_d`: `0.0573 cc`, `Dmean = 2.3616 Gy`). Full raw-DICOM feature re-extraction confirms that substituting either single contour shifts cohort MAE across all classical models (`v1` and `v2`) by at most **`0.00128 Gy`**. Notice also that flattening both ROIs into a single `XOR` pass would cancel their shared `109`-voxel core (`118` vox, `-0.079 Gy`), so per-ROI masking followed by unioning (`|=`) is mandatory when multiple contour sequences exist.
3. **`VS-SEG-128` (`anat_overlap_vox = 1` contradiction):** Although the earlier December dictionary annotated `anat_overlap_vox` as `"always 0"`, `VS-SEG-128` has `anat_overlap_vox = 1`. Inspecting raw DICOM contours on T1 slice `k = 36` (`z = -51.715 mm`, `0.410 mm` pixels) confirms that the `AN` and `cochlea` contours pass `0.0318 mm` apart (`< 0.1` pixel), so both polygons capture the single shared voxel center `(k=36, y=268, x=173)` while `T2` (`0.547 mm` pixels) separates them by `0.0319 mm` with `0` overlap voxels ([Fig. 2](#fig-2)).

### 3.4 Synthetic Analytical Validation (`50/51` Pass) and Full-Cohort IBSI / Signed-EDT Audit

Across the expanded `51`-check synthetic, IBSI-1 phantom, DICOM unit, and negative-control suite ([geometry-audit-v2-measurement-validation.csv](../evaluation/geometry-audit-v2-measurement-validation.csv)), **`50/51` checks pass**; the single miss is the intentionally un-widened coarse `0.5 x 0.5 x 1.0 mm` `S2_overlapping_spheres ovh_0mm` voxelization test (`0.1588` vs `0.1793`, passing at `0.25 mm` in `S2_overlapping_spheres_fine025`), alongside the core mechanisms verified below:
- **Discrete binary Marching Cubes vs smooth SDF (`S1`):** On a binary `0/1` mask (`0.5 x 0.5 x 1.0 mm` sphere), `level = 0.5` Marching Cubes exhibits `+10.09%` staircase surface area inflation (`885.38` vs analytical `804.25 mm^2`) and shifts the `0.5` isosurface outward by ~`0.25 mm` on each object (`min_dist = 3.5` vs `4.0 mm`), whereas continuous SDF Marching Cubes (`level = 0.0`) recovers area within `< 1%` (`sphericity = 1.00`) and spacing-aware 3D EDT recovers `4.000 mm` exactly.
- **Overlapping structures (`S2`) & anisotropic spacing (`S5`):** Unsigned `cKDTree` distances cannot go negative on overlap (`S2`), whereas spacing-aware signed 3D EDT recovers negative interior penetration (`-1.33 mm` vs `-1.50 mm` analytical) and exact `ovh_0mm = 0.1588` (`0.1744` at `0.25 mm`). Ignoring `0.4 x 0.4 x 1.5 mm` slice anisotropy (`sampling=None`) underestimates a `3.00 mm` Z-axis gap as `0.80 mm` (`-2.20 mm` error), whereas `distance_transform_edt(..., sampling=(dz, dy, dx))` agrees identically (`3.00 mm` vs `3.00 mm`) across `1.5 mm` and `1.0 mm` grids.
- **Full `142`-patient IBSI & signed-EDT cross-audit ([geometry_features_validated_142.csv](../datasets/geometry_features_validated_142.csv)):** Across `142` cases, voxel counting (`YEKZ`, `0.0458 cc` mean cochlea) overestimates IBSI `RNU0` mesh volume (`0.0431 cc`) by **`+7.09%`** (`+0.82%` per-patient mean / `+0.39%` cohort mean on larger tumours: `2.1959` vs `2.1873 cc`); 6-face boundary counting overestimates IBSI `C0JK` Marching Cubes area by **`+25.92%`**; stored `tv_pca1_mm` matches exact $1/4$ of sample-covariance (`ddof=1`) IBSI `TDIC` $4\sqrt{\lambda_{\mathrm{major}}}$ (`mean ratio = 4.0000`); and signed 3D EDT `dth_p50_mm` tracks stored contour-based `dth_p50_mm` with `MAE = 0.1474 mm` ($r = 0.9959$). Furthermore, auditing `min_dist_mm` (raw polygon vertices) against `min_dist_dense_mm` (`0.25 mm` edge densification) across all `142` patients reproduced a `0.006032 mm` mean difference and `0.111621 mm` maximum (`VS-SEG-013`, sole patient above `0.1 mm`), while a full zero-voxel stray-polygon scan uncovered `VS-SEG-009` (`0.0083 mm^2` stray `tv poly[6]` distorting `v1 min_dist_mm` to `0.042 mm` vs `2.392 mm` coherent EDT). Full field provenance is cataloged in [geometry-feature-dictionary-validated.csv](../datasets/geometry-feature-dictionary-validated.csv) and detailed in [geometry-baseline-independent-audit-and-acceptance.md](geometry-baseline-independent-audit-and-acceptance.md).

### 3.5 Mathematical Definitions of the 19 Canonical Geometry Descriptors

Every predictor in $f_{\mathrm{geom}}$ belongs to one of seven physical feature families computed strictly from pre-planning MRI geometry and `RTPLAN` prescription (`rx_gy`):

1. **Prescription & proximity:** `min_dist_mm = min_{p in dT, q in dC} ||p - q||_2` (`mm`) over planar `RTSTRUCT` vertices, plus `log_min_dist_mm = log(1 + max(min_dist_mm, 0))` to linearize steep near-field inverse-distance decay.
2. **Distance-to-Target Histogram (`DTH`):** Evaluating Euclidean distance $d(v) = \min_{p \in \partial T_{\mathrm{0.25mm}}} \|v - p\|_2$ over every T1-grid cochlea voxel center $v \in C$ yields `dth_mean_mm`, `dth_p10_mm`, `dth_p90_mm`, and `dth_std_mm`.
3. **Overlap Volume Histogram (`OVH`):** Operationalized at expansion radius $r \in \{1, 2, 3, 5\}\text{ mm}$ as the cochlea volume fraction $\mathrm{OVH}(r) = |\{v \in C : d(v) \le r\}| / |C|$, alongside integral summary `ovh_auc_10mm` $= \frac{1}{|C|}\sum_{v \in C}\left(1 - \min(d(v), 10)/10\right)$ and $d_{50\%}$ (`dth_p50_mm` = median $d(v)$).
4. **Volume:** `tv_vol_cc` and `cochlea_vol_cc` sum rasterized T1 voxel volumes in $\mathrm{cm}^3$ (`log_tv_vol_cc = log(1 + tv_vol_cc)`).
5. **Morphology (`IBSI Q3CK`):** From sorted eigenvalues $\lambda_1 \ge \lambda_2 \ge \lambda_3$ of the 3D LPS covariance matrix of tumour voxel centers, `tv_elongation` $= \sqrt{\lambda_2 / \lambda_1} \in [0, 1]$.
6. **Laterality-standardized directional offsets (`C_coch - C_tv`):** In DICOM LPS coordinates (`+X` Left, `+Y` Posterior, `+Z` Superior), setting $\mathrm{sign}_x = +1$ for Left tumours ($C_{\mathrm{tv},x} > 0$) and $-1$ for Right tumours ($C_{\mathrm{tv},x} < 0$) maps both hemispheres onto a common Medial-to-Lateral axis ([Fig. 6](#fig-6)):
   $$\mathrm{rel\_ml\_mm} = (C_{\mathrm{coch},x} - C_{\mathrm{tv},x})\cdot \mathrm{sign}_x,\quad \mathrm{rel\_ap\_mm} = C_{\mathrm{coch},y} - C_{\mathrm{tv},y},\quad \mathrm{rel\_si\_mm} = C_{\mathrm{coch},z} - C_{\mathrm{tv},z}$$
   Across `142` cases, cochleas lie consistently lateral (`+11.49 mm` Left / `+11.78 mm` Right), anterior (`-7.64` / `-8.05 mm`), and inferior (`-3.43` / `-3.06 mm`) relative to the tumour centroid. Tumour projection spread toward the cochlea is `tv_extent_toward_coch_mm` $= \max_{v \in T} (v - C_{\mathrm{tv}})\cdot \hat{u}$, where $\hat{u} = (C_{\mathrm{coch}} - C_{\mathrm{tv}}) / \|C_{\mathrm{coch}} - C_{\mathrm{tv}}\|_2$.

```mermaid
flowchart LR
    T["Tumour Centroid C_tv (LPS)"] -->|"rel_ml_mm > 0\n(+11.5 mm L, +11.8 mm R)"| L["Cochlea C_coch LATERAL"]
    T -->|"rel_ap_mm < 0\n(-7.8 mm average)"| A["Cochlea ANTERIOR (-Y in LPS)"]
    T -->|"rel_si_mm < 0\n(-3.2 mm average)"| I["Cochlea INFERIOR (-Z in LPS)"]
    T -->|"Unit axis u = (C_coch - C_tv) / ||d||"| E["Max projection: tv_extent_toward_coch_mm (~11.0 mm)"]
```

<a id="fig-6"></a>
![Geometry mechanics, OVH curves, case retrieval, and correlation heatmap](../visualization/figures_geometry_baseline/fig6_geometry_mechanics_ovh_and_retrieval.png)
*Figure 6. (A) Real `VS-SEG-050` axial T1 MRI slice showing the `1.78 mm` Euclidean minimum-distance segment and centroid vector `(C_coch - C_tv)`. (B) Monotone patient OVH curves across four landmark cases showing `d_50%` diamonds and Wang's `3.3 mm` caveat limit. (C) Fold-1 historical case retrieval example (`VS-SEG-050`) comparing `Wu (2009)` OVH+DTH+Vol nearest neighbors (`3.67 Gy`) against `Wang Vol+Shape` (`VS-SEG-127`, `6.97 mm` gap). (D) Spearman correlation matrix across key geometry features.*

<a id="fig-1"></a>
![Cohort geometry, proximity regimes, and Shin 2026 validation](../visualization/figures_geometry_baseline/fig1_dataset_geometry_validation.png)
*Figure 1. Cohort landscape (`n = 142`): (A) planned cochlea mean dose vs minimum tumour–cochlea surface gap grouped by tumour size; (B) proximity regime means and `> 4 Gy` exceedance rates; (C) reproduction of the Shin et al. (2026) target-volume `2/3` shrinkage when `1.5 mm` MRI contours are snapped onto `1.0 mm` `RTDOSE` slices without inter-slice filling.*

<a id="fig-2"></a>
![Representative TCIA VS-SEG MRI contours and planned isodoses](../visualization/figures_geometry_baseline/fig2_representative_patient_mri_contours.png)
*Figure 2. Axial T1 MRI crops, clinical `RTSTRUCT` contours (`TV/AN` cyan, `Cochlea` gold/magenta), and GammaPlan `4 Gy`, `8 Gy`, and `12/13 Gy` isodose lines for four landmark audit patients (`VS-SEG-050`, `VS-SEG-128`, `VS-SEG-234`, and `VS-SEG-236`).*

---

## 4. Baseline Prediction Formulations, Provenance, and Fitted Parameters

Every baseline fits strictly inside each training fold (`fold != k`, `113–114` training patients per outer split), applies physical non-negativity $\hat{y} = \max(0, \hat{y}_{\mathrm{raw}})$, and excludes all `eval_only_*` post-planning columns.

### 4.1 Model-by-Model Specification Matrix

| ID | Mathematical Form | Literature Origin vs Adaptation | Public Author Code? | Optimizer / Inner Tuning | Mean Fitted Behaviour Across Folds `0–4` | Core Limitation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`B0_Median`** | $\hat{y}_i = \mathrm{median}(y_{\mathrm{tr}})$ | Naive L1-optimal constant baseline | N/A | Exact sample median | `2.796, 2.853, 2.857, 2.868, 2.877 Gy` | Ignores anatomy; `-0.279 Gy` bias under skew |
| **`B1a_Linear_DistOnly`** | $\hat{y}_i = \beta_0 + \beta_1 d_{\min, i}$ | Univariate distance linear model (structure parallel to Koetsier 2023) | No (`OLS`) | Closed-form OLS | $\beta_0 = 3.61–3.77$, $\beta_1 = -0.190$ to $-0.236\text{ Gy/mm}$ | Fails to capture steep near-field curve |
| **`B1_Linear_Dist_Rx`** | $\hat{y}_i = \beta_0 + \beta_1 d_{\min, i} + \beta_2 \mathrm{Rx}_i$ | Our 2-feature linear clinical adaptation | N/A | Closed-form OLS | $\beta_{\mathrm{Rx}} = +0.141$ to $+0.395$ across `12/13 Gy` split | Narrow `Rx` range adds variance over `B1a` |
| **`B2` / `B2b_Wang2020`** | $\hat{y}_i = a \max(d_{50\%, i}, 0.25)^b + c$ | Refit of Wang et al. (2020) Eq. (4) using `dth_p50` + `0.25 mm` guard | No | `scipy.optimize.least_squares` bounded `b in [-3, -0.05]` | `a = 4.24–5.74`, `b = -0.88` to `-1.59`, `c = 1.89–2.46 Gy` | Single distance quantile omits target size |
| **`B3_Falloff_Curve`** | $\mathrm{Rx}_i \cdot \frac{1}{5}\sum_{q \in \mathcal{Q}}(a e^{-k_1 d_{i,q}} + b e^{-k_2 d_{i,q}})$ | Our empirical 5-quantile bi-exponential approximation | N/A | Bounded `least_squares` (`soft_l1`, `f_scale=0.5`) | `a = 1.15`, `k1 = 1.09–1.28`, `b = 0.20–0.23`, `k2 = 0.001–0.014` | Hits scatter floor near `0.21 * Rx`; ignores TV volume |
| **`Petit` / `Vaniqui`** | $\sum_{v \in C_i} \bar{D}_{\mathrm{tr}}(d(v)) / |C_i|$ | Direct re-implementation of Petit (2015) mean & Vaniqui (2020) `P25/P50/P75` | No | `0.5/1.0 mm` training bin aggregation + tail exp | Exact `50.0%` held-out empirical `[P25, P75]` coverage | Bins all tumour volumes onto one 1D curve |
| **`Wu` / `Wang Retrieval`** | $\sum_{m=1}^k w_m y_m (\mathrm{Rx}_i/\mathrm{Rx}_m)$ | Adapted from Wu (2009) OVH & Wang (2020) `10% Vol+SHAPE` rules | Related ([`glucee/OVH`](https://github.com/glucee/OVH)) | Standardized k-NN inside training fold (`StandardScaler` for `Wu_full`) | `k in {1,3,5,10}`; `Wang` hits `8–46` fallback violations | Sparse `n=113` neighbor coverage limits tail accuracy |
| **`G1_Ridge_Geom`** | $\min_w \frac{1}{2n}\|y-Xw\|_2^2 + \alpha\|w\|_2^2$ | Standard L2 regularized regression (19 features) | Scikit-learn | Nested 4-fold `GridSearchCV(Pipeline(Scaler->Ridge))` | Best $\alpha = 8.89–11.94$ (Folds `0–3`), `0.0134` (Fold `4`) | Shrinks collinear features uniformly without sparsity |
| **`G2` / `G2b_ElasticNet`** | $\frac{1}{2n}\|y-Xw\|_2^2 + \alpha(\ell_1\|w\|_1 + \frac{1-\ell_1}{2}\|w\|_2^2)$ | Zou & Hastie (2005) Elastic Net (`19` engineered features; `max_iter=10000`) | Scikit-learn | Nested 4-fold `GridSearchCV(Pipeline)` over `5 x 30` grid | `alpha = 0.0329–0.0621`, `l1_ratio = 0.1–0.9`; top wt `log_tv_vol` | Global linear effects; no conditional heterogeneity |
| **`G3_GPR_Geom`** | $\mu(x_*) = \mu_y + \sigma_y k_*^T(K+\sigma_n^2 I)^{-1} y_{\mathrm{norm}}$ | Rasmussen & Williams (2006) isotropic `Constant * Matern(1.5) + White` | Scikit-learn | Exact log marginal likelihood (`n_restarts=5`) | Length scale `9.31–31.3`, `sigma_n^2 = 0.364–0.467`, `LML -137.6 to -145.0` | Posterior `sd` reflects Gaussian homoskedastic noise only |

Exact per-fold fitted constants and feature standardization vectors are exported in [geometry-baseline-fold-parameters.csv](../evaluation/geometry-baseline-fold-parameters.csv).

---

## 5. Independent Reproduction and Benchmark Performance

### 5.1 Verification Against Frozen December 16 Artifacts

Re-running all models independently from [patient_feature_inventory_142.csv](../datasets/patient_feature_inventory_142.csv) via [reproduce_geometry_baselines.py](../scripts/reproduce_geometry_baselines.py) reproduced all **`10` core models plus `5` appendix classical models (`30/30` comparisons across both `classical_v2_oof_142.csv` and `phase2_master_oof_142.csv`) within `1.54e-13 Gy`** on `MAE`, `RMSE`, `MedAE`, `R^2`, mean bias, and individual Fold `0–4` MAEs ([geometry-baseline-reproduction-comparison.csv](../evaluation/geometry-baseline-reproduction-comparison.csv)).

| Reproduced Model | Stored = Repro MAE (Gy) | Bias (Gy) | Fold `0..4` MAEs (Gy) | Max `|Diff|` vs Stored OOF | Exact Match (`<1e-6`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`B0_Median`** | `0.758407` | `-0.2793` | `0.7856 / 0.7621 / 0.9042 / 0.6360 / 0.7031` | `0.00e+00` | `True` |
| **`B1a_Linear_DistOnly`** | `0.783536` | `+0.0016` | `0.7602 / 0.8311 / 0.8097 / 0.7502 / 0.7655` | `4.44e-16` | `True` |
| **`B1_Linear_Dist_Rx`** | `0.790832` | `-0.0029` | `0.7656 / 0.8655 / 0.8124 / 0.7379 / 0.7709` | `8.88e-16` | `True` |
| **`B2_Wang2020_OVH50`** | `0.749258` | `-0.0067` | `0.6993 / 0.7974 / 0.8016 / 0.7383 / 0.7098` | `8.88e-16` | `True` |
| **`B2b_Wang2020_OVH50_NormRx`** | `0.746667` | `-0.0059` | `0.6941 / 0.8142 / 0.7981 / 0.7101 / 0.7163` | `8.88e-16` | `True` |
| **`B3_Falloff_Curve`** | `0.720170` | `-0.1154` | `0.6864 / 0.8150 / 0.7941 / 0.6652 / 0.6379` | `8.88e-16` | `True` |
| **`G1_Ridge_Geom`** | `0.633117` | `+0.0011` | `0.5932 / 0.6397 / 0.6787 / 0.6269 / 0.6284` | `1.53e-13` | `True` |
| **`G2_ElasticNet_Geom`** | `0.616685` | `+0.0044` | `0.5934 / 0.6349 / 0.6865 / 0.6249 / 0.5439` | `1.78e-15` | `True` |
| **`G2b_ElasticNet_NormRx`** | `0.613404` | `+0.0052` | `0.5925 / 0.6246 / 0.6877 / 0.6225 / 0.5401` | `2.66e-15` | `True` |
| **`G3_GPR_Geom`** | `0.621101` | `+0.0132` | `0.6060 / 0.6017 / 0.6839 / 0.5933 / 0.6219` | `1.54e-13` | `True` |
| *Appendix:* `H_Hybrid_Falloff_ElasticNet` | `0.616267` | `+0.0090` | `0.5958 / 0.6320 / 0.7112 / 0.6107 / 0.5318` | `1.78e-15` | `True` |
| *Appendix:* `G5_LightGBM_Geom` | `0.663416` | `-0.0108` | `0.6471 / 0.6425 / 0.7310 / 0.6092 / 0.6886` | `8.88e-16` | `True` |
| *Appendix:* `G6_HistGBR_Geom` | `0.669815` | `+0.0244` | `0.6182 / 0.6982 / 0.7222 / 0.6383 / 0.6730` | `8.88e-16` | `True` |
| *Appendix:* `G7_RF_Geom` | `0.697146` | `+0.0210` | `0.6078 / 0.7201 / 0.7639 / 0.7224 / 0.6739` | `8.88e-16` | `True` |
| *Appendix:* `G4_SVR_Geom` | `0.705839` | `+0.0113` | `0.6636 / 0.6581 / 0.8533 / 0.5938 / 0.7636` | `7.99e-15` | `True` |

During independent coding we also quantified two subtle implementation sensitivities that remain informative for small-sample modeling (`n = 113` training points/fold):
1. *Inner-CV scaler placement:* Fitting `StandardScaler` outside `GridSearchCV` rather than inside each inner fold changes `GridSearchCV`-selected `(alpha, l1_ratio)` in folds `0`, `2`, and `4`, shifting pooled `ElasticNet` MAE slightly (`0.6146 vs 0.6167 Gy`). Exact placement inside the pipeline prevents inner-CV scaling leakage.
2. *Unshuffled vs shuffled inner 4-fold splits:* Replacing sklearn's default unshuffled `cv=4` (`ID-sorted` inner blocks) with `KFold(4, shuffle=True, random_state=42)` shifts `G1_Ridge` MAE from `0.6331` to `0.6212 Gy` and `G2_ElasticNet` from `0.6167` to `0.6218 Gy`. Both shifts reflect flat hyperparameter landscapes across correlated geometric features at `n = 142`.

### 5.2 Complete Pooled Out-of-Fold Quantitative Comparison (`n = 142`)

Table 1 combines all primary frozen baselines with the newly implemented `Petit (2015)`, `Vaniqui (2020)`, and `Wu (2009) / Wang (2020)` historical retrieval extensions evaluated on identical pooled 5-fold OOF predictions ([geometry-baseline-comparison.csv](../evaluation/geometry-baseline-comparison.csv), [geometry-population-falloff-results.csv](../evaluation/geometry-population-falloff-results.csv), [geometry-ovh-retrieval-results.csv](../evaluation/geometry-ovh-retrieval-results.csv), [Fig. 3](#fig-3)).

| Model Family & Identifier | MAE (Gy) | 95% Boot CI | RMSE | MedAE | $R^2$ | Pearson $r$ | Near `<2mm` | Mid `2–4mm` | Far `>=4mm` | `>4 Gy` AUROC | Sens / Spec `@4Gy` | Holm $p$ vs `B1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0_Median`** (Simple constant) | 0.7584 | [0.640, 0.893] | 1.1071 | 0.4561 | -0.0736 | -0.0845 | 1.0320 | 0.5070 | 0.5071 | 0.4587 | 0.000 / 1.000 | 0.4384 |
| **`B1a_Linear_DistOnly`** (`min_dist`) | 0.7835 | [0.689, 0.886] | 1.0007 | 0.6644 | 0.1230 | 0.3510 | 1.0226 | 0.5730 | 0.5449 | 0.7991 | 0.000 / 1.000 | 0.2105 |
| **`B1_Linear_Dist_Rx`** (`min_dist + rx`) | 0.7908 | [0.699, 0.890] | 1.0017 | 0.6663 | 0.1212 | 0.3497 | 1.0126 | 0.5912 | 0.5785 | 0.8133 | 0.000 / 1.000 | N/A |
| **`Retrieval_Wang_VolShape_k1`** (`Vol+Shape`) | 0.9790 | [0.837, 1.147] | 1.3616 | 0.5854 | -0.6239 | 0.0879 | 1.3022 | 0.6542 | 0.7398 | 0.5660 | 0.192 / 0.836 | N/A |
| **`Retrieval_Wang_VolShape_k5`** (`Vol+Shape`) | 0.8042 | [0.688, 0.942] | 1.1203 | 0.5842 | -0.0994 | 0.1417 | 1.0631 | 0.4936 | 0.7176 | 0.5431 | 0.039 / 0.957 | N/A |
| **`Retrieval_Wu_OVHCurve_k10`** (`OVH 1..10mm`) | 0.7899 | [0.682, 0.900] | 1.0375 | 0.6332 | 0.0571 | 0.3097 | 1.0059 | 0.6259 | 0.5199 | 0.6979 | 0.192 / 0.948 | N/A |
| **`Vaniqui_PopMedian_NormRx_1mm`** (`P50` curve) | 0.7508 | [0.655, 0.855] | 0.9708 | 0.6344 | 0.1745 | 0.4386 | 1.0014 | 0.4953 | 0.5731 | 0.8173 | 0.154 / 0.966 | N/A |
| **`B2_Wang2020_OVH50`** (`d_50%` power law) | 0.7493 | [0.655, 0.853] | 0.9691 | 0.6133 | 0.1775 | 0.4213 | 1.0210 | 0.4993 | 0.4999 | 0.7981 | 0.115 / 0.966 | 0.0739 |
| **`B2b_Wang2020_OVH50_NormRx`** | 0.7467 | [0.652, 0.845] | 0.9628 | 0.5738 | 0.1880 | 0.4336 | 0.9930 | 0.5246 | 0.5112 | 0.8084 | 0.115 / 0.966 | 0.0600 |
| **`Petit_PopMean_NormRx_05mm`** (`0.5mm` bins) | 0.7332 | [0.640, 0.837] | 0.9555 | 0.5806 | 0.2004 | 0.4601 | 0.9851 | 0.4930 | 0.5201 | 0.8193 | 0.346 / 0.957 | N/A |
| **`B3_Falloff_Curve`** (bi-exp 5-quantile) | 0.7202 | [0.624, 0.825] | 0.9578 | 0.5625 | 0.1964 | 0.4562 | 0.9521 | 0.5030 | 0.5155 | 0.8186 | 0.077 / 0.966 | 0.0600 |
| **`Retrieval_Wu_OVH_DTH_Vol_k10`** | 0.6441 | [0.550, 0.745] | 0.8857 | 0.5097 | 0.3130 | 0.5600 | 0.8813 | 0.4428 | 0.3912 | 0.7987 | 0.308 / 0.914 | N/A |
| **`G1_Ridge_Geom`** (19 features) | 0.6331 | [0.540, 0.734] | 0.8717 | 0.4270 | 0.3345 | 0.5841 | 0.9072 | 0.3942 | 0.3543 | 0.8554 | 0.346 / 0.940 | 0.00054 |
| **`G3_GPR_Geom`** (19 features, Matérn 3/2) | 0.6211 | [0.525, 0.722] | 0.8606 | 0.4105 | 0.3513 | 0.5940 | 0.9015 | 0.3721 | 0.3454 | 0.8561 | 0.346 / 0.922 | 0.000064 |
| **`G2_ElasticNet_Geom`** (19 features) | 0.6167 | [0.523, 0.717] | 0.8534 | 0.4324 | 0.3622 | 0.6033 | 0.8773 | 0.3779 | 0.3757 | 0.8591 | 0.346 / 0.948 | 0.000038 |
| **`G2b_ElasticNet_NormRx`** (`Dmean/Rx * Rx`) | 0.6134 | [0.522, 0.712] | 0.8485 | 0.4449 | 0.3695 | 0.6088 | 0.8773 | 0.3731 | 0.3663 | 0.8597 | 0.385 / 0.948 | 0.000040 |
| **`Cum_5_Rx+MinDist+DTH+OVH+Vol`** (14 feat., fixed inspection) | 0.6002 | [0.509, 0.694] | 0.8319 | 0.3993 | 0.3939 | 0.6280 | 0.8369 | 0.4167 | 0.3119 | 0.8677 | 0.385 / 0.948 | N/A |
| **`Nested_Cum_Selector_ENet`** (strict inner subset selection) | 0.6350 | [0.538, 0.733] | 0.8804 | 0.4268 | 0.3210 | 0.5728 | 0.9101 | 0.4041 | 0.3363 | 0.8471 | 0.346 / 0.940 | 0.00099 |

Key empirical insights across model families:
- **Exact empirical calibration of `Vaniqui` & `Wang` regimes:** `Vaniqui_PopMedian_NormRx_1mm` achieves `0.7508 Gy` (`50.0%` exact empirical coverage of actual doses inside its held-out `[P25, P75]` bandwidth), while `Petit_PopMean_NormRx` narrows error slightly (`0.7332–0.7366 Gy`, `p = 0.038` vs `B1`, `p = 0.001` worse than `G2`). Across Wang et al.'s regime split, `dth_p50_mm <= 3.3 mm` (`n = 38`) exhibits higher errors across all methods (`Wang = 1.1737 Gy`, `Vaniqui = 1.1229 Gy`, `Falloff = 1.0790 Gy`, `G2 = 1.0075 Gy`) than `dth_p50_mm > 3.3 mm` (`n = 104`: `Wang = 0.5942 Gy`, `G2 = 0.4739 Gy`). Multi-feature regression therefore outperforms Wang's power law in *both* proximity zones.
- **Why OVH retrieval lags without tumour volume:** `Wang Vol+Shape` retrieval fails (`0.9790 Gy`, $R^2 = -0.62$) because matched-volume targets can sit millimeters closer or farther from the cochlea; `Wu OVHCurve` (`0.7899 Gy` at `k = 10`) improves when volume and DTH quantiles join (`Wu_OVH_DTH_Vol_k10 = 0.6441 Gy`, within Wilcoxon noise `p = 0.325` of `G2`), yet still trails regularized regression slightly due to sparse `n = 113` local neighborhood density.
- **Binary `> 4 Gy` threshold behavior:** While `G2` raises `> 4 Gy` ranking discrimination (`AUROC = 0.859`, `AUPRC = 0.547`) well above `B0` (`0.459`) and `B1` (`0.813`), direct thresholding of point predictions at `4.0 Gy` catches only `9/26` positive cases (`sens = 34.6%`, `spec = 94.8%`) because conditional-mean regression shrinks predictions toward the `3.13 Gy` cohort mean under irreducible plan variance. Screening applications therefore require lower probability/quantile thresholds rather than hard `y_hat >= 4.0 Gy` cuts.

<a id="fig-3"></a>
![Geometry baseline ladder and empirical dose-distance curves](../visualization/figures_geometry_baseline/fig3_baseline_model_ladder_and_falloff.png)
*Figure 3. (A) Pooled 5-fold OOF MAE ± 95% bootstrap CIs across simple references, 1D curves, population dose–distance models, historical retrieval, and multi-feature regularized baselines. (B) Fold-0 `Vaniqui` P25–P75 interquartile band, `Vaniqui P50`, `Wang` power law, and bi-exponential falloff curve over actual held-out patients, showing vertical size/geometry scatter across `d50%`.*

---

## 6. Mechanistic Discovery: Why Tumour Volume + OVH Drive Accuracy

### 6.1 Nested 7-Group Forward & Leave-One-Group-Out Ablations

Partitioning all `19` baseline features into 7 distinct clinical/geometric groups (`Rx`, `MinDist`, `DTH`, `OVH`, `Vol`, `Morph`, `Dir`) under nested 4-fold inner tuning ([geometry-feature-group-ablation.csv](../evaluation/geometry-feature-group-ablation.csv), [Fig. 4](#fig-4)) isolates the exact source of predictive gain:

| Ablation Path | Group(s) Included | `n` Feat | MAE (Gy) | $R^2$ | `Delta vs Full 19` (Wilcoxon $p$) |
| :--- | :--- | ---: | :---: | :---: | :---: |
| Single group best | `Single_OVH` / `Single_Dir` | 5 / 4 | `0.7345 / 0.7418` | `0.1665 / 0.1609` | `+0.1179` (`p=0.00053`) |
| Single `Vol` or `MinDist` | `Single_Vol` / `Single_MinDist` | 2 / 2 | `0.7705 / 0.7628` | `0.0438 / 0.1311` | `+0.1538 / +0.1461` |
| Forward Step 1–4 | `Rx + MinDist + DTH + OVH` (no volume) | 12 | **`0.7498`** | `0.1582` | `+0.1331` (`p=8.8e-5`) |
| **Forward Step 5 (`+Vol`)** | **`+ log_tv_vol_cc + cochlea_vol_cc`** | **14** | **`0.6002`** | **`0.3939`** | **`-0.0165`** (`p=0.183`) |
| Forward Step 6–7 | `+ tv_elongation` -> Full 19 (`+ Dir`) | 15 -> 19 | `0.6232 -> 0.6167` | `0.3335 -> 0.3622` | `0.0000` (baseline) |
| **LOGO worst drop** | **Drop `Vol` from Full 19** | **17** | **`0.6914`** | **`0.2366`** | **`+0.0747` (`p=0.00038`)** |
| LOGO other drops | Drop `OVH` / `Rx` / `Dir` / `DTH` / `MinDist` | 14–18 | `0.6282 / 0.6233 / 0.6232 / 0.6216 / 0.6132` | `0.334–0.374` | `+0.0115` to `-0.0035` (ns) |
| LOGO morphology | Drop `tv_elongation` | 18 | `0.6026` | `0.3988` | `-0.0141` (`p=0.181`) |

Adding all DTH and OVH proximity descriptors without target size (`Cum_4 = 0.7498 Gy`) stalls at the exact `0.72–0.75 Gy` ceiling shared by `Wang 2020`, `Petit 2015`, `Vaniqui 2020`, `Landers 1D SVDL`, and `B3`. Adding `Vol` immediately cuts MAE by **`-0.1496 Gy` to `0.6002 Gy`** (paired Wilcoxon `p = 5.1e-5`), while removing `Vol` causes the sole statistically significant degradation across the 7-test Holm-adjusted LOGO family (`+0.0747 Gy`, raw `p = 0.00038`, Holm `p = 0.00267`). Crucially, when automated cumulative subset selection (`Cum_1..7`) is repeated strictly inside each outer training fold (`Nested_Cum_Selector_ENet`), folds pick `Cum_5` (Folds 0, 2), `Cum_6_+Morph` (Folds 3, 4), and `Cum_7_Full19` (Fold 1), giving `MAE = 0.6350 Gy` (`95% CI [0.538, 0.733]`). Similarly, a minimal `4`-feature baseline (`Compact_4Feat`: `rx_gy`, `min_dist_mm`, `log_tv_vol_cc`, `cochlea_vol_cc`) reaches `0.6468 Gy` (`R^2 = 0.333`), confirming that tumour/cochlea volumes and proximity explain the bulk of classical linear signal without claiming that other descriptors carry no signal. Frozen `G2` (`0.6167 Gy`), `G2b` (`0.6134 Gy`), `G3` (`0.6211 Gy`), and leak-free cross-fitted `H_CrossFit` (`0.6132 Gy`) remain the un-selected canonical benchmarks for downstream neural comparisons.

### 6.2 Physical Explanation and Standardized Weights

Across all 5 outer folds of `G2_ElasticNet_Geom`, the largest standardized weight falls consistently on **`log_tv_vol_cc` (`+0.571 +/- 0.037 Gy` per SD)**, followed by proximal OVH overlap (`ovh_3mm: +0.233 +/- 0.060`, `ovh_1mm: +0.215 +/- 0.123`), `dth_p10_mm` (`-0.204 +/- 0.115`), `rx_gy` (`+0.157 +/- 0.032`), `dth_std_mm` (`+0.123 +/- 0.079`), and negative `cochlea_vol_cc` (`-0.112 +/- 0.040`). In Gamma Knife radiosurgery, larger targets require broader composite collimator fields and shallower radial falloff (`Shin et al., 2026` `dDGI vs TV r = 0.885`), so at any fixed boundary distance `d`, a large tumour irradiates the cochlea more heavily than a compact focal lesion. Larger cochleas also spread farther away from a steep gradient peak, lowering their spatial volume-average (`-0.11 Gy/SD`).

### 6.3 Measurement Sensitivity Checks and Coherent `v2` Re-Extraction

Testing measurement variations inside the identical nested Elastic Net and GPR protocols quantifies exact geometric sensitivity ([geometry-audit-v2-coherent-comparison.csv](../evaluation/geometry-audit-v2-coherent-comparison.csv), [geometry-audit-v2-vsseg236-full.csv](../evaluation/geometry-audit-v2-vsseg236-full.csv)):
- **Coherent `v2` Signed 3D EDT + IBSI mesh table (`Sens_Coherent_v2_SignedEDT_IBSI_ENet`):** Replacing mixed legacy polygon distances/voxel counts cleanly with coherent voxel-mask Signed EDT + IBSI mesh features (`datasets/geometry_features_v2_coherent_edt_ibsi_142.csv`) yields `G3_GPR_Geom = 0.6241 Gy` (`+0.0030 Gy` vs `v1`), `G2b = 0.6263 Gy` (`+0.0129 Gy`), and `G2 = 0.6327 Gy` (`+0.0160 Gy`; `v2_G2b vs v2_B1` delta `-0.1673 Gy`, Holm `p = 5.3e-5`). Crucially, coherent voxel-mask EDT eliminates the stray `0.0083 mm^2` zero-voxel `tv` polygon artifact (`poly[6]`) on `VS-SEG-009` (`v1 min_dist = 0.0420 mm -> v2 EDT = 2.3916 mm`, cutting `VS-SEG-009` error from `0.7937` to `0.5385 Gy` in `G2` and `0.3089 Gy` in `G3`).
- **Coherent `v2` Extended IBSI shape (`+tv_flatness, tv_max3d_diam_ibsi_mm, tv_sphericity_ibsi, tv_lateral_lobe_frac`):** `MAE = 0.6071 Gy`, $R^2 = 0.3806$ (using true IBSI `L0JK` rather than bounding-box `tv_max_diam_mm`).
- **Matched `0.25 mm` sub-voxel cochlea dose endpoint ([geometry-audit-v2-subvoxel-target-sensitivity.csv](../evaluation/geometry-audit-v2-subvoxel-target-sensitivity.csv)):** Retraining models directly on deduplicated `subvoxel_025_dmean_gy` shifts `G2` from `0.6167` to `0.6124 Gy` (`-0.0043 Gy`), `G2b` to `0.6094 Gy`, and `G3` to `0.6154 Gy`.
- **`VS-SEG-236` full raw-DICOM re-extraction ([geometry-audit-v2-vsseg236-full.csv](../evaluation/geometry-audit-v2-vsseg236-full.csv)):** Re-extracting all cochlea-dependent features and target dose directly from DICOM for `Cochlea_c` (`2.2602 Gy`, `0.0439 cc` v1 / `0.0412 cc` v2) and `Cochlea_d` (`2.5283 Gy`, `0.0409 cc` v1 / `0.0383 cc` v2) shifts cohort OOF MAE across `B1..G3` in both `v1` and `v2` by at most `0.00128 Gy`.

<a id="fig-4"></a>
![Feature-group ablation and ElasticNet standardized weights](../visualization/figures_geometry_baseline/fig4_feature_group_ablation_and_weights.png)
*Figure 4. (A) Cumulative nested Elastic Net OOF trajectory highlighting the `-0.150 Gy` MAE reduction upon adding target and cochlea volumes (`+Vol`). (B) Leave-one-group-out degradation (`LOGO`). (C) Mean ± SD standardized Fold 0–4 Elastic Net regression weights.*

---

## 7. Worked Numerical Patient Examples and QA Interpretation

### 7.1 Step-by-Step Arithmetic Walkthrough: Held-Out `VS-SEG-050` (Fold 1)

`VS-SEG-050` is a right-sided vestibular schwannoma (`Fold 1`, `Rx = 13.0 Gy`, `tv_vol_cc = 4.3940 cc`, `cochlea_vol_cc = 0.0419 cc`, `min_dist_mm = 1.7843 mm`, `dth_p50_mm = 4.2706 mm`) whose clinical plan delivered **`co_dmean_gy = 6.4036 Gy`** (`plastimatch = 6.4036 Gy`, `sub-voxel 0.25 mm = 6.3677 Gy`, `T2 native = 6.5047 Gy`). All predictions below come strictly from Fold 1 models trained on the remaining `113` patients (`Fold != 1`):

1. **Simple, 1D Curve, Population, and Retrieval Baselines:**
   - `B0_Median`: training median = **`2.8526 Gy`** (`|err| = 3.5510 Gy`).
   - `B1a_Linear_DistOnly`: $3.6631 - 0.2126(1.7843) =$ **`3.2837 Gy`** (`|err| = 3.1198 Gy`).
   - `B1_Linear_Dist_Rx`: $-1.4015 - 0.2219(1.7843) + 0.3954(13.0) =$ **`3.3431 Gy`** (`|err| = 3.0605 Gy`).
   - `B2_Wang2020_OVH50`: $5.6185 \cdot (4.2706)^{-1.5037} + 2.3391 =$ **`2.9723 Gy`** (`|err| = 3.4313 Gy`).
   - `B3_Falloff_Curve`: evaluating $a e^{-k_1 d} + b e^{-k_2 d}$ (`1.150, 1.1335, 0.2066, 0.00253`) at DTH quantiles `[2.643, 3.310, 4.271, 5.059, 5.577 mm]` gives `[0.2620, 0.2318, 0.2134, 0.2077, 0.2054]` -> mean `0.2238 x 13.0 =` **`2.9092 Gy`** (`|err| = 3.4943 Gy`).
   - `Petit_PopMean_NormRx_1mm` & `Vaniqui_PopMedian_NormRx_1mm`: **`3.0043 Gy`** and **`2.9250 Gy`** (`[P25, P75] = [2.4550, 3.5570] Gy`).
   - `Retrieval_Wu_OVH_DTH_Vol_k3`: top match in Fold 1 training is `VS-SEG-006` (`actual = 3.0969 Gy`); weighted top-3 mean (`VS-SEG-006`, `VS-SEG-187`, `VS-SEG-024`) = **`3.6661 Gy`**, whereas `Wang Vol+Shape k=1` retrieves distant lesion `VS-SEG-127` (`min_dist = 6.97 mm`, `2.53 Gy`) ([Fig. 6C](#fig-6)).
2. **Multi-Feature Kernel & Regularized Regression (`G3_GPR_Geom` and `G2_ElasticNet_Geom`):**
   - `G3_GPR_Geom` (Fold 1 fitted kernel $3.1^2 \cdot \mathrm{Mat\acute{e}rn}(l=23.7, \nu=1.5) + \mathrm{White}(0.458)$):
     $$\hat{y} = \mu_y + \sigma_y \sum_{i=1}^{113} \alpha_i k(x_*, x_i) = 3.1274 + 1.0397(0.6452) = \mathbf{3.7982\text{ Gy}} \quad (\sigma_{\mathrm{GP}} = 0.7597\text{ Gy},\ |\mathrm{err}| = 2.6054\text{ Gy})$$
   - `G2_ElasticNet_Geom` (Fold 1 `alpha = 0.0621, l1_ratio = 0.1`): using exact training mean $\mu_j$, SD $\sigma_j$, and coefficient $w_j$ from [geometry-vsseg050-worked-terms.csv](../evaluation/geometry-vsseg050-worked-terms.csv) ([Fig. 5C](#fig-5)):
     $$\hat{y} = 3.1274 + \underbrace{0.5340\left(\frac{1.6853 - 0.9635}{0.5888}\right)}_{+0.6546\,(\text{log\_tv\_vol})} + \underbrace{0.1814(-1.0466)}_{-0.1898\,(\text{rel\_ap})} + \underbrace{0.1126(+1.4299)}_{+0.1610\,(\text{dth\_std})} + \underbrace{0.3029(-0.3077)}_{-0.0932\,(\text{ovh\_1mm})} + \cdots = \mathbf{3.8551\text{ Gy}} \quad (|\mathrm{err}| = 2.5485\text{ Gy})$$
   Notice why `G2` (`3.8551 Gy`) and `G3` (`3.7982 Gy`) climb ~`+0.90 Gy` above 1D curves (`2.91–2.97 Gy`): `VS-SEG-050` is a large `4.39 cc` tumour (`+0.655 Gy` size adjustment). Yet actual `6.4036 Gy` still sits **`+2.5485 Gy`** above expected reference, and well above Vaniqui's `P75` upper band (`3.557 Gy`), making `VS-SEG-050` a textbook retrospective QA flag for physics plan review.

### 7.2 Summary Across All Eight Representative Cases

Table 2 compares held-out predictions across all eight representative patients ([geometry-baseline-representative-cases.csv](../evaluation/geometry-baseline-representative-cases.csv)).

| Patient & Role | `min_dist` / `TV` | Actual `Dmean` (`Subvox`) | `B1` | `B2` (`Wang`) | `Vaniqui` `[P25–P75]` | `Wu k=3` | `G3 GPR` | `G2 ENet` | `Actual - G2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`VS-SEG-124`** (High accuracy `<4 mm`) | `2.12 mm` / `1.33 cc` | **`2.939`** (`2.936`) | 3.206 | 3.065 | `3.007` `[2.38–3.77]` | 2.919 | 2.806 | **`2.939`** | **`-0.0002 Gy`** |
| **`VS-SEG-116`** (Typical median error) | `2.30 mm` / `0.95 cc` | **`2.189`** (`2.224`) | 3.205 | 3.028 | `2.964` `[2.36–3.62]` | 3.310 | 2.369 | **`2.622`** | **`-0.432 Gy`** |
| **`VS-SEG-236`** (Dual `Cochlea_c\|d` ROI) | `1.88 mm` / `0.65 cc` | **`2.362`** (`2.395`) | 3.285 | 3.035 | `2.996` `[2.40–3.66]` | 2.877 | 2.795 | **`2.690`** | **`-0.328 Gy`** |
| **`VS-SEG-234`** (Max `1.5mm` snap `10.78->7.19 cc`) | `7.65 mm` / `10.78 cc` | **`3.271`** (`3.275`) | 1.647 | 2.509 | `2.195` `[1.71–2.49]` | 2.664 | 2.781 | **`2.400`** | **`+0.871 Gy`** |
| **`VS-SEG-050`** (Primary worked walkthrough) | `1.78 mm` / `4.39 cc` | **`6.404`** (`6.368`) | 3.343 | 2.972 | `2.925` `[2.46–3.56]` | 3.666 | 3.798 | **`3.855`** | **`+2.548 Gy`** |
| **`VS-SEG-012`** (Highest positive residual) | `0.96 mm` / `1.54 cc` | **`6.664`** (`6.601`) | 3.526 | 3.898 | `3.944` `[3.47–4.91]` | 4.555 | 4.185 | **`3.960`** | **`+2.704 Gy`** |
| **`VS-SEG-128`** (`0.032 mm` overlap + `T1/T2` shift) | `0.03 mm` / `0.49 cc` | **`6.926`** (`6.851`) | 3.717 | 4.687 | `4.784` `[3.99–6.44]` | 4.188 | 3.845 | **`4.067`** | **`+2.859 Gy`** |
| **`VS-SEG-101`** (Lowest negative residual) | `0.31 mm` / `0.20 cc` | **`2.422`** (`2.451`) | 3.719 | 4.323 | `4.351` `[3.60–5.44]` | 4.418 | 4.718 | **`4.706`** | **`-2.284 Gy`** |

Note `VS-SEG-101` (`0.20 cc`, `0.31 mm` gap, `actual = 2.422 Gy` vs expected `4.706 Gy`): a very small lesion abutting the cochlea allowed an experienced planner to block lateral shots sharply, achieving extreme cochlear sparing that historical regression on `142` heterogeneous plans cannot distinguish from clinical trade-off variation without explicit planning goals. Similarly, `VS-SEG-234` (`10.78 cc`, `7.65 mm` away, `actual = 3.271 Gy`) proves why `B1` fails at large distances (`1.647 Gy`) while `G3_GPR` (`2.781 Gy`) and `G2` (`2.400 Gy`) adjust upward for the large tumour's shallow falloff.

<a id="fig-5"></a>
![OOF parity, regime MAE comparison, and VS-SEG-050 worked terms](../visualization/figures_geometry_baseline/fig5_error_calibration_and_worked_vsseg050.png)
*Figure 5. (A) Predicted vs planned `Dmean` across `B1` and `G2_ElasticNet_Geom` with `4 Gy` quadrants and labeled representative patients. (B) Subgroup MAE across `Near (<2 mm)`, `Mid (2–4 mm)`, and `Far (>=4 mm)` distance bins. (C) Exact Fold-1 additive term breakdown for held-out `VS-SEG-050` (`3.855 Gy` predicted vs `6.404 Gy` actual).*

---

## 8. Shared Team Benchmark Protocol and Limitations

All executable code, manifest checksums ([geometry-benchmark-manifest.json](../evaluation/geometry-benchmark-manifest.json)), a 5-patient smoke-test fixture spanning all folds ([geometry-baseline-smoke-5patients.csv](../evaluation/geometry-baseline-smoke-5patients.csv)), and step-by-step team rules for Bobby and Lee are documented in [geometry-baseline-reproduction-instructions.md](geometry-baseline-reproduction-instructions.md) and verified interactively in [notebooks/geometry_baseline_reproduction.ipynb](../notebooks/geometry_baseline_reproduction.ipynb).

### Recommended Shared Baseline Hierarchy

1. **Naive baseline:** `B0_Median` (`0.7584 Gy`) as the constant-prediction sanity check.
2. **Clinical proximity reference:** `B1_Linear_Dist_Rx` (`0.7908 Gy`) and `B3_Falloff_Curve` (`0.7202 Gy`).
3. **Closest literature references:** `B2_Wang2020_OVH50` (`0.7493 Gy`), `Vaniqui_PopMedian_NormRx_1mm` (`0.7508 Gy`, with `[P25, P75]` empirical band), `Petit_PopMean_NormRx_05mm` (`0.7332 Gy`), and `Landers_SVDL_VoxelMedian_NormRx_1mm` (`0.7303 Gy`).
4. **Interpretable similarity baseline:** `Retrieval_Wu_OVH_DTH_Vol_NestedK` (`0.6570 Gy`, inner-LOO tuned $k$; fixed `k10 = 0.6441 Gy`), which pairs each prediction with named historical clinical plans (`top1_neighbor`) for QA inspection.
5. **Primary strong tabular geometry benchmarks:** On frozen `v1` features across folds `0..4`, **`G2_ElasticNet_Geom`** (`0.6167 Gy`, AUROC `0.8591`), **`G2b_ElasticNet_NormRx`** (`0.6134 Gy`, AUROC `0.8597`), **`G3_GPR_Geom`** (`0.6211 Gy`, AUROC `0.8561`), and leak-free **`H_Hybrid_Falloff_ElasticNet_CrossFit`** (`0.6132 Gy`, `RMSE = 0.8345 Gy`). Under coherent spacing-aware `v2` Signed-EDT + IBSI features (`G2 = 0.6327`, `G2b = 0.6263`, `G3 = 0.6241 Gy`), `VS-SEG-009` polygon-artifact error resolves cleanly. Full acceptance rules and team handoff snippets live in [geometry-baseline-independent-audit-and-acceptance.md](geometry-baseline-independent-audit-and-acceptance.md).

Key limitations of the present benchmark must be noted alongside these results:
- **Clinical variability in ground truth:** Historical plans were delivered during October 2012 – January 2018 (anonymized TCIA DICOM `StudyDate` values were shifted to `1994–1999` per [Shapey et al., 2021](https://doi.org/10.1038/s41597-021-01064-w)) and reflect routine institutional planner preferences rather than Pareto-optimal replans (`Wang 2016`), leaving high residual errors (`0.87–1.02 Gy` MAE) below `min_dist_mm < 2.0 mm` across all tested classical and deep models.
- **Single-institution internal CV (`n = 142`):** Because folds share overlapping training patients, bootstrap CIs (`± 0.095 Gy`) and Wilcoxon tests reflect finite-sample comparisons inside TCIA `VS-SEG` rather than external multi-center validation.
- **Unmodeled clinical hearing-goal trade-offs:** Retrospectively `RTPLAN` headers contain neither clinical audiograms (`Gardner-Robertson` class) nor whether cochlear sparing was prioritized over tumour conformity on an individual patient. That trade-off uncertainty explains `> 2 Gy` outliers like `VS-SEG-101` and `VS-SEG-012`.
