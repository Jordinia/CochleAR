# Draft inquiry — Shin et al. 2026 corresponding author

Status: DRAFT ONLY — not sent. Requires Jordhie's explicit authorization before sending.
Target: corresponding author of Shin et al., 2026, Frontiers in Oncology
(doi:10.3389/fonc.2026.1826856). cc: author of Sung & Choi 2018 (KiHoon Sung)
optional — same group (oncosoft.io).

Subject: Question about coordinate/spatial handling in your VS-SEG (TCIA
Vestibular-Schwannoma-SEG) dosimetry analysis

Dear Dr. Shin,

We are reproducing the VS-SEG patient analysis from your 2026 Frontiers in
Oncology paper ("Automated dose-gradient curve and dose-volume histogram
analysis platform...") on the public TCIA Vestibular-Schwannoma-SEG
collection. Our reproduction reaches your cohort size (n=142 with a tumour
alias TV/AN, cochlea, and matched RTDOSE/RTPLAN/RTSTRUCT), but we cannot
reproduce your dosimetric values from the released DICOM geometry:

- Measured TV centroid to 0.6*Dmax hot-region centroid distance: median
  38.8 mm (production-fixed geometry, n=109) and median 60 mm (TV vs hot
  centroid, n=142); only 5 patients under 5 mm.
- Target D95 computed directly at native RTDOSE grid coordinates: median
  0.26 Gy (your Table: median 12.89 Gy, range 8.43-13.86).
- After applying a per-patient rigid translation that moves the dose hot
  centroid onto the TV centroid, D95 medians rise to 11-13 Gy and cochlea
  mean doses to ~2.8 Gy, i.e. statistically consistent with your reported
  values.

Questions:
1. Did your platform (dgi.oncosoft.io) apply any rigid registration or
   offset correction between RTDOSE and the MR/RTSTRUCT reference frame
   for these patients? If so, is the method documented anywhere?
2. Did you use the RTDOSE GridFrameOffsetVector (0004,000C) as-is, or did
   you observe that the released RTDOSE grids are offset relative to the
   structure geometry (e.g., Leksell-frame-referenced dose exports)?
3. Is the platform's DICOM-RT geometry pipeline or any part of the source
   code available for academic review?

Context: this is Leksell Gamma Knife Icon planning data exported without a
stereotactic-to-MR transform in the DICOM headers; we are trying to
establish whether the original dose-to-anatomy relationship is recoverable
from the public release. We are not asking for patient data — only method
clarification.

Thank you,
[signature to be filled by Jordhie]
