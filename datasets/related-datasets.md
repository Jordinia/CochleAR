---
id: GK-DS-RELATED-2026-11-30
type: dataset-note
course: Artificial Intelligence and Intelligent Medicine
created: 2026-11-30
status: active
tags: [aiim, gamma-knife, dataset, crossmoda]
---

# Related datasets, overlap audit, and what we may/may not touch

All findings `[Verified — Q011 fetches 2026-11-30]` unless marked.

## The overlap that changes experimental design

**crossMoDA 2021 London = the same 242 patients as TCIA Vestibular-Schwannoma-SEG**, re-released in NIfTI with extra cochlea labels (verbatim in crossMoDA docs). Consequences, both directions:

1. **Leakage wall.** Training on TCIA and "externally validating" on crossMoDA London is patient leakage — banned in our protocol ([[../planning/experiment-matrix]]). Any external-validation claim must use a genuinely disjoint cohort or not be made.
2. **Free label upgrade.** crossMoDA adds *both* cochleae (fellow-segmented on hrT2, incl. basal turn + modiolus) as NIfTI for all London patients — TCIA RTSTRUCT annotates a cochlea region in only 148/242 ([[dataset-completeness-audit]]). Zenodo 4662239 / 6504722, no account needed.

**Contralateral-cochlea extension `[Proposed, gate required]`**: our dose-relevant question is ipsilateral, so the TCIA-native 145 strict-cohort remains primary. Use crossMoDA masks only if a geometry spot-check passes (their NIfTI headers are defaced; verify a sample of 10 by mapping crossMoDA cochlea centroid into TCIA T1 space via the native `.tfm` and checking plausible TV–cochlea distances, 3–12 mm). If it passes, optional M-arm gets contralateral cochlea channel on up to 241 pts; if not, drop contralateral metrics and state it. Never mix an unverified mask into conditioning.

## Licensing ledger

| Source | License | Constraint |
|---|---|---|
| TCIA VS-SEG | CC BY 4.0 | cite S01 + TCIA + IDC; fine |
| crossMoDA 2021/2022 Zenodo | metadata CC BY 4.0, description CC BY-NC-SA 4.0 (documented conflict) | course-project use OK with attribution; **flag** before anything redistributable |
| crossMoDA 2023 / UK MC-RC | Synapse registration | not used |
| UK MC-RC on TCIA (`vestibular_schwannoma_mc_rc`) | CC BY | surveillance MRI only, **no dose** — segmentation/pretrain candidate, irrelevant to dose |

## Everything else surveyed (disposition)

| Dataset | Content | Decision |
|---|---|---|
| crossMoDA 2022 Tilburg (+242, Philips 1.5T) | SRS-planning MRI + segs, **no dose released** | Koos-grade CSV usable as stratifier for London; no dose role |
| Sunnybrook GK cohort (S04, 272 plans) | private; authors' data | our work is the public-data counterpart; cite as baseline literature only |
| OpenKBP (head-neck, 180 CT plans) | fractionated IMRT/VMAT, CT | **no** dose transfer (modality + technique mismatch); metric/loss code reference only (S14) |
| Segmentation 2019 / BraTS | brain tumour MRI | wrong anatomy/contrast; no |
| LUND-PROBE (rejected project direction) | correction vectors | not used; decision record in project planning |
| Mouse/human cochlea MR challenges (e.g., MICCAI cochlea segmentation) | temporal bone EX vivo / clinical CT | not domain-matched to GK planning MRI; no |

**Search-honesty note:** novelty/overlap conclusions rest on Exa semantic sweeps logged in [[../references/research-query-log]] (Q003, Q006, Q007, Q009, Q011) — 40-result ceilings, no citation-graph API. "No overlap found" ≠ "no overlap exists"; the London/crossMoDA identity was caught precisely because we checked provenance, not search ranking.

Related: [[tcia-vestibular-schwannoma]] · [[dataset-completeness-audit]]
