# Experiment notes

My research log for the AIIM Group 4 project (cochlear dose prediction, Gamma Knife).
Claude keeps it with me: it drafts entries in my voice at the end of a chat, and I approve them.

The one test: could someone (usually me, months later) continue the work from these notes alone, without asking me?

## Rules

- One file per day: `YYYY-MM-DD.md`. Several chats on the same day go in as separate entries, each with a time.
- Write it at the end of the chat, not from memory days later.
- Keep failures and dead ends, and say how I know it failed.
- Point to exact files, repo commits, data versions (v1 / v2) and numbers with units.
- Say who said what in plain words ("I asked Claude...", "Jordhie said..."). Mark anything not checked yet as "(not verified yet)".
- Past days are not edited. If something was wrong, add a dated correction under it, like `> Correction (2026-12-20): ...`. Same-day edits are fine.
- Explain abbreviations the first time they show up in a note.

## Entry template

Use the headings that fit. Skip the rest.

```
## HH:MM  <short, specific title>

Who: me (+ Claude, Jordhie, ...)

### Why
<what I'm trying to find out, what prompted this>

### What I did
<what I actually did, files and repo commit, commands or scripts, data version>

### What I found
<results with numbers and units, compared with what I expected; failures and how I know>

### What happened
<details: tables, evidence, explanations>

### Next
<next steps, open questions, ideas (credit who)>
```

## Model glossary

From 2026-12-20 I use the new names in the log. Scripts, columns and output folders still use the old codes, so this maps between them.
"19 geo" = the 19 geometry features (Jordhie's F_GEOM, see 2026-12-20 02:17). Every model also gets Rx (prescription dose).

| New name | Old code | v2 MAE (Gy) |
|---|---|---|
| GCAG: points + 19 geo | GCAG + features (`GCAG_L0_FGEOM`) | 0.572 |
| PointNet: points + 19 geo | B (`B_Points_Rx_FGEOM`, `B_rerun`) | 0.573 |
| PointNet++: points + 19 geo | `pointnet2` (`pred_pointnet2_ens`) | 0.596 |
| PointNet: points + 19 geo + T2 MRI | C2 (`C2_Points_MRI`) | 0.588 |
| Gaussian process (19 geo) | G3 | 0.624 |
| Elastic Net, normalized (19 geo) | G2b | 0.626 |
| Elastic Net (19 geo) | G2 | 0.633 |
| Network: 19 geo only, no points | C0 (`C0_HeadOnly`) | 0.670 |
| GCAG: points only | GCAG points only (`GCAG_L0_Rx`) | 0.696 |
| PointNet: points only | A (`A_Points_Rx`) | 0.706 |
| Analytic dose falloff | B3 | 0.732 |
| OVH model (Wang) | Wang OVH | 0.753 |
| Median guess | B0 | 0.758 |
| Distance + Rx (linear) | B1 | 0.794 |

## Table of contents

| Date | Title |
|---|---|
| [2026-12-18](2026-12-18.md) | Baseline review: Jordhie's baselines, D1/D2 CNN, why MRI didn't help, questions to beat the baseline |
| [2026-12-19](2026-12-19.md) | Syncing up with Lichun (first-guess dose map, water/void map, T1-T2 features, v2); Q1 noise floor + Q3 where G2b's error lives; cochlear aperture lead + server test (no gain with G2b, G3 or interaction); moving to Q5 (DL lit review; short surface-feature test before the Geometric Cross-Attention Graph) |
| [2026-12-20](2026-12-20.md) | Surface-shape test null; PointNet B beats G2b/G3 (ensemble only) and the points are why; clinical rule-out and calibration; GCAG L0 ties B; worries about the DL story and the 19 features; fixed the 2 MRI arm bugs; C2 job 95 crash (missing import); C2 job 96: MRI adds nothing beyond the masks; Q5 step 1: the full dose map is usable as a teaching target (T1 outlines), simple blur guess no better than geometry; Q5 result: full-map U-Net ties on the cochlea number but gives a real dose map; Q5 clinical check: full-map U-Net safely clears 43 patients with no misses; GCAG improved + MRI (job 105): improvements made it worse, MRI adds nothing; GCAG ablation: the tumour summary is what hurts, cochlea-point doses neutral; Lichun's 4 Gy warning on our models: better models don't give a better warning; where the error comes from + what GCAG and PointNet rely on (job 108) |
| [2026-12-21](2026-12-21.md) | Near-cochlea error: little left to win before planning (steep dose falloff + planner choices); Q2: smallest detectable gain is about 0.06 Gy overall, 0.16 to 0.20 Gy in Near and high-dose groups; after-planning plan check flags about 1 in 5 plans, full report, deck corrections; deep research on what else could help GCAG (fundus landmark is the best untested input); hot vs cold plans, GCAG is honest by prediction (regression to the mean), recalibration hurts; fundus proxy probe fails (blind check passed); per-group flag line makes CochleAR flags fair across distance groups; but it is worse for the 4 Gy warning and misses more worse Near plans, so back to the current line; cleaner labels: T2-outline label a bit cleaner but results don't change, keep the official label; worsened-plan test: CochleAR catches 46% of worsened plans still under 4 Gy that a 4 Gy rule can't see (added to the report); PointNet++ no better than PointNet (0.596 vs 0.573 Gy) |
| [2026-12-22](2026-12-22.md) | Reproducibility check of the tidied repo: all exact except PointNet++ and the PointNet + MRI arm (both not bit-exact on GPU; conclusions unchanged) |
