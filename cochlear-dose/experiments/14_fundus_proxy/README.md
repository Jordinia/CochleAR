# 14 Fluid cap at the end of the canal (fundus proxy)

**Question.** Cochlear dose is reported to be higher when the tumour fills the end of the hearing canal than when a fluid cap separates them. Does an automatic T2 measure of that cap explain GCAG's Near errors?

**Log.** `docs/research_log/2026-12-21.md`, 18:49 (job 109 smoke test, job 111 blind check, then the test).

**Method.** Find the tumour tip next to the cochlea, measure the bright fluid connected to it within 6 mm on the cochlea side. A blind check (images and proxy for all 142, without reading any errors) came first. Pass rule fixed before the run: Spearman rho > 0 with p < 0.05 against GCAG's error, Near patients with CISS scans.

**Result.** Fail: rho +0.088, p 0.61, n 36. The cap mostly tracks distance (rho +0.43) and says nothing about the dose once distance is known.

**How to run.** Run everything from the `cochlear-dose/` folder (the one with `HANDOFF.md`). SLURM jobs read `PROJECT` (default: the folder you submit from), `ENV_PATH` and `REPO` (default: the folder above `cochlear-dose/`); see `HANDOFF.md`.

```bash
EXTRA_ARGS="--blind-qa" sbatch experiments/14_fundus_proxy/fundus_proxy_check.slurm   # blind check first
sbatch experiments/14_fundus_proxy/fundus_proxy_check.slurm
```

**Outputs (`results/`).** Features, blind QA text and figures, test result, SLURM logs 109 (3-patient smoke test) and 111 (blind check). The QA slice arrays (`qa_slices/`) are on the server only.
