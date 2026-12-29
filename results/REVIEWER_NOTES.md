Written by hand after the run and kept in `REVIEWER_NOTES.md`, which every rebuild copies in. The audit checks every number here against the CSVs too.

**Bottom line (14 subjects: 12 passed the pre-specified gate, sub-04 and sub-13 the relaxed one)**
- **SEEG vs scalp** (a pre-specified test): no reliable difference. All 14: 0.464 vs 0.436 (+0.028, SEEG higher in 9/14, p = 0.1726). Pre-specified 12: +0.014 (p = 0.5186).
- **Matched channels** (a pre-specified test): the gap is essentially zero (+0.003, p = 0.9032; pre-specified 12: −0.002).
- **Scalp + SEEG vs scalp:** higher in 12/14 subjects (+0.038, p = 0.0245). Treat this as suggestive, not established, for three reasons:
  - it wasn't one of the two pre-specified tests;
  - it depends on the two subjects added after the full run (p = 0.0640 without them);
  - it doesn't survive a Bonferroni correction across the four comparisons (threshold 0.05/4).
- **Translator:** decodes worse than scalp (−0.033, higher in only 2/14, p = 0.0092). This holds with or without the two added subjects and survives the correction. Its predictions still track real SEEG band power better than the shuffled baseline in 14/14 subjects (r 0.227 vs 0.060). A linear translator can't add information beyond the scalp signal, and here it loses some.
- **Post-error leak:** real but small. Rerunning the main analysis without post-error trials leaves all four group comparisons where they were. It does remove the above-chance result for sub-08 (SEEG, scalp + SEEG) and sub-12 (scalp, scalp + SEEG); see the next section.

**Post-error trials (two analyses added after the full run, at your request)**
- **The SEEG classifiers treat post-error trials differently.** SetSize-4 trials right after an error are predicted as 4 more often than other SetSize-4 trials: SEEG 0.610 vs 0.536 (p = 0.0084), scalp + SEEG 0.657 vs 0.550 (p = 0.0028). Scalp shows no clear difference (0.542 vs 0.513, p = 0.3329).
- **Without post-error trials, every group conclusion stands.** The main analysis was rerun on 2572 of 2837 trials, with the folds held fixed and the permutation tests included. Main → without:
  - SEEG − scalp 0.028 → 0.027 (p = 0.1726 → 0.1873); matched SEEG − scalp 0.003 → 0.007 (p = 0.9032 → 0.8552);
  - scalp + SEEG − scalp 0.038 → 0.041 (p = 0.0245 → 0.0107); translated − scalp −0.033 → −0.034 (p = 0.0092 → 0.0134);
  - every model loses about a point: scalp 0.436 → 0.427, SEEG 0.464 → 0.454, scalp + SEEG 0.474 → 0.468.
  - One wrinkle at the Bonferroni line (0.05/4): scalp + SEEG − scalp moves below it and translated − scalp moves just above it. Both moves are small, so neither conclusion should hinge on which side of the line it lands.
- **Per subject, five above-chance results are lost and none gained** (within-session test; scalp 9/14 → 8/14, SEEG 11/14 → 9/14, scalp + SEEG 12/14 → 10/14):
  - **sub-08 SEEG** 0.443 → 0.314 (p = 0.0299 → 0.5622) and **scalp + SEEG** 0.425 → 0.384 (p = 0.0249 → 0.1493): a leak. Removing as many random trials costs far less (matched check p = 0.0099 for both).
  - **sub-12 scalp** 0.399 → 0.341 (p = 0.0149 → 0.3731) and **scalp + SEEG** 0.415 → 0.323 (p = 0.0050 → 0.5522): a leak by the same test (p = 0.0297 and 0.0099).
  - **sub-14 SEEG** 0.418 → 0.390 (p = 0.0100 → 0.0746): borderline. sub-14 loses 43 trials, the most of any subject, and 15 of them count as post-error only because they follow a placeholder row (counted from the events files). Its drop sits at the edge of what random removal does (p = 0.0594).
  - Read the main results for these five as partly carried by post-error trials.
- **The pre-specified analysis stays primary.** Your brief put post-error trials in the main analysis and asked for the rerun without them as a check. Making that rerun primary now would be a choice made after seeing the results, which the brief rules out, and it would change no group conclusion. Instead, the summary gives the result without post-error trials next to each headline number, and the main table marks with † the five per-subject results that are above chance only with post-error trials.
- **Matched check** (folds fixed; compared with removing as many random trials of the same SetSize from the same sessions): at the group level, removing the post-error trials costs about as much as removing random trials: −0.009 vs −0.010 (scalp), −0.010 vs −0.001 (SEEG), −0.006 vs −0.001 (scalp + SEEG); pooled p = 0.5644 / 0.0792 / 0.1980. 5/42 subject-model cases fall below the random range (about 1.1 expected). Four are the sub-08 and sub-12 cases above; the fifth is sub-01 scalp + SEEG (0.539 → 0.494), which stays above chance.
- **The original post-error red flags, re-read:**
  - **sub-04 SEEG (0.631 → 0.485):** mostly fold redrawing. With the folds held fixed it is 0.585 (−0.046, inside the random range −0.066 to 0.008, p = 0.3267) and still above chance.
  - **sub-08 SEEG (0.443 → 0.314):** real (above).
  - **sub-09 scalp (0.366 → 0.231):** fold redrawing plus small-sample noise. With the folds fixed the change is −0.050, inside the random range (−0.093 to 0.051, p = 0.2673). Its SEEG moved the other way (0.283 → 0.404), which is not the leak direction.
- Only 14 post-error trials are SetSize 6 or 8, too few to tell whether the classifiers simply map "after an error" to "4".

**The two added subjects**
- **sub-13:** SEEG 0.597 vs scalp 0.496. Six sessions, so leave-one-session-out CV, and no red flags. This is the cleaner of the two.
- **sub-04:** SEEG 0.631 vs scalp 0.513, the highest SEEG score in the dataset, but with the weakest evaluation: only two sessions, so the CV is random 5-fold over trials. Its post-error red flag came from redrawn folds (see above).
- **Effect on the group:** both favour SEEG by about 0.1, which doubles the mean SEEG − scalp gap from 0.014 to 0.028. The gap is still not significant.

**Runtime**
- **sub-14** took 37.4 min in the main run, almost all of it permutations, and the macOS power log shows no sleep at the time. The results are valid. Its rerun without post-error trials took 659 s, so the main run's time probably reflects load on the machine then (inferred).
- **sub-05's rerun without post-error trials was repeated.** The laptop went into clamshell sleep during the first attempt (macOS power log, 20:05 to 20:37), which stretched it to 1886 s and tripped the runtime flag. The repeat gave identical results in 29 s. Both attempts are logged (`logs/xpe_all.log`, `logs/xpe_05.log`).
- The two post-error analyses took 10.3 min (matched check) and 43.4 min (rerun) in total.

**How the gate change was handled**
- **Decided on timing alone.** The relaxed rule (at least two of the three events confirmed at p < 0.01 within scalp or within SEEG) was settled from the timing checks before sub-04 and sub-13 were trained. Applied to the stored timing results, it admits exactly those two; sub-10 still fails.
- **No retraining needed.** The 12 subjects that passed the pre-specified gate weren't retrained, because nothing after the gate changed. Instead, the audit re-fits their main models from the cache with the current code, and all 14 trained subjects reproduce exactly. All 15 timing checks also reproduce their stored p-values exactly.
- **Literal full rerun, if wanted:** `python -I results/train.py --subjects all`, about two and a half hours including both post-error analyses; it should give the same numbers.

**Proposals (not applied)**
1. **In a write-up, report both analyses.** If you'd rather lead with the one without post-error trials, say it was chosen after this run.
2. **FDR correction across subjects** for the per-subject permutation p-values.
3. **A faster permutation implementation**, if the 20-minute budget matters. It must be shown to give identical numbers first.
