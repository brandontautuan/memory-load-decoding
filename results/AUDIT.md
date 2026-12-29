# Final self-audit

Run 2026-12-21 09:02 by `train.py --audit`, re-opening the files on disk.

## a) per_subject.csv trial counts vs the Step 1 log, plus an independent recount from events.tsv

| subject | per_subject.csv (paired/art/SS0/valid/main/4/6/8) | Step 1 log | recount from events.tsv | match |
|---|---|---|---|---|
| sub-01 | 200/24/0/176/163/61/47/55 | 200/24/0/176/163/61/47/55 | 200/24/0/176/163/61/47/55 | OK |
| sub-02 | 339/20/0/319/273/120/78/75 | 339/20/0/319/273/120/78/75 | 339/20/0/319/273/120/78/75 | OK |
| sub-03 | 147/13/0/134/124/43/43/38 | 147/13/0/134/124/43/43/38 | 147/13/0/134/124/43/43/38 | OK |
| sub-04 | 99/5/0/94/89/36/29/24 | 99/5/0/94/89/36/29/24 | 99/5/0/94/89/36/29/24 | OK |
| sub-05 | 150/17/0/133/121/52/40/29 | 150/17/0/133/121/52/40/29 | 150/17/0/133/121/52/40/29 | OK |
| sub-06 | 349/11/0/338/319/140/84/95 | 349/11/0/338/319/140/84/95 | 349/11/0/338/319/140/84/95 | OK |
| sub-07 | 197/11/0/186/177/66/57/54 | 197/11/0/186/177/66/57/54 | 197/11/0/186/177/66/57/54 | OK |
| sub-08 | 200/34/0/166/147/60/45/42 | 200/34/0/166/147/60/45/42 | 200/34/0/166/147/60/45/42 | OK |
| sub-09 | 97/9/0/88/82/27/28/27 | 97/9/0/88/82/27/28/27 | 97/9/0/88/82/27/28/27 | OK |
| sub-10 | 77/0/0/77/66/23/24/19 | 77/0/0/77/66/23/24/19 | 77/0/0/77/66/23/24/19 | OK |
| sub-11 | 300/0/0/300/259/112/65/82 | 300/0/0/300/259/112/65/82 | 300/0/0/300/259/112/65/82 | OK |
| sub-12 | 300/1/1/299/269/116/71/82 | 300/1/1/299/269/116/71/82 | 300/1/1/299/269/116/71/82 | OK |
| sub-13 | 300/5/0/295/288/98/99/91 | 300/5/0/295/288/98/99/91 | 300/5/0/295/288/98/99/91 | OK |
| sub-14 | 398/18/16/380/347/148/104/95 | 398/18/16/380/347/148/104/95 | 398/18/16/380/347/148/104/95 | OK |
| sub-15 | 200/0/0/200/179/83/53/43 | 200/0/0/200/179/83/53/43 | 200/0/0/200/179/83/53/43 | OK |

## b) Outer-fold overlap (from the run, and recomputed independently from the cache)

| subject | scheme | fold sizes test (train) from run | overlap in run | recomputed sizes | recomputed overlap | every trial tested once |
|---|---|---|---|---|---|---|
| sub-01 | LOSO | 42 (121), 45 (118), 37 (126), 39 (124) | 0 | 42 (121), 45 (118), 37 (126), 39 (124) | 0 | yes |
| sub-02 | LOSO | 43 (230), 39 (234), 33 (240), 38 (235), 39 (234), 40 (233), 41 (232) | 0 | 43 (230), 39 (234), 33 (240), 38 (235), 39 (234), 40 (233), 41 (232) | 0 | yes |
| sub-03 | LOSO | 40 (84), 37 (87), 47 (77) | 0 | 40 (84), 37 (87), 47 (77) | 0 | yes |
| sub-04 | StratifiedKFold(5) | 18 (71), 18 (71), 18 (71), 18 (71), 17 (72) | 0 | 18 (71), 18 (71), 18 (71), 18 (71), 17 (72) | 0 | yes |
| sub-05 | LOSO | 40 (81), 38 (83), 43 (78) | 0 | 40 (81), 38 (83), 43 (78) | 0 | yes |
| sub-06 | LOSO | 45 (274), 49 (270), 45 (274), 45 (274), 44 (275), 46 (273), 45 (274) | 0 | 45 (274), 49 (270), 45 (274), 45 (274), 44 (275), 46 (273), 45 (274) | 0 | yes |
| sub-07 | LOSO | 47 (130), 41 (136), 45 (132), 44 (133) | 0 | 47 (130), 41 (136), 45 (132), 44 (133) | 0 | yes |
| sub-08 | LOSO | 29 (118), 40 (107), 38 (109), 40 (107) | 0 | 29 (118), 40 (107), 38 (109), 40 (107) | 0 | yes |
| sub-09 | StratifiedKFold(5) | 17 (65), 17 (65), 16 (66), 16 (66), 16 (66) | 0 | 17 (65), 17 (65), 16 (66), 16 (66), 16 (66) | 0 | yes |
| sub-10 | — | not trained | | | | |
| sub-11 | LOSO | 36 (223), 43 (216), 45 (214), 44 (215), 45 (214), 46 (213) | 0 | 36 (223), 43 (216), 45 (214), 44 (215), 45 (214), 46 (213) | 0 | yes |
| sub-12 | LOSO | 47 (222), 43 (226), 47 (222), 44 (225), 45 (224), 43 (226) | 0 | 47 (222), 43 (226), 47 (222), 44 (225), 45 (224), 43 (226) | 0 | yes |
| sub-13 | LOSO | 45 (243), 48 (240), 50 (238), 48 (240), 49 (239), 48 (240) | 0 | 45 (243), 48 (240), 50 (238), 48 (240), 49 (239), 48 (240) | 0 | yes |
| sub-14 | LOSO | 46 (301), 43 (304), 45 (302), 42 (305), 40 (307), 45 (302), 44 (303), 42 (305) | 0 | 46 (301), 43 (304), 45 (302), 42 (305), 40 (307), 45 (302), 44 (303), 42 (305) | 0 | yes |
| sub-15 | LOSO | 43 (136), 48 (131), 45 (134), 43 (136) | 0 | 43 (136), 48 (131), 45 (134), 43 (136) | 0 | yes |

## c) Permutation null means (chance = 1/3; red-flag line = 5 points)

| subject | within: scalp / SEEG / comb. | global: scalp / SEEG / comb. | flag |
|---|---|---|---|
| sub-01 | 0.365 / 0.365 / 0.361 | 0.333 / 0.330 / 0.329 | ok |
| sub-02 | 0.335 / 0.333 / 0.334 | 0.330 / 0.331 / 0.333 | ok |
| sub-03 | 0.344 / 0.330 / 0.333 | 0.332 / 0.330 / 0.330 | ok |
| sub-04 | 0.325 / 0.327 / 0.326 | 0.322 / 0.327 / 0.323 | ok |
| sub-05 | 0.331 / 0.330 / 0.333 | 0.328 / 0.326 / 0.327 | ok |
| sub-06 | 0.329 / 0.333 / 0.332 | 0.333 / 0.332 / 0.332 | ok |
| sub-07 | 0.330 / 0.315 / 0.319 | 0.334 / 0.330 / 0.332 | ok |
| sub-08 | 0.343 / 0.349 / 0.345 | 0.327 / 0.327 / 0.327 | ok |
| sub-09 | 0.322 / 0.321 / 0.324 | 0.330 / 0.331 / 0.336 | ok |
| sub-11 | 0.328 / 0.319 / 0.327 | 0.330 / 0.339 / 0.334 | ok |
| sub-12 | 0.331 / 0.331 / 0.332 | 0.335 / 0.334 / 0.332 | ok |
| sub-13 | 0.331 / 0.334 / 0.332 | 0.333 / 0.333 / 0.334 | ok |
| sub-14 | 0.344 / 0.338 / 0.342 | 0.332 / 0.335 / 0.332 | ok |
| sub-15 | 0.310 / 0.328 / 0.322 | 0.332 / 0.332 / 0.331 | ok |

Mean over subjects, within-session: scalp 0.333, SEEG 0.332, combined 0.333; global: scalp 0.331, SEEG 0.331, combined 0.331.

## d) Timing check per subject

| subject | verdict | scalp p 1/3/6 s | SEEG p 1/3/6 s | figure exists |
|---|---|---|---|---|
| sub-01 | PASS | 0.001 / 0.001 / 0.001 | 0.288 / 0.252 / 0.547 | True |
| sub-02 | PASS | 0.001 / 0.001 / 0.001 | 0.016 / 0.024 / 0.001 | True |
| sub-03 | PASS | 0.001 / 0.001 / 0.001 | 0.001 / 0.006 / 0.001 | True |
| sub-04 | PASS (relaxed) | 0.002 / 0.544 / 0.001 | 0.001 / 0.584 / 0.001 | True |
| sub-05 | PASS | 0.001 / 0.001 / 0.001 | 0.001 / 0.069 / 0.006 | True |
| sub-06 | PASS | 0.001 / 0.001 / 0.001 | 0.004 / 0.300 / 0.001 | True |
| sub-07 | PASS | 0.001 / 0.001 / 0.001 | 0.034 / 0.499 / 0.018 | True |
| sub-08 | PASS | 0.001 / 0.001 / 0.001 | 0.001 / 0.167 / 0.001 | True |
| sub-09 | PASS | 0.001 / 0.001 / 0.001 | 0.001 / 0.011 / 0.001 | True |
| sub-10 | FAIL | 0.344 / 0.615 / 0.005 | 0.164 / 0.851 / 0.009 | True |
| sub-11 | PASS | 0.001 / 0.001 / 0.001 | 0.010 / 0.002 / 0.001 | True |
| sub-12 | PASS | 0.001 / 0.001 / 0.001 | 0.001 / 0.001 / 0.001 | True |
| sub-13 | PASS (relaxed) | 0.001 / 0.024 / 0.029 | 0.001 / 0.004 / 0.001 | True |
| sub-14 | PASS | 0.001 / 0.001 / 0.001 | 0.001 / 0.215 / 0.001 | True |
| sub-15 | PASS | 0.001 / 0.001 / 0.005 | 0.015 / 0.004 / 0.016 | True |

## e) REPORT.md vs per_subject.csv / group_summary.csv

- table A: 15 rows compared cell by cell with the CSVs: match
- table B: 15 rows compared cell by cell with the CSVs: match
- table C: 15 rows compared cell by cell with the CSVs: match
- table D: 15 rows compared cell by cell with the CSVs: match
- table E: 15 rows compared cell by cell with the CSVs: match
- table G1: 5 rows compared cell by cell with the CSVs: match
- table G2: 4 rows compared cell by cell with the CSVs: match
- table G3: 6 rows compared cell by cell with the CSVs: match
- table G4: 3 rows compared cell by cell with the CSVs: match
- table G5: 4 rows compared cell by cell with the CSVs: match
- table F: 14 rows compared cell by cell with the CSVs: match
- table G6: 3 rows compared cell by cell with the CSVs: match
- table G7: 3 rows compared cell by cell with the CSVs: match
- table H: 14 rows compared cell by cell with the CSVs: match
- table G8: 5 rows compared cell by cell with the CSVs: match
- table G9: 4 rows compared cell by cell with the CSVs: match
- all 1318 decimal numbers in REPORT.md (prose and tables; version strings excluded) looked up in the CSVs (whitelisted constants: ['0.001', '0.01', '0.05', '0.1', '0.333', '0.500', '1', '10']): 0 not found 
- 97 group statistics recomputed from per_subject.csv: 0 differ 

## Extra checks

- sub-01 full run vs pilot (same cache, same seeds): 8/8 numbers identical 
- main models (scalp / SEEG / scalp+SEEG) re-fitted from the cache with the current train.py: 14/14 trained subjects reproduce per_subject.csv exactly  [18 s]
- matched post-error check (14 subjects): stored trial lists and post-error flags checked against the cache; 1400/1400 random removals have the same size as the post-error set, no post-error trial, the same SetSize mix and the same per-session counts (apart from the logged shortfall: sub-11 (2 of 40)); null summaries, p-values, pooled p and main-prediction accuracies recomputed from the stored values; post-error-removed models re-fitted from the cache with the folds fixed; LOSO subjects equal the original rerun (12/12); recall test scalp exact 0.3329 vs shuffles 0.3332; seeg exact 0.0084 vs shuffles 0.0088; combined exact 0.0028 vs shuffles 0.0025 (20000 within-session shuffles): 0 problems  [9 s]
- rerun without post-error trials (14 subjects): trial counts recounted from the cache; scalp / SEEG / scalp+SEEG re-fitted from the cache with the main folds minus the post-error trials; equal to the post-error check's fixed-fold results and, for leave-one-session-out subjects, to the secondary rerun; null means checked: 0 problems  [8 s]
- results per subject come from: sub-01 run_all.log; sub-02 run_all.log; sub-03 run_all.log; sub-04 run_04_13.log; sub-05 run_all.log; sub-06 run_all.log; sub-07 run_all.log; sub-08 run_all.log; sub-09 run_all.log; sub-10 run_all.log; sub-11 run_all.log; sub-12 run_12_14.log; sub-13 run_04_13.log; sub-14 run_12_14.log; sub-15 run_all.log
- post-error check per subject comes from: sub-01 posterr_all.log; sub-02 posterr_all.log; sub-03 posterr_all.log; sub-04 posterr_all.log; sub-05 posterr_all.log; sub-06 posterr_all.log; sub-07 posterr_all.log; sub-08 posterr_all.log; sub-09 posterr_all.log; sub-11 posterr_all.log; sub-12 posterr_all.log; sub-13 posterr_all.log; sub-14 posterr_all.log; sub-15 posterr_all.log
- rerun without post-error trials per subject comes from: sub-01 xpe_all.log; sub-02 xpe_all.log; sub-03 xpe_all.log; sub-04 xpe_all.log; sub-05 xpe_05.log; sub-06 xpe_all.log; sub-07 xpe_all.log; sub-08 xpe_all.log; sub-09 xpe_all.log; sub-11 xpe_all.log; sub-12 xpe_all.log; sub-13 xpe_all.log; sub-14 xpe_all.log; sub-15 xpe_all.log
- dataset files outside results/, cache/, inspection/: 921; modified since the pipeline's first cache file: 0 []

## Failed

- d) sub-10: timing check FAIL

## Suspicious (not failures, but read before trusting the numbers)

- d) sub-04: passed only the relaxed timing gate (added after the full run)
- d) sub-13: passed only the relaxed timing gate (added after the full run)
- sub-01: SEEG timing check not significant at any event (scalp gate passed)
- red flag sub-04: [post-error] seeg: post-error-excluded rerun 0.485 vs main 0.631 (>10 points)
- sub-04: two sessions, trials from the same session in train and test (optimistic)
- red flag sub-08: [post-error] seeg: post-error-excluded rerun 0.314 vs main 0.443 (>10 points)
- red flag sub-09: [post-error] scalp: post-error-excluded rerun 0.231 vs main 0.366 (>10 points) ; [post-error] seeg: post-error-excluded rerun 0.404 vs main 0.283 (>10 points)
- sub-09: two sessions, trials from the same session in train and test (optimistic)
- red flag sub-14: [runtime] 37.4 min > 20 min
- post-error check sub-01 combined: removing the post-error trials lowered accuracy more than random removals (change -0.045, random 0.003, p = 0.0099)
- post-error check sub-02 seeg: removing the post-error trials lowered accuracy more than random removals (change -0.017, random 0.021, p = 0.0495)
- post-error check sub-08 seeg: removing the post-error trials lowered accuracy more than random removals (change -0.129, random -0.031, p = 0.0099)
- post-error check sub-08 combined: removing the post-error trials lowered accuracy more than random removals (change -0.041, random 0.018, p = 0.0099)
- post-error check sub-12 scalp: removing the post-error trials lowered accuracy more than random removals (change -0.058, random -0.007, p = 0.0297)
- post-error check sub-12 combined: removing the post-error trials lowered accuracy more than random removals (change -0.092, random -0.022, p = 0.0099)
- recall check seeg: post-error SetSize-4 trials predicted 4 more often (p = 0.0084)
- recall check combined: post-error SetSize-4 trials predicted 4 more often (p = 0.0028)
- rerun without post-error trials, scalp EEG: above chance only with the post-error trials: sub-12
- rerun without post-error trials, SEEG: above chance only with the post-error trials: sub-08, sub-14
- rerun without post-error trials, scalp + SEEG: above chance only with the post-error trials: sub-08, sub-12
