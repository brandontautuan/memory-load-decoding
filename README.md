# Decoding memory load from scalp EEG and depth electrodes

How many items is someone holding in memory: 4, 6 or 8? This project trains models to tell from brain activity. It uses a public dataset ([OpenNeuro ds004752](https://openneuro.org/datasets/ds004752)) in which scalp EEG and depth electrodes inside the brain (SEEG) were recorded at the same time, in 15 epilepsy patients doing a verbal memory task.

It asks two questions:

1. Do electrodes inside the brain predict memory load better than scalp EEG?
2. Does it help to translate scalp EEG into predicted SEEG first?

## Results

Average balanced accuracy over 14 people. Guessing gets 33.3%.

| model | accuracy | people above chance | compared with scalp EEG |
|---|---|---|---|
| scalp EEG | 43.6% | 9 of 14 | |
| SEEG | 46.4% | 11 of 14 | +2.8 points (p = 0.1726) |
| SEEG with as many channels as scalp | 43.9% | not tested | +0.3 points (p = 0.9032) |
| scalp + SEEG | 47.4% | 12 of 14 | +3.8 points (p = 0.0245) |
| scalp translated into SEEG | 40.3% | not tested | −3.3 points (p = 0.0092) |

- **The signal is real but weak.** Memory load can be predicted better than guessing in most people, but not well enough to trust on a single trial.
- **SEEG doesn't reliably beat scalp EEG here.** With the same number of channels, the two are practically tied.
- **Scalp + SEEG is promising, not proven.** Its edge depends on two people added after the full run (p = 0.0640 without them), and it doesn't survive correction for four comparisons.
- **Translating doesn't help.** Translated scalp EEG does worse than scalp EEG itself.

![Balanced accuracy for each person and model, compared with chance](results/fig_accuracy_per_subject.png)

The full write-up is in [results/REPORT.md](results/REPORT.md).

## Before you rely on the numbers

- **Trials after a mistake.** They are almost always 4-item trials, and the SEEG models partly picked up on that. Without them every model loses about one point. The group conclusions stay the same, but five per-person results are no longer above chance (marked † in the report).
- **Timing.** The times within each trial were inferred from the signals; the dataset doesn't state them. One person (sub-10) failed the timing check and was left out. Two more (sub-04, sub-13) were added after the full run, under a relaxed version of that check.
- **Two-session people.** sub-04 and sub-09 have only two sessions, so their training and test trials come from the same sessions. Treat their scores as optimistic.
- **No correction for many tests.** The p values above and the per-person results are uncorrected.
- **One person at a time.** Every model is trained and tested within one person. None was tried on someone new.

## What's here

| path | what it is |
|---|---|
| `results/REPORT.md` | the full report |
| `results/REVIEWER_NOTES.md` | how to read the results |
| `results/AUDIT.md` | an automatic check of every number in the report; its one failure is sub-10's timing check, which is expected |
| `results/train.py` | the whole pipeline in one script |
| `results/per_subject.csv`, `results/group_summary.csv` | the numbers behind the tables |
| `results/logs/` | run logs, with the local folder path replaced |
| `sub-XX/` and the other top-level files | small text files from the dataset, which the script needs; no recordings |

The report and notes were written for the project's owner, so "you" and "your brief" in them mean the owner.

## Run it

The saved features are attached to this repo's [release](https://github.com/brandontautuan/ds004752-memory-load-decoding/releases/tag/v1.0), so you don't need the recordings.

```bash
git clone https://github.com/brandontautuan/ds004752-memory-load-decoding.git
cd ds004752-memory-load-decoding

# saved features (about 575 MB); this creates cache/
curl -LO https://github.com/brandontautuan/ds004752-memory-load-decoding/releases/download/v1.0/cache.zip
unzip cache.zip

# Python 3.12 environment, kept outside this folder
python3.12 -m venv ~/venvs/ds004752
~/venvs/ds004752/bin/pip install -r results/requirements.txt

# re-check the published results (a few minutes)
~/venvs/ds004752/bin/python -I results/train.py --subjects all --audit
```

To retrain one person, use `--subjects 03`. To retrain everyone, use `--subjects all`, which took about two and a half hours on a 10-core Mac. Both overwrite files in `results/`; `git checkout results` brings the published ones back.

To rebuild the features from the raw recordings instead, download ds004752 from OpenNeuro into this folder (about 11 GB of recordings) and skip `cache.zip`. The script then makes `cache/` itself.

## Data and credit

The recordings are on OpenNeuro as [ds004752, version 1.0.1](https://doi.org/10.18112/openneuro.ds004752.v1.0.1), released under CC0. The dataset's text files here and the saved features come from it. If you use them, please cite the authors' paper:

> Dimakopoulos V, Mégevand P, Stieglitz LH, Imbach L, Sarnthein J (2022). Information flows from hippocampus to auditory cortex during replay of verbal working memory items. *eLife* 11:e78677. https://doi.org/10.7554/eLife.78677

## License

The code and write-up are under the [MIT license](LICENSE). The dataset's own files stay CC0, as its authors released them.
