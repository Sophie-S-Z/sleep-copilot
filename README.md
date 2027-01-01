# sleep-copilot

Review automatic sleep scoring one doubtful epoch at a time. Several scorers stage the night, sleep-copilot averages their stage probabilities, and you look only at the epochs where the consensus is weak. Every decision goes into a log tied to the recording, and the export gives a hypnogram, the sleep statistics and a methods paragraph.

It runs on a laptop CPU. It needs no account, no GPU and no internet connection, and no data leaves the computer.

![The review screen with a Sleep-EDF night and five scorers. The strip at the top shows each scorer, the final hypnogram and the flagged epochs. The selected epoch is shown with its neighbours, and the panel shows the vote of each scorer.](docs/review.png)

## Why use it

A sleep technologist spends about 1 to 2 hours scoring one polysomnography night by hand ([Frontiers in Neurology 2023](https://doi.org/10.3389/fneur.2023.1123935)). Automatic scorers are fast, but their errors look the same as their correct stages, so a technologist checks everything or nothing.

sleep-copilot tells you where to look.

- **A queue of the doubtful epochs.** An epoch is flagged when the mean probability of the consensus stage is below a threshold (0.6 by default). Press a key to score it, and the screen moves to the next open one.
- **The evidence beside the signal.** Each scorer's vote and probabilities sit next to 30 s of EEG, EOG and chin EMG, with the epochs before and after it. The traces use the AASM display filters.
- **Any scorer.** YASA runs inside the tool. U-Sleep, DeepResNet and SleepTransformer come from a [SLEEPYLAND-PLUS](https://github.com/biomedical-signal-processing/sleepyland-plus) output folder. Other models, or a second human scorer, come in as files.
- **A record you can show.** The log holds the SHA-256 of the EDF, the scorers, the threshold, each decision with its time, and the reviewer's sign-off. It saves after every decision, so you can stop and resume.

### What the flags catch

On 8 Sleep-EDF nights (7,647 epochs), with the human hypnogram as the reference ([full table](docs/benchmark.md)):

| Scorers | Consensus accuracy | Flagged at 0.6 | Errors in flagged epochs | Accuracy if each flagged epoch is fixed |
| --- | ---: | ---: | ---: | ---: |
| YASA on 2 EEG channels | 83.6% | 17.0% | 47.7% | 91.4% |
| U-Sleep, DeepResNet, SleepTransformer | 87.6% | 13.2% | 46.2% | 93.3% |
| All five | 87.3% | 15.5% | 50.9% | 93.8% |

So a review of about one epoch in seven finds about half of the errors. A threshold of 0.7 flags about a quarter of the night and finds about 70% of the errors. The last column assumes a reviewer who always agrees with the Sleep-EDF scorer. Human scorers agree on 82.6% of epochs on average under AASM rules ([Rosenberg and Van Hout 2013](https://doi.org/10.5664/jcsm.2350)), so treat that column as an upper limit.

The best single model, DeepResNet, reached 87.7% and κ 0.828 here. The soft vote of the three SLEEPYLAND models did not beat it on these nights. The value of several scorers is in where they disagree.

## Install

Python 3.10 or later.

```bash
pip install git+https://github.com/Sophie-S-Z/sleep-copilot
```

On a Mac, YASA's classifier (LightGBM) also needs OpenMP. Install it once with [Homebrew](https://brew.sh): `brew install libomp`.

## Use

Review a night with YASA only:

```bash
sleep-copilot review night.edf
```

Add the SLEEPYLAND-PLUS models. Run SLEEPYLAND-PLUS on the same EDF first, then give its output folder:

```bash
sleep-copilot review night.edf --sleepyland ~/SLEEPYLAND-PLUS/output/batch_01
```

Add any other scorer with `--scorer`, once for each. Name it with `NAME=FILE`:

```bash
sleep-copilot review night.edf --scorer tech2=night_scored.xml --scorer model=night_probs.npy
```

The screen opens in your browser. Decisions save to `night_review/review.json` as you go. To write the files without the screen, for example for a batch, use `sleep-copilot score` with the same options.

### Keys

| Key | Action |
| --- | --- |
| `W` `1` `2` `3` `R` | Score the epoch W, N1, N2, N3 or REM, then go to the next open epoch |
| `Enter` | Accept the consensus and go on |
| `J` `K` | Next or previous flagged epoch |
| `←` `→` | Previous or next epoch |
| `+` `−` | Amplitude |
| `Backspace` | Clear your stage for this epoch |

### Scorer files

Each file gives one stage, or five probabilities, for each 30 s epoch from the start of the recording. One epoch more or less than the EDF is accepted.

| Format | What it holds |
| --- | --- |
| `.npy` | An epochs × 5 array of probabilities in the order W, N1, N2, N3, REM (the SLEEPYLAND `_PRED.npy`), or one integer stage per epoch |
| `.annot` | SLEEPYLAND annotations, with the probabilities in the `meta` column |
| `.xml` | NSRR XML annotations (`ScoredEvent` with `EventType` Stages) |
| `.edf` | An EDF+ hypnogram, such as Sleep-EDF's. It is aligned by its start time |
| `.csv`, `.tsv`, `.txt` | A `stage` column, or `W`, `N1`, `N2`, `N3`, `R` probability columns, or one stage per line |

Stage labels can be `W`, `Wake`, `N1` to `N3`, `S1` to `S4` (S3 and S4 become N3), `R` or `REM`. Integers follow the YASA coding: 0 W, 1 N1, 2 N2, 3 N3, 4 REM. Anything else, such as movement time, counts as no stage.

### Outputs

| File | What it holds |
| --- | --- |
| `review.json` | The log: input hash, scorers, threshold, every decision, reviewer and sign-off |
| `hypnogram.csv` | One row per epoch: onset, clock time, final stage, its source, the consensus, its probability, the flag and each scorer's vote |
| `report.html` | The hypnogram, sleep statistics (from YASA), each scorer's agreement and κ against the final hypnogram, the changed epochs and a methods paragraph |

## How it decides

1. Each scorer gives five probabilities per epoch. A scorer that gives stages only counts as probability 1 for its stage.
2. The consensus is the stage with the highest mean probability. A scorer with no stage for an epoch is left out of that epoch's mean.
3. An epoch is flagged when that mean probability is below the threshold. The screen says whether the scorers split or agree with low confidence.
4. The final hypnogram is the consensus, with the reviewer's stage wherever there is one. Sign-off is possible when every flagged epoch has one. A later change removes the sign-off.

## Reproduce the benchmark

```bash
python scripts/prepare_sleep_edf.py SLEEP_EDF_DIR nights/   # Sleep-EDF Expanded cassette files
# run SLEEPYLAND-PLUS on nights/ (see docs/benchmark.md for the command)
python scripts/benchmark.py nights/ SLEEPYLAND_OUTPUT/
```

## Limits

- For research use. It is not a medical device and not for diagnosis.
- It scores stages only. Arousals, respiratory events and limb movements are not part of it.
- The benchmark uses 8 nights from one dataset of healthy adults. Check the flags on your own data before you rely on them.
- The viewer shows up to 8 channels, at about 100 Hz.

## Credits

[YASA](https://github.com/raphaelvallat/yasa) (BSD-3-Clause, Vallat and Walker 2021) scores inside the tool. [SLEEPYLAND-PLUS](https://github.com/biomedical-signal-processing/sleepyland-plus) (Rossi et al. 2026, npj Digital Medicine) is a separate install with its own license. [MNE-Python](https://mne.tools) reads the EDF files. The benchmark uses [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/) (Kemp et al. 2000, ODC-By 1.0), which is not included here.

## License

[PolyForm Noncommercial 1.0.0](LICENSE). Free for research, teaching and personal use. Commercial use needs a separate license from the author.
