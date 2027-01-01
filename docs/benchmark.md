# Benchmark: 8 Sleep-EDF nights, 7647 scored epochs

Made by `scripts/benchmark.py`. The reference is the human hypnogram shipped with Sleep-EDF Expanded.
A perfect reviewer is assumed: each flagged epoch gets the human stage. Numbers are percent of epochs.

Nights: SC4001, SC4011, SC4021, SC4031, SC4041, SC4051, SC4061, SC4071 (first night of subjects 0 to 7), each cut to
30 minutes of wake before and after sleep by `scripts/prepare_sleep_edf.py`. YASA ran inside sleep-copilot.
SLEEPYLAND-PLUS ran on CPU with its adult weights, EEG and EOG leads and default preprocessing:
`python run.py --edf_dir NIGHTS --model_name usleep,deepresnet,sleeptransformer --lead_types eeg,eog`.

## Each scorer alone

| Scorer | Accuracy | Cohen's κ |
| --- | ---: | ---: |
| YASA Fpz-Cz | 84.2 | 0.782 |
| YASA Pz-Oz | 79.2 | 0.708 |
| U-Sleep | 86.0 | 0.806 |
| DeepResNet | 87.7 | 0.828 |
| SleepTransformer | 85.9 | 0.806 |

## Consensus and review

An epoch is flagged when the mean probability of the consensus stage is below the threshold.
*Errors caught* is the share of the consensus errors that fall in flagged epochs.

| Scorers | Threshold | Consensus accuracy | κ | Flagged | Errors caught | Accuracy after review |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YASA (2 EEG channels) | 0.5 | 83.6 | 0.771 | 6.7 | 22.0 | 87.2 |
| YASA (2 EEG channels) | 0.6 | 83.6 | 0.771 | 17.0 | 47.7 | 91.4 |
| YASA (2 EEG channels) | 0.7 | 83.6 | 0.771 | 27.3 | 66.5 | 94.5 |
| YASA (2 EEG channels) | 0.8 | 83.6 | 0.771 | 38.5 | 79.6 | 96.7 |
| YASA (2 EEG channels) | 0.9 | 83.6 | 0.771 | 56.2 | 92.1 | 98.7 |
| SLEEPYLAND (3 models) | 0.5 | 87.6 | 0.828 | 4.1 | 15.8 | 89.6 |
| SLEEPYLAND (3 models) | 0.6 | 87.6 | 0.828 | 13.2 | 46.2 | 93.3 |
| SLEEPYLAND (3 models) | 0.7 | 87.6 | 0.828 | 23.9 | 68.1 | 96.1 |
| SLEEPYLAND (3 models) | 0.8 | 87.6 | 0.828 | 37.0 | 85.9 | 98.2 |
| SLEEPYLAND (3 models) | 0.9 | 87.6 | 0.828 | 57.8 | 97.3 | 99.7 |
| All 5 | 0.5 | 87.3 | 0.824 | 5.7 | 22.6 | 90.2 |
| All 5 | 0.6 | 87.3 | 0.824 | 15.5 | 50.9 | 93.8 |
| All 5 | 0.7 | 87.3 | 0.824 | 26.4 | 72.6 | 96.5 |
| All 5 | 0.8 | 87.3 | 0.824 | 39.3 | 87.2 | 98.4 |
| All 5 | 0.9 | 87.3 | 0.824 | 59.6 | 97.2 | 99.6 |
