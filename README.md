# Neural BAT

This release accompanies *Behavior-Aware Task-State Conditioning for Robust Cross-Session Neural Decoding* (AAAI-27). It includes the BAT encoder and Neural BAT decoder, with a seed-1 checkpoint pair for each of Chewie CO, Mihili CO, and NLB MAZE. [Paper](https://openreview.net/forum?id=DALais2RYu)

## Install

Use Python 3.11 and Git. Create and activate a virtual environment in the repository root. On Windows PowerShell, activate it with `.\.venv\Scripts\Activate.ps1`. On Linux or macOS, use `source .venv/bin/activate`. The following PyTorch command selects the CPU build for Windows and Linux. For GPU training, use a compatible CUDA build.

```sh
python -m venv .venv
# Activate the environment before running these two commands.
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -c constraints-reference.txt
```

## Get the data

- **Chewie CO and Mihili CO** — download `Chewie_CO_2016.7z` and `Mihili_CO_2014.7z` from Dryad version 7 (2023-09-29) and extract the two folders. [Dryad dataset](https://doi.org/10.5061/dryad.cvdncjt7n)
- **NLB MAZE** — download the labeled Jenkins training asset from DANDI 000128, version `0.220113.0400`. [DANDI release](https://dandiarchive.org/dandiset/000128/0.220113.0400)

```text
data/
├── Dryad/
│   ├── Chewie_CO_2016/
│   │   └── Chewie_20161006_001.mat
│   └── Mihili_CO_2014/
│       └── Mihili_20140217_001.mat
└── MAZE/
    └── 000128/
        └── sub-Jenkins/
            └── sub-Jenkins_ses-full_desc-train_behavior+ecephys.nwb
```

The tree shows the files needed for the reference evaluations. Keep the remaining CO session files in the same folders for training or evaluation of additional sessions. The [CO configurations](configs/) list the source and evaluation sessions.

## Verify the release scores

```sh
python evaluate.py --verify-reference --data-root ./data
```

This command verifies the data and checkpoint SHA-256 hashes, trial IDs and order, scoring settings, and scores. It runs all three reference sessions on CPU and prints a JSON record for each session with expected and measured values. A failed check returns a nonzero exit code. Use `--profile monkey_c`, `--profile monkey_m`, or `--profile maze` to check a single session.

The reference check was validated in a fresh Windows Python 3.11.10 environment with PyTorch 2.5.1+cpu, NumPy 2.2.6, SciPy 1.15.3, pandas 2.3.3, and PyNWB 4.2.0. The full MAZE session can take several minutes on CPU.

| Profile | Session | Scored trials | Scored bins | Velocity R² | Position R² |
| --- | --- | ---: | ---: | ---: | ---: |
| `monkey_c` | `Chewie_CO_05` | 53 | 15,438 | 0.904672 | 0.931326 |
| `monkey_m` | `Mihili_CO_03` | 52 | 15,909 | 0.487779 | 0.424695 |
| `maze` | `MAZE000128` | 574 | 100,450 | 0.914343 | 0.980310 |

[The reference manifest](configs/reference.yaml) lists the exact source trial IDs and acceptance tolerance. CO IDs are zero-based rows in the source MAT trial table. MAZE uses the original NWB trial IDs. Scores are the mean of the two coordinate-wise R² values over the selected 4 ms bins. CO scoring uses go cue to trial end. MAZE scoring uses the interval from −50 to +650 ms relative to movement onset, clipped to each decoded trial. Its local held-out split comes from the labeled Jenkins training asset.

The table contains single-seed release replay scores. The paper reports results across additional seeds and sessions. CO replay uses session-level position statistics computed from the recorded kinematics, so the reference is an offline evaluation.

To evaluate a specific session without a reference-score comparison, run `python evaluate.py --profile monkey_c --session Chewie_CO_05 --data-root ./data`.

## Train

Train the trial-map encoder, then train the Neural BAT decoder using that frozen encoder. Use `--profile monkey_m` or `--profile maze` to select the other configurations. Select a device compatible with your PyTorch build.

```sh
python train.py --profile monkey_c --stage encoder --data-root ./data --device cuda:0 --output runs/monkey_c/encoder.pth
python train.py --profile monkey_c --stage decoder --data-root ./data --device cuda:0 --encoder runs/monkey_c/encoder.pth --output runs/monkey_c/decoder.pth
```

For the CO continuation stage, initialize the decoder from the previous stage and keep the same frozen encoder.

```sh
python train.py --profile monkey_c --stage continuation --data-root ./data --device cuda:0 --encoder runs/monkey_c/encoder.pth --resume-decoder runs/monkey_c/decoder.pth --output runs/monkey_c/decoder_final.pth
```

Pass both `--encoder` and `--decoder` to `evaluate.py` to score a newly trained pair. Use `python train.py --help` for seed, epoch, and worker overrides.

## License

The project code is available under the [MIT License](LICENSE). The bundled checkpoints are available under [CC BY 4.0](weights/LICENSE.md). Third-party source notices are retained in the relevant files. The source datasets have their own terms.
