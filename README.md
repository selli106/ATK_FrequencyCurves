# ATK_FrequencyCurves

ATK_FrequencyCurves generates EQ correction profiles to approximate one microphone's frequency response from another. It exports .CHN EQ curves and .efx EQ files for Midas M32 and Behringer X32 mixers, and includes a GUI for interactive selection.

## Quickstart (first 2 minutes)

1. Create and activate a virtual environment.
2. Install once.
3. Run one command.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
atk-frequencycurves gui
```

## One-command install + run

```powershell
pip install -e . ; atk-frequencycurves gui
```

Windows script shortcuts:

```powershell
./scripts/run_gui.ps1
./scripts/run_demo.ps1
```

## CLI usage

Show available commands:

```powershell
atk-frequencycurves --help
```

List microphones:

```powershell
atk-frequencycurves list --limit 20
```

Generate match outputs:

```powershell
atk-frequencycurves match --source "5cbe99d00cb5fc4ef8459c14" --target "5cbe953b0cb5fcdb98459be8" --out out --plot
```

Run demo (writes known artifacts):

```powershell
atk-frequencycurves demo
```

Run as a Python module:

```powershell
python -m atkfc_app --help
```

## Input/Output contract

### Required input data

Master CSV file path (default):

- Master_Microphone_Frequency_Data.csv

Required columns:

- brand
- model
- S3 ID
- frequency_hz
- db

Units:

- frequency_hz: Hertz
- db: decibels

### Output artifacts

For each match run, outputs are written to the selected output directory (default: out):

- <source>_TO_<target>.efx (EQ file for Midas M32/X32 workflows)
- <source>_TO_<target>.chn (EQ curve file for Midas M32/X32 workflows)
- optional: <source>_TO_<target>.png when --plot is used

## Example assets

See examples/README.md and examples/match_pairs.csv for starter data and expected output layout.

## Troubleshooting

- Error: Master CSV not found
  - Fix: pass --master-csv with a valid path.
- Error: Mic not found
  - Fix: use atk-frequencycurves list and copy exact name or S3 ID (S3 ID is most reliable).
- Error: Ambiguous mic query
  - Fix: use the S3 ID instead of a partial name.

## Project structure

```
ATK_FrequencyCurves/
├── Master_Microphone_Frequency_Data.csv     # Master frequency response database
├── microphone_curves/                        # Individual microphone frequency CSVs (294 files)
│   ├── ADK_Z-67.csv
│   ├── ADK_Z-251.csv
│   ├── AKG_C214.csv
│   └── ... (292 more microphone files)
├── atkfc_app/
│   ├── __init__.py
│   ├── __main__.py
│   ├── core.py                              # Reusable EQ matching logic
│   └── cli.py                               # Command-line interface
├── mic_matcher_gui.py                       # Interactive Tkinter GUI
├── mic_matcher.py                           # Legacy matcher (uses microphone_curves/)
├── examples/
│   ├── README.md
│   └── match_pairs.csv
├── scripts/
│   ├── run_gui.ps1                          # One-command GUI launcher (Windows)
│   └── run_demo.ps1                         # One-command demo launcher (Windows)
├── pyproject.toml
├── requirements.txt
└── README.md (this file)
```

### Data organization

- **Master_Microphone_Frequency_Data.csv**: Consolidated database of all 294 microphones with columns: brand, model, S3 ID, frequency_hz, db
- **microphone_curves/**: Individual .csv files for each microphone, named as `{Brand}_{Model}.csv`

### CLI & GUI modules

- **atkfc_app/core.py**: Reusable matching engine; handles frequency curve interpolation, EQ band fitting, and .efx/.chn export
- **atkfc_app/cli.py**: Argument parser with 4 subcommands (list, match, demo, gui)
- **mic_matcher_gui.py**: Tkinter GUI with async image loading, filtering, and non-blocking match execution
