# Submission artifacts and clean-checkout setup

## Tracked project files

The repository contains the application, notebooks, tests, evaluation code,
requirements files, source room data, and documentation. Generated datasets,
vector indexes, PEFT runs, and local credentials are ignored by Git; a fresh
checkout does not include those files.

## Required notebook inputs

Place the original EscapeBench, AgentEscapeBench, and MuSiQue files under
`data/raw/`, then run notebooks 03–06 to create the derived files under
`data/processed/`. The MuSiQue PEFT notebooks specifically require
`data/processed/musique_train.jsonl` and `data/processed/musique_dev.jsonl`.
Notebook 06b creates a small evidence example used by Notebook 10. The PEFT
notebooks now print a clear skip message if optional data or artifacts are not
present; the rest of the notebook project still requires the datasets for its
full data-dependent cells.

Install the notebook environment and kernel using [notebook-setup.md](notebook-setup.md).
The FLAN-T5-Small base model is a separate Hugging Face download/cache dependency.
Set `HF_HUB_OFFLINE=1` only when that pinned base model is already cached.

## PEFT practical result artifact

The measured PEFT practical adapter is not committed because `outputs/` is
ignored. The submission companion archive is:

`outputs/musique-peft/EXIT404-PEFT-practical-artifact.zip`

It contains the adapter weights and configuration, tokenizer files, run
metrics, per-question comparisons, and training loss summaries. It does not
contain the FLAN-T5 base model or MuSiQue source data. Keep the archive beside
the final submission or upload it as a separate attachment. The full PEFT
accuracy evaluation was not run; see [peft-results.md](peft-results.md) for the
measured 96/96 practical cohort and the GPU reproduction command.

To restore the archive to Notebook 15's default location:

```powershell
Expand-Archive outputs\musique-peft\EXIT404-PEFT-practical-artifact.zip `
  -DestinationPath outputs\musique-peft\practical -Force
```

## Windows test command

The local FAISS wheel and other packages may load OpenMP runtimes in different
orders when pytest auto-loads third-party plugins. Use the repository wrapper,
which disables plugin autoload before Python starts pytest and selects the
stable FAISS AVX2 build:

```powershell
.\scripts\test_windows.ps1 -q
.\scripts\test_windows.ps1 tests\test_multi_hop.py tests\test_self_correction_integration.py -q
```

Use the same wrapper for focused PEFT validation:

```powershell
.\scripts\test_windows.ps1 tests\test_musique_peft.py -q
```

The wrapper uses `.venv\Scripts\python.exe`; system Python may not have the
project dependencies installed.
