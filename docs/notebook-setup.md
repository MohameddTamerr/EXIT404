# Notebook setup

Use the repository's `.venv` for notebooks and the app:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-notebooks.txt
.venv\Scripts\python.exe -m spacy download en_core_web_sm
.venv\Scripts\python.exe -m ipykernel install --user --name exit404 --display-name "Python (EXIT404)"
```

Select **Python (EXIT404)** in Jupyter. The application-only dependencies stay
in `requirements-app.txt`; `requirements-notebooks.txt` adds the optional data,
LangChain integration, widget, and Hugging Face PEFT dependencies.

The MuSiQue source and processed files must be present under `data/`. Notebooks
04–06 prepare their derived files. The FLAN-T5-Small base model is loaded from
the Hugging Face cache or downloaded by Transformers when network access is
available. PEFT adapters and run summaries are written under the ignored
`outputs/` directory.

Notebook 07 and 08 use Groq only in their live-model cells. Set `GROQ_API_KEY`
in the environment before opening Jupyter to enable those cells. The notebooks
must never print the key. Their local data, graph, and retrieval demonstrations
can be run without paid API calls; a missing key is reported as a skipped live
call, not as a real-model result.

Notebook 15 defaults to loading the saved practical run without retraining.
The saved adapter is a separate artifact and is not in a clean Git checkout;
see [submission-artifacts.md](submission-artifacts.md). Set
`RUN_EXPERIMENT = True` to run the selected mode. `PEFT_MODE = "smoke"` checks
the training/save/reload path on a small subset, `"practical"` reproduces the
96/96 experiment, and `"full"` selects 800 train questions and all 2,417 dev
questions. Full evaluation is slow on CPU; CUDA is recommended. A smoke run is
not a full development accuracy result.

On Windows, run tests through [`scripts/test_windows.ps1`](../scripts/test_windows.ps1)
to avoid intermittent FAISS DLL initialization failures caused by pytest plugin
autoload order.
