# Practical PEFT artifact manifest

Archive: `outputs/musique-peft/EXIT404-PEFT-practical-artifact.zip` (about 1.3 MB compressed).

Contents: LoRA adapter configuration and safetensors weights, tokenizer files,
base configuration, pinned run metrics, controlled/end-to-end comparison CSV,
per-question output, and loss curves. The archive is generated locally and is
not tracked by Git because `outputs/` is ignored.

Experiment: Hugging Face PEFT LoRA on `google/flan-t5-small`, seed 42, 96
selected training questions, 96 distinct development questions, 310 prepared
hop/final targets, 256 consumed targets, 64 optimizer steps, 172,032 trainable
parameters. Adapter save/reload inference was deterministic. End-to-end sampled
EM was 0.0625 frozen and 0.2083 PEFT; F1 was 0.1122 frozen and 0.2730 PEFT.
These are practical-subset results, not full-dataset accuracy.

To reproduce the full experiment on a CUDA machine with processed MuSiQue data
and the base model cached (or available for download):

```powershell
.venv\Scripts\python.exe -m evaluation.musique_peft --mode full --output-dir outputs/musique-peft/full --allow-download
```

The full run selects 800 train questions and all 2,417 dev questions. It was
not run for this submission check. Keep the ZIP as a separate submission
attachment alongside the repository.
