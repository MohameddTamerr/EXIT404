param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $PytestArgs
)

if (-not $PytestArgs -or $PytestArgs.Count -eq 0) {
    $PytestArgs = @("-q")
}

$ProjectPython = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $ProjectPython)) {
    throw "Project interpreter is missing. Create .venv and install requirements-app.txt first."
}

# Prevent pytest plugin imports from loading a conflicting OpenMP runtime before
# FAISS. Keep native thread counts bounded for deterministic Windows tests.
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:FAISS_OPT_LEVEL = "AVX2"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"

& $ProjectPython -m pytest @PytestArgs
exit $LASTEXITCODE
