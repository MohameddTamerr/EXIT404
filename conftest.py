"""Initialize FAISS before test modules load numerical dependencies."""

# FAISS and PyTorch ship separate Intel OpenMP DLL copies on Windows. Keep the
# compatibility flag scoped to pytest so their native imports can coexist.
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
# The FAISS wheel can dispatch to newer AVX-512 builds before falling back to
# the baseline module; that path has intermittently failed DLL initialization
# on Windows hosts. AVX2 is supported by the installed wheel and is stable on
# the project's supported x64 CPUs.
os.environ.setdefault("FAISS_OPT_LEVEL", "AVX2")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch  # noqa: F401
import faiss  # noqa: F401
