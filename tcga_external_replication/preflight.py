#!/usr/bin/env python3
# Mechanical preflight: verify reported environment + cohort sanity BEFORE any run.
# Exit 0 = PASS (proceed to smoke). Non-zero = STOP (report to lead, do NOT improvise).
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # run_qml_bench_v8.py lives in the repo root
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)

def stop(msg, code):
    print(f"STOP[{code}]: {msg}"); sys.exit(code)

# 1) core packages import
try:
    import qiskit, qiskit_machine_learning as qml, qiskit_aer, qiskit_algorithms, sklearn
except Exception as e:
    stop(f"import failed: {e}. Run: pip install -r ../requirements_reported.txt", 10)
py = sys.version.split()[0]
print(f"qiskit={qiskit.__version__} qml={qml.__version__} aer={qiskit_aer.__version__} "
      f"algos={qiskit_algorithms.__version__} sklearn={sklearn.__version__} py={py}")

# 2) reported-environment version pins (the four that materially fix the numerics)
if qiskit.__version__ != "1.4.6": stop(f"qiskit must be 1.4.6, got {qiskit.__version__}", 11)
if qml.__version__ != "0.8.4":    stop(f"qiskit-machine-learning must be 0.8.4, got {qml.__version__}", 12)
if qiskit_aer.__version__ != "0.17.2":
    print(f"WARN: qiskit-aer {qiskit_aer.__version__} != reported 0.17.2 (shots-sampling backend may differ)")
if qiskit_algorithms.__version__ != "0.4.0":
    print(f"WARN: qiskit-algorithms {qiskit_algorithms.__version__} != reported 0.4.0")
if not py.startswith("3.1"):
    print(f"WARN: Python {py} — reported runs used Python 3.13")

# 3) locked-config imports actually resolve
try:
    from qiskit.circuit.library import ZZFeatureMap, EfficientSU2
    from qiskit_aer.primitives import SamplerV2
    from qiskit_machine_learning.kernels import FidelityQuantumKernel
    from qiskit_machine_learning.algorithms import QSVC
    from qiskit_algorithms.optimizers import SPSA
except Exception as e:
    stop(f"locked-config import failed: {e}", 13)

# 4) the root benchmark module must be importable from this sub-folder (path-bug guard)
try:
    import run_qml_bench_v8  # noqa: F401
except Exception as e:
    stop(f"root benchmark import failed (expected ../run_qml_bench_v8.py on sys.path): {e}", 14)

# 5) cohort sanity
import pandas as pd
csv = os.path.join(HERE, "tcga_blca_caseA.csv")
if not os.path.exists(csv): stop("tcga_blca_caseA.csv missing — run build_tcga_cohort.py first", 20)
d = pd.read_csv(csv); need = ["age","sex","pT","pN","stage","neoadj","event_h"]
if list(d.columns) != need: stop(f"cohort columns wrong: {list(d.columns)}", 21)
n = len(d); ev = int(d["event_h"].sum())
print(f"cohort n={n} events={ev} ({ev/n*100:.1f}%)")
if not (270 <= n <= 300): stop(f"cohort n={n} outside expected 270-300 (expected ~285)", 22)
if not (130 <= ev <= 160): stop(f"events={ev} outside expected 130-160 (expected ~144)", 23)
print("PASS: environment + cohort verified. Proceed to:  python run_tcga_replication.py smoke")
