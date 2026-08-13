#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_report.py — QML/ML benchmark review helper (skill: qml-benchmark-review).

Three modes (combine freely):
  --outdir DIR     : dump a canonical, source-of-truth results table built straight from the CSVs in DIR.
  --report FILE.md : scan a report for banned over-claim phrases (KO/EN) with line numbers.
  --script FILE.py : run the integrity greps (orientation leakage, classical both, per-seed, seeded RNG, sim method).

Usage:
  python3 verify_report.py --report GATE1_REPORT.md --outdir outputs_gate1
  python3 verify_report.py --script run_qml_bench_v8.py

No third-party deps required (uses csv from stdlib; pandas used only if present).
"""
import argparse, os, re, csv, glob, sys

BANNED = [
    ("우월", "→ 동등/비열등 (CI 확인)"), ("능가", "→ numerically higher but CI-overlapping"),
    ("정복", "→ (삭제)"), ("붕괴", "→ degradation/sensitivity"),
    ("quantum advantage", "→ (삭제) boundary benchmark"),
    ("정규화 효과", "→ regularization HYPOTHESIS (per-seed median 확인)"),
    ("본질적 부적합", "→ configuration-specific overfitting"),
    ("유일", "→ this configuration (not 'only')"),
    ("증명", "→ indicates/suggests"), ("surpass", "→ equivalent unless CI separates"),
    ("outperform", "→ equivalent unless CI separates"), ("Sine qua non", "→ (삭제)"),
    ("기염", "→ (삭제, 과장)"), ("초고속", "→ (정량 수치로)"),
]

def dump_csvs(outdir):
    print(f"\n=== CANONICAL TABLES from {outdir} (source of truth) ===")
    files = sorted(glob.glob(os.path.join(outdir, "*.csv")))
    if not files:
        print("  (no CSV found)"); return
    try:
        import pandas as pd
        for f in files:
            d = pd.read_csv(f)
            print(f"\n# {os.path.basename(f)}  ({len(d)} rows)")
            # show CI presence
            has_ci = any(c for c in d.columns if "ci_lo" in c or "ci_hi" in c)
            print("  columns:", list(d.columns), "| CI cols:", "YES" if has_ci else "** MISSING **")
            with pd.option_context("display.max_rows", 40, "display.width", 200):
                print(d.to_string(index=False))
    except Exception:
        for f in files:
            print(f"\n# {os.path.basename(f)}")
            with open(f) as fh:
                for i, line in enumerate(fh):
                    if i > 40: print("  ...(truncated)"); break
                    print("  " + line.rstrip())
    # missing-artifact warnings
    names = [os.path.basename(f) for f in files]
    print("\n--- artifact warnings ---")
    for base in ["noise_grid_trainnoise", "noise_inference", "dimension_sweep"]:
        main = any(n == base + ".csv" for n in names)
        seeds = any(n == base + "_seeds.csv" for n in names)
        if main and not seeds:
            print(f"  ! {base}.csv present but {base}_seeds.csv MISSING (per-seed variance not auditable)")
    if not any("classical" in n for n in names):
        print("  ! no classical_*results.csv — fair comparison missing")

def scan_report(report):
    print(f"\n=== BANNED-PHRASE SCAN: {report} ===")
    hits = 0
    with open(report, encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh, 1):
            for term, fix in BANNED:
                if term.lower() in line.lower():
                    hits += 1
                    print(f"  L{i}: '{term}'  {fix}")
                    print(f"        > {line.strip()[:160]}")
    print(f"  total hits: {hits}" + ("  → rewrite interpretation (numbers untouched)" if hits else "  → clean"))
    # crude CI-presence check
    with open(report, encoding="utf-8", errors="replace") as fh:
        txt = fh.read()
    aucs = re.findall(r"AUC[^\n]{0,40}?(\d\.\d{2,3})", txt)
    cis = txt.count("[") 
    if aucs and cis < len(aucs)//2:
        print(f"  ! ~{len(aucs)} AUC mentions but few CI brackets — verify every AUC has a CI")

def scan_script(script):
    print(f"\n=== SCRIPT INTEGRITY: {script} ===")
    src = open(script, encoding="utf-8", errors="replace").read()
    def has(pat): return bool(re.search(pat, src))
    checks = [
        ("orientation leakage (test-AUC flip) MUST be absent",
         not has(r"if a\s*<\s*0\.5"), "found test-AUC flip → LEAKAGE" ),
        ("orientation decided on train (train_auc/oriented_flip)",
         has(r"train_auc") and has(r"oriented_flip"), "missing train-based orientation"),
        ("classical single+ensemble saved together",
         has(r"concat\(\[?\s*single") or has(r"ensemble=True") and has(r"ensemble=False"), "single/ensemble may overwrite"),
        ("per-seed CSV emitted",
         has(r"_seeds\.csv"), "no per-seed CSV"),
        ("optimizer seeded (reproducible)",
         has(r"random_seed\s*=\s*seed") or has(r"algorithm_globals"), "optimizer RNG unseeded"),
        ("explicit simulator method",
         has(r"sim_method") or has(r'method\s*=\s*["\']?(statevector|density_matrix)'), "sim method not explicit"),
        ("event-count sanity STOP for outcome mapping",
         has(r"event") and (has(r"SystemExit") or has(r"STOP")), "no event-count sanity stop"),
    ]
    allok = True
    for name, ok, fail in checks:
        print(f"  [{'OK ' if ok else 'FAIL'}] {name}" + ("" if ok else f"  -- {fail}"))
        allok = allok and ok
    print("  => " + ("all checks passed" if allok else "** FIX before running **"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report"); ap.add_argument("--outdir"); ap.add_argument("--script")
    a = ap.parse_args()
    if not any([a.report, a.outdir, a.script]):
        ap.print_help(); sys.exit(1)
    if a.outdir: dump_csvs(a.outdir)
    if a.report: scan_report(a.report)
    if a.script: scan_script(a.script)

if __name__ == "__main__":
    main()
