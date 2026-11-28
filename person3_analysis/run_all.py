"""Regenerate every Person C table and figure from config.json (fixed seeds). ~5 minutes on a laptop CPU.
Usage (repo root):  python -m person3_analysis.run_all
Order matters: 04 (noise) and 03 (scaling) feed 05 (ladder) and 06 (crossover)."""
import importlib
for m in ("run_00_audit", "run_01_oracle_sweep", "run_02_monte_carlo", "run_03_iqae_scaling",
          "run_04_noise", "run_05_ladder", "run_06_crossover", "make_figures"):
    print(f"\n===== {m} =====", flush=True)
    importlib.import_module(f"person3_analysis.{m}").main()
