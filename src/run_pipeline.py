"""
Runs the whole project in the right order:
    python src/run_pipeline.py            (from anywhere)
Stops at the first step that fails, so you see the real error.
"""
import subprocess
import sys
from pathlib import Path

STEPS = ["load_to_db.py", "analysis_segmentation.py", "ml_churn.py",
         "ml_forecast.py", "ml_recommend.py", "decision_engine.py"]

here = Path(__file__).resolve().parent
for step in STEPS:
    print(f"\n{'=' * 20}  {step}  {'=' * 20}")
    result = subprocess.run([sys.executable, str(here / step)], cwd=here)
    if result.returncode != 0:
        sys.exit(f"Step failed: {step}")
print("\nAll steps finished. See the outputs/ and figures/ folders.")
