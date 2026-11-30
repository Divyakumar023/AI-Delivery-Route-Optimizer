import os
import json
import glob
import zipfile
import pandas as pd
from pathlib import Path

ROOT = Path.cwd()
OUT = ROOT / "results_for_review"
OUT.mkdir(exist_ok=True)

# Locate result files without copying huge raw dataset files
patterns = [
    "outputs/results/dnn_test_metrics.json",
    "outputs/results/dnn_training_config.json",
    "outputs/results/training_history.json",
    "outputs/results/comparison_runs.csv",
    "outputs/results/dnn_test_predictions.csv",
    "outputs/results/*metrics*.json",
    "outputs/results/*config*.json",
    "outputs/results/*history*.json",
    "outputs/results/*comparison*.csv",
]

found = set()
for pattern in patterns:
    for file in ROOT.glob(pattern):
        if file.is_file():
            found.add(file)

print("\n========== FOUND RESULT FILES ==========")
for file in sorted(found):
    print(f"{file.relative_to(ROOT)}  ({file.stat().st_size / 1024:.1f} KB)")

print("\n========== JSON RESULTS ==========")
for file in sorted(found):
    if file.suffix.lower() == ".json":
        try:
            data = json.loads(file.read_text())
            print(f"\n--- {file.name} ---")
            print(json.dumps(data, indent=2)[:12000])
            target = OUT / file.name
            target.write_text(json.dumps(data, indent=2))
        except Exception as e:
            print(f"Could not read {file.name}: {e}")

print("\n========== COMPARISON CSV SUMMARY ==========")
for file in sorted(found):
    if file.suffix.lower() == ".csv" and "comparison" in file.name.lower():
        try:
            df = pd.read_csv(file)
            print(f"\n--- {file.name} ---")
            print("Rows:", len(df))
            print("Columns:", list(df.columns))
            print(df.head(30).to_string(index=False))
            df.to_csv(OUT / file.name, index=False)
        except Exception as e:
            print(f"Could not read {file.name}: {e}")

print("\n========== PREDICTION CSV SUMMARY ==========")
for file in sorted(found):
    if file.suffix.lower() == ".csv" and "prediction" in file.name.lower():
        try:
            df = pd.read_csv(file)
            print(f"\n--- {file.name} ---")
            print("Rows:", len(df))
            print("Columns:", list(df.columns))
            print(df.head(15).to_string(index=False))

            # Save a small preview, not the potentially large full prediction file
            df.head(100).to_csv(OUT / "dnn_test_predictions_preview.csv", index=False)

            # Save numeric column summary
            df.describe(include="all").to_csv(OUT / "prediction_summary.csv")
        except Exception as e:
            print(f"Could not read {file.name}: {e}")

# Include a copy of the comparison CSV and relevant JSONs in the review package.
# Do not include the massive raw travel-time pairs dataset.
zip_path = ROOT / "project_results_for_review.zip"

with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for file in OUT.iterdir():
        if file.is_file():
            z.write(file, arcname=f"results_for_review/{file.name}")

print("\n========== DONE ==========")
print("Review package created:")
print(zip_path)
print("\nPlease upload project_results_for_review.zip here.")
print("Also upload screenshots of:")
print("1. Route Optimization page after running a route")
print("2. Route Map page showing the route")
print("3. Baseline Comparison page")
print("4. Model Evaluation page")
