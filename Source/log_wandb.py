# -*- coding: utf-8 -*-
import csv
import json
import math
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PROJECT = "group9_machinelearning"
GROUP = "LIME_KDD2016"

def numeric_metrics(row):
    metrics = {}
    for key, value in row.items():
        if not key or key.lower() == "seed":
            continue
        try:
            number = float(value)
            if math.isfinite(number):
                metrics[key] = number
        except (ValueError, TypeError):
            pass
    return metrics

def flatten_numbers(data, prefix=""):
    output = {}
    if isinstance(data, dict):
        for key, value in data.items():
            name = f"{prefix}/{key}" if prefix else str(key)
            output.update(flatten_numbers(value, name))
    elif isinstance(data, (int, float)) and not isinstance(data, bool):
        if math.isfinite(data):
            output[prefix] = data
    return output

def iter_artifact_files(results):
    """Explicit root-only scope: no Text-LIME/SP-LIME subdirectories or study responses."""
    allowed = {
        'summary.json', 'additional_summary.json', 'metrics_by_seed.csv',
        'lime_explanation.csv', 'sensitivity.csv', 'lime_detection.csv',
        'lime_stability.csv', 'control_ablation.csv', 'accuracy.png',
        'lime_weights.png', 'sensitivity.png', 'robustness.png', 'lime_flow.png',
        'paper_text_comparison.csv', 'paper_text_comparison.json',
    }
    return [p for p in sorted(results.iterdir())
            if p.name in allowed and p.is_file() and not p.is_symlink()
            and p.stat().st_size < 50 * 1024 * 1024]


def main():
    try:
        import wandb
    except ModuleNotFoundError as exc:
        if exc.name != 'wandb':
            raise
        raise SystemExit('Optional dependency missing: py -3.13 -m pip install wandb') from exc
    if not RESULTS.is_dir():
        raise SystemExit(f"Không tìm thấy thư mục kết quả: {RESULTS}")
    os.environ.setdefault("WANDB_DIR", tempfile.gettempdir())
    entity = os.getenv('WANDB_ENTITY') or None
    csv_path = RESULTS / "metrics_by_seed.csv"

    if csv_path.exists():
        with csv_path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))

        for index, row in enumerate(rows, 1):
            seed = row.get("seed", index)
            metrics = numeric_metrics(row)

            if not metrics:
                continue

            print(f"Uploading seed {seed}...", flush=True)

            with wandb.init(
                entity=entity,
                project=PROJECT,
                group=GROUP,
                name=f"seed_{seed}",
                job_type="import_saved_results",
                config={"seed": str(seed)},
            ) as run:
                run.log(metrics)
                print("Run:", run.url)

    print("Uploading summary and saved results...", flush=True)

    with wandb.init(
        entity=entity,
        project=PROJECT,
        group=GROUP,
        name="LIME_summary",
        job_type="summary",
    ) as run:
        for filename in ("summary.json", "additional_summary.json"):
            path = RESULTS / filename
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8-sig"))
                metrics = flatten_numbers(data, path.stem)
                if metrics:
                    run.log(metrics)

        artifact = wandb.Artifact(
            "lime_2016_experiment_results",
            type="experiment-results",
        )

        count = 0
        for path in iter_artifact_files(RESULTS):
            artifact.add_file(str(path), name=path.relative_to(RESULTS).as_posix())
            count += 1

        if count:
            run.log_artifact(artifact)

        print("Summary:", run.url)
        print("Uploaded result files:", count)

    print("W&B HOÀN TẤT")


if __name__ == "__main__":
    main()
