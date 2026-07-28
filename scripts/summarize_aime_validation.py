import argparse
import csv
import json
import statistics
from pathlib import Path


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def summarize_run(name, rows):
    total = len(rows)
    correct = sum(bool(row["correct"]) for row in rows)
    return [
        name,
        str(correct),
        str(total),
        f"{correct / total:.2%}" if total else "nan",
        f"{statistics.mean(row['generated_tokens'] for row in rows):.1f}" if total else "nan",
        f"{statistics.median(row['generated_tokens'] for row in rows):.1f}" if total else "nan",
        str(sum(bool(row["hit_max_new_tokens"]) for row in rows)),
        str(sum(not bool(row["answer_extraction_success"]) for row in rows)),
        f"{sum(float(row['runtime_seconds']) for row in rows):.1f}",
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp16", required=True)
    parser.add_argument("--channel", required=True)
    parser.add_argument("--block", required=True)
    parser.add_argument("--out-prefix", required=True)
    args = parser.parse_args()

    runs = {
        "FP16": load(args.fp16),
        "Channel": load(args.channel),
        "Block": load(args.block),
    }
    rows = [summarize_run(name, run_rows) for name, run_rows in runs.items()]

    by_problem = {name: {row["problem_id"]: row for row in run_rows} for name, run_rows in runs.items()}
    ids = sorted(by_problem["FP16"])
    paired_rows = []
    for problem_id in ids:
        paired_rows.append(
            [
                str(problem_id),
                *[str(int(by_problem[name][problem_id]["correct"])) for name in runs],
                *[str(by_problem[name][problem_id]["generated_tokens"]) for name in runs],
            ]
        )

    channel = by_problem["Channel"]
    block = by_problem["Block"]
    counts = {"both_correct": 0, "block_only": 0, "channel_only": 0, "both_wrong": 0}
    for problem_id in ids:
        if block[problem_id]["correct"] and channel[problem_id]["correct"]:
            key = "both_correct"
        elif block[problem_id]["correct"]:
            key = "block_only"
        elif channel[problem_id]["correct"]:
            key = "channel_only"
        else:
            key = "both_wrong"
        counts[key] += 1

    lines = [
        "# AIME validation",
        "",
        "| Method | Correct | Total | Accuracy | Avg generated tokens | Median generated tokens | Hit max count | Extraction failures | Runtime |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *["| " + " | ".join(row) + " |" for row in rows],
        "",
        "## Paired",
        "| Problem | FP16 | Channel | Block | FP16 tokens | Channel tokens | Block tokens |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *["| " + " | ".join(row) + " |" for row in paired_rows],
        "",
        f"Channel/Block: {counts}",
    ]

    prefix = Path(args.out_prefix)
    prefix.with_suffix(".md").write_text("\n".join(lines) + "\n")
    with prefix.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "method",
                "correct",
                "total",
                "accuracy",
                "avg_tokens",
                "median_tokens",
                "hit_max",
                "extraction_failures",
                "runtime",
            ]
        )
        writer.writerows(rows)


if __name__ == "__main__":
    main()
