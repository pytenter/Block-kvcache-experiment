from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets import load_dataset

PROJECT_ROOT = Path("/data/zypan/kvarn-repro")

SOURCES = {
    "aime24": {
        "repo": "HuggingFaceH4/aime_2024",
        "config": None,
        "split": "train",
        "revision": "main",
        "problem_fields": ["problem", "question", "Problem"],
        "answer_fields": ["answer", "Answer", "label"],
        "id_fields": ["id", "ID"],
    },
    "aime25": {
        "repo": "math-ai/aime25",
        "config": None,
        "split": "test",
        "revision": "main",
        "problem_fields": ["problem", "question", "Problem", "Question"],
        "answer_fields": ["answer", "Answer", "label"],
        "id_fields": ["id", "ID"],
    },
}


def first(row: dict[str, Any], fields: list[str]) -> Any:
    for field in fields:
        if field in row and row[field] not in (None, ""):
            return row[field]
    return None


def normalize_answer(raw: Any) -> str:
    s = str(raw).strip().replace(",", "").replace(" ", "")
    value = int(s)
    if value < 0 or value > 999:
        raise ValueError(f"AIME answer outside 000..999: {raw!r}")
    return f"{value:03d}"


def normalize_dataset(name: str, out_dir: Path) -> dict[str, Any]:
    spec = SOURCES[name]
    ds = load_dataset(
        spec["repo"],
        spec["config"],
        split=spec["split"],
        revision=spec["revision"],
        cache_dir=str(PROJECT_ROOT / "hf_cache" / "datasets"),
    )
    rows = []
    seen_problem = set()
    for i, row in enumerate(ds):
        row = dict(row)
        problem = first(row, spec["problem_fields"])
        answer = first(row, spec["answer_fields"])
        sample_id = first(row, spec["id_fields"])
        if problem is None or answer is None:
            raise ValueError(f"{name} row {i} missing problem/answer fields: {sorted(row)}")
        problem = str(problem).strip()
        if problem in seen_problem:
            raise ValueError(f"{name} duplicate problem at row {i}")
        seen_problem.add(problem)
        rows.append({
            "benchmark": name,
            "dataset_index": i,
            "sample_id": str(sample_id if sample_id is not None else f"{name}_{i:02d}"),
            "problem": problem,
            "reference_answer": normalize_answer(answer),
            "answer": normalize_answer(answer),
            "source_row": row,
        })
    if len(rows) != 30:
        raise ValueError(f"{name} expected 30 rows, got {len(rows)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / f"{name}.jsonl"
    jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    meta = {
        "benchmark": name,
        "dataset_repo": spec["repo"],
        "dataset_config": spec["config"],
        "split": spec["split"],
        "revision": spec["revision"],
        "row_count": len(rows),
        "output_jsonl": str(jsonl),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "sample_ids": [r["sample_id"] for r in rows],
        "columns": list(ds.column_names),
    }
    (out_dir / f"{name}_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=["aime24", "aime25", "both"], default="both")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "datasets" / "aime")
    args = ap.parse_args()
    names = ["aime24", "aime25"] if args.benchmark == "both" else [args.benchmark]
    payload = {name: normalize_dataset(name, args.out_dir) for name in names}
    (args.out_dir / "download_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
