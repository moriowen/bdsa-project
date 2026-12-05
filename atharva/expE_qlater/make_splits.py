#!/usr/bin/env python3
"""E1: split token per QA input = first token of the LAST "Question:" in the formatted prompt.

Usage: python3 -I make_splits.py <expA run dir with input_maps> <out splits.json>
Token byte spans rebuilt from byte-level BPE pieces (as in expC_swap/prepare_cases.py).
"""
import gzip, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "expC_swap"))
from prepare_cases import spans_for  # noqa: E402

TASKS = ("multifieldqa_en", "hotpotqa", "qasper")


def main(run_dir, out):
    run_dir, splits = Path(run_dir), {}
    for line in (run_dir / "inputs.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["task"] not in TASKS:
            continue
        m = json.load(gzip.open(run_dir / "input_maps" / f"{row['id']}.json.gz"))
        prompt, spans = spans_for(m)
        b = prompt.rfind(b"Question:")
        assert b > 0, row["id"]
        k = next(i for i, (s, e) in enumerate(spans) if e > b)
        splits[row["id"]] = {"task": row["task"], "split_token": k, "input_tokens": len(spans),
                             "suffix_tokens": len(spans) - k, "suffix_text": prompt[spans[k][0]:].decode("utf-8", "replace")[:200]}
    Path(out).write_text(json.dumps({"rule": "split at first token overlapping the last 'Question:'", "splits": splits}, indent=1, ensure_ascii=False) + "\n")
    print(len(splits), "inputs; suffix tokens", min(v["suffix_tokens"] for v in splits.values()), "-", max(v["suffix_tokens"] for v in splits.values()))


if __name__ == "__main__":
    main(*sys.argv[1:])
