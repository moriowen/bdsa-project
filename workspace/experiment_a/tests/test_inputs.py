import copy
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("experiment_a_prepare", ROOT / "experiment_a/prepare_inputs.py")
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


class Tokenizer:
    """Character-level tokenizer with explicit special tokens for offset tests."""
    is_fast = True
    all_special_ids = [1, 2]
    chat_template = "fixed-test-chat-template"

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids = [ord(c) + 100 for c in text]
        offsets = [(i, i + 1) for i in range(len(text))]
        if add_special_tokens:
            ids.insert(0, 1)
            offsets.insert(0, (0, 0))
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        text = "<user>" + messages[0]["content"] + "</user><assistant>"
        return self(text)["input_ids"] if tokenize else text

    def convert_ids_to_tokens(self, tokens):
        return ["<special>" if t in self.all_special_ids else chr(t - 100) for t in tokens]


class InputTests(unittest.TestCase):
    def row_map(self, task="hotpotqa"):
        source = {"_id": "source1", "context": "Aβ🙂 ends.", "input": "What β?", "answers": ["A"]}
        template = "Body:{context}\nQuestion:{input}" if task != "lcc" else "Code:{context}Next line:"
        tokens, _, _ = prep.encode_source(task, source, template, Tokenizer())
        row = {"id": task + "__source1", "task": task, "source_id": "source1", "evaluation_order": 1,
               "input_ids": tokens, "input_token_count": len(tokens), "input_token_ids_sha256": prep.token_hash(tokens),
               "context": source["context"], "input": source["input"]}
        return row, prep.make_map(row, source, template, Tokenizer())

    def test_chat_map_preserves_unicode_source_and_question(self):
        row, mapped = self.row_map()
        self.assertTrue(prep.validate_map(mapped, row))
        kinds = {r["kind"] for r in mapped["tokens"]}
        self.assertTrue({"body", "question", "instruction"} <= kinds)
        beta = [r for r in mapped["tokens"] if r["text"] == "β"]
        self.assertEqual(len(beta), 2)
        self.assertEqual(beta[0]["source_spans"][0]["char_span"], [1, 2])
        self.assertEqual(beta[1]["source_spans"][0]["field"], "input")

    def test_lcc_has_one_bos_and_no_chat_wrapper(self):
        row, mapped = self.row_map("lcc")
        self.assertEqual(row["input_ids"][0], 1)
        self.assertEqual(row["input_ids"].count(1), 1)
        self.assertEqual(mapped["tokens"][0]["kind"], "special")
        self.assertNotIn("<user>", mapped["formatted_prompt"])

    def test_map_corruption_rejected(self):
        row, mapped = self.row_map()
        mapped["tokens"][8]["token_id"] += 1
        with self.assertRaisesRegex(ValueError, "token identity"):
            prep.validate_map(mapped, row)
        row, mapped = self.row_map()
        item = next(r for r in mapped["tokens"] if r["source_spans"])
        item["source_spans"] = []
        with self.assertRaisesRegex(ValueError, "source overlap"):
            prep.validate_map(mapped, row)

    def test_selection_is_order_independent_and_split_by_length(self):
        candidates = [{"source_id": str(i), "input_token_count": i + 100, "eligible": True} for i in range(25)]
        first = prep.select_half_samples(candidates, 5, "salt/", "qasper")
        second = prep.select_half_samples(list(reversed(candidates)), 5, "salt/", "qasper")
        self.assertEqual(first, second)
        self.assertEqual(len(first), 10)
        self.assertTrue(all(r["input_token_count"] <= 111 for r in first if r["length_group"] == "short"))
        self.assertTrue(all(r["input_token_count"] >= 112 for r in first if r["length_group"] == "long"))
        with self.assertRaisesRegex(ValueError, "insufficient"):
            prep.select_half_samples(candidates[:9], 5, "salt/", "qasper")

    def test_capacity_prefilter_detects_short_pyramid_budget(self):
        cfg = json.loads((ROOT / "experiment_a/config.json").read_text())
        model = json.loads((ROOT / "model_metadata/config.json").read_text())
        heads = [[120] * 32 for _ in range(32)]
        short = prep.structural_capacity(cfg, model, 220, heads)
        long = prep.structural_capacity(cfg, model, 221, heads)
        self.assertFalse(short["pyramidkv"]["structurally_eligible"])
        self.assertTrue(long["pyramidkv"]["structurally_eligible"])
        self.assertEqual(long["pyramidkv"]["predicted_logical_bytes_min"], 16 * 1024 * 1024)
        self.assertTrue(long["adakv"]["structurally_eligible"])
        self.assertFalse(prep.structural_capacity(cfg, model, 64, heads)["snapkv"]["structurally_eligible"])

    def test_immutable_resume_and_changed_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frozen.json"
            prep.immutable_json(path, {"a": 1})
            prep.immutable_json(path, {"a": 1})
            with self.assertRaisesRegex(ValueError, "differs"):
                prep.immutable_json(path, {"a": 2})
            self.assertEqual(json.loads(path.read_text()), {"a": 1})

    def test_archive_raw_file_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            archive = path / "data.zip"
            content = b'{"_id":"a"}\n'
            with zipfile.ZipFile(archive, "w") as zipped:
                zipped.writestr("data/hotpotqa.jsonl", content)
            (path / "hotpotqa.jsonl").write_bytes(content)
            config = {"experiment_a": {"tasks": {"hotpotqa": {}}, "source_archive_sha256": prep.digest(archive)},
                      "sources": {"dataset_repository": "test", "dataset_revision": "fixed"}}
            result = prep.archive_provenance(archive, path, config)
            self.assertEqual(result["task_files"]["hotpotqa"]["sha256"], hashlib.sha256(content).hexdigest())
            (path / "hotpotqa.jsonl").write_text("changed")
            with self.assertRaisesRegex(ValueError, "differs from pinned archive"):
                prep.archive_provenance(archive, path, config)

    def test_full_preparation_freezes_50_and_detects_resume_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root, data, model, run = [base / n for n in ("root", "data", "model", "run")]
            for path in (root / "model_metadata", data, model, root / "vendor/LongBench/LongBench/config"):
                path.mkdir(parents=True)
            cfg = json.loads((ROOT / "experiment_a/config.json").read_text())
            model_config = json.loads((ROOT / "model_metadata/config.json").read_text())
            for name in prep.METADATA_FILES:
                value = model_config if name == "config.json" else {"chat_template": Tokenizer.chat_template} if name == "tokenizer_config.json" else {}
                for dest in (root / "model_metadata" / name, model / name):
                    dest.write_text(json.dumps(value))
            official = root / "vendor/LongBench"
            promptfile = official / "LongBench/config/dataset2prompt.json"
            limitfile = official / "LongBench/config/dataset2maxlen.json"
            promptfile.write_text(json.dumps({t: "{context}\n{input}" if t != "lcc" else "{context}" for t in prep.TASKS}))
            limitfile.write_text(json.dumps({t: v[0] for t, v in prep.TASKS.items()}))
            (official / "SOURCE.json").write_text(json.dumps({"revision": cfg["sources"]["longbench_commit"],
                "files": {p.relative_to(official).as_posix(): prep.digest(p) for p in (promptfile, limitfile)}}))
            archive = base / "data.zip"
            with zipfile.ZipFile(archive, "w") as zipped:
                for task in prep.TASKS:
                    raw = b"".join(prep.json_bytes({"_id": f"q{i:02}", "context": "X" * (300 + i * 10),
                                                  "input": "Q", "answers": ["A"]}) + b"\n" for i in range(20))
                    (data / (task + ".jsonl")).write_bytes(raw)
                    zipped.writestr(task + ".jsonl", raw)
            cfg["experiment_a"]["source_archive_sha256"] = prep.digest(archive)
            configfile = base / "config.json"
            configfile.write_text(json.dumps(cfg))
            with patch.object(prep, "head_capacity_rows", return_value=[[120] * 32 for _ in range(32)]):
                result = prep.prepare(configfile, data, model, run, archive, Tokenizer(), root)
                again = prep.prepare(configfile, data, model, run, archive, Tokenizer(), root)
                self.assertEqual(result, again)
                rows = [json.loads(x) for x in (run / "inputs.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 50)
                for row in rows:
                    with gzip.open(run / row["input_map_path"], "rt") as stream:
                        self.assertTrue(prep.validate_map(json.load(stream), row))
                cfg["generation"]["random_seed"] = 99
                configfile.write_text(json.dumps(cfg))
                with self.assertRaisesRegex(ValueError, "Frozen input artifact differs"):
                    prep.prepare(configfile, data, model, run, archive, Tokenizer(), root)


if __name__ == "__main__":
    unittest.main()
