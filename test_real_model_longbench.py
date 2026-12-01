import json
import importlib.util
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

from real_model_longbench import ARCHIVE_MEMBER, answer_f1, generate, read_examples, select_examples


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        length = int(messages[0]["content"].split("Document:\n")[1].split("\n", 1)[0])
        return [0] * length


def example(identifier, length):
    return {"_id": identifier, "input": "Question?", "context": str(length), "answers": ["A test"]}


class LongBenchTests(unittest.TestCase):
    def test_selects_by_actual_token_count_and_is_reproducible(self):
        examples = [example("a", 2048), example("b", 2049), example("c", 4096),
                    example("d", 4097), example("e", 8192), example("f", 8193)]
        first, counts, skipped = select_examples(examples, FakeTokenizer(), 1, 42)
        second, _, _ = select_examples(examples, FakeTokenizer(), 1, 42)
        self.assertEqual(counts, {"1-2048": 1, "2049-4096": 2, "4097-8192": 2})
        self.assertEqual(skipped, 1)
        self.assertEqual([(bucket, row["_id"]) for bucket, row, _ in first],
                         [(bucket, row["_id"]) for bucket, row, _ in second])

    def test_qa_f1_uses_best_reference_and_handles_empty_answer(self):
        self.assertAlmostEqual(answer_f1("The BLUE bird!", ["blue", "blue bird"]), 1.0)
        self.assertEqual(answer_f1("", ["answer"]), 0.0)
        self.assertAlmostEqual(answer_f1("blue bird", ["blue fish"]), 0.5)

    def test_reads_only_requested_archive_member_and_validates_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr(ARCHIVE_MEMBER, json.dumps(example("a", 4)) + "\n")
            self.assertEqual(list(read_examples(path))[0]["_id"], "a")
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr(ARCHIVE_MEMBER, json.dumps({"_id": "bad"}) + "\n")
            with self.assertRaisesRegex(ValueError, "line 1"):
                list(read_examples(path))

    def test_cuda_generation_tracks_first_token_decode_and_eos(self):
        if importlib.util.find_spec("torch") is None:
            self.skipTest("PyTorch not installed")
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

        calls = []

        class FakeModel:
            generation_config = SimpleNamespace(eos_token_id=2)

            def model(self, input_ids, attention_mask, past_key_values, **kwargs):
                calls.append((input_ids.shape[1], attention_mask.shape[1], past_key_values))
                hidden = torch.zeros((1, input_ids.shape[1], 3), device=input_ids.device)
                return SimpleNamespace(last_hidden_state=hidden, past_key_values=len(calls))

            def lm_head(self, hidden):
                logits = torch.zeros((1, 1, 3), device=hidden.device)
                logits[0, 0, 1 if len(calls) == 1 else 2] = 1
                return logits

        tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens: str(ids))
        result = generate(FakeModel(), tokenizer, [3, 4, 5], 5, torch)
        self.assertEqual(calls, [(3, 3, None), (1, 4, 1)])
        self.assertEqual(result["generated_tokens_including_eos"], 2)
        self.assertTrue(result["ended_with_eos"])
        self.assertIsNotNone(result["tpot_ms"])
        self.assertAlmostEqual(result["generation_ms"], result["ttft_ms"] + result["tpot_ms"])


if __name__ == "__main__":
    unittest.main()
