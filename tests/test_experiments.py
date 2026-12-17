import argparse
import contextlib
import io
import json
import logging
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from nnsight import TransformersModel
from nnsight.intervention.backends.display import StatusDisplay
from nnsight.schema.response import Status
from rich.console import Console
from tokenizers import Tokenizer, models
from transformers import (Gemma4UnifiedAudioConfig, Gemma4UnifiedConfig, Gemma4UnifiedForConditionalGeneration,
                          Gemma4UnifiedTextConfig, Gemma4UnifiedVisionConfig, LlamaConfig, LlamaForCausalLM,
                          PreTrainedTokenizerFast)

import experiments
from ndif_backend import collect_ab_vectors, collect_ab_vectors_grouped, generate_ids, generate_ids_grouped


class Pieces:
    unk_token_id = -1
    eos_token_id = 9
    tokens = {1: "reasoning", 2: "</output", 3: "_reasoning>", 4: " answer", 5: "<|eot_id|>",
              6: "</think>", 7: "<|im_end|>", 8: "<channel|>", 9: "<turn|>"}

    def encode(self, text, add_special_tokens=False):
        return [next((k for k, v in self.tokens.items() if v == text), -1)]

    def decode(self, ids, **kwargs):
        return "".join(self.tokens[i] for i in ids)


class ExperimentTests(unittest.TestCase):
    def test_two_gpu_model_load_requires_two_devices_and_valid_map(self):
        tokenizer = SimpleNamespace(padding_side="right", pad_token_id=1)
        raw_model = SimpleNamespace(hf_device_map={"model.layers.0": 0, "model.layers.1": 1})
        model = SimpleNamespace(tokenizer=tokenizer, pipeline=SimpleNamespace(model=raw_model))
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.device_count", return_value=2), \
             patch("torch.cuda.mem_get_info", return_value=(1000, 1000)), \
             patch("nnsight.TransformersModel", return_value=model) as constructor:
            experiments.load_model("llama31", local=True, gpus=2)
            self.assertEqual(constructor.call_args.kwargs["device_map"], "balanced")
            self.assertEqual(constructor.call_args.kwargs["max_memory"], {0: 850, 1: 850})
            raw_model.hf_device_map = {"model": 0}
            with self.assertRaisesRegex(RuntimeError, "all 2 GPUs"):
                experiments.load_model("llama31", local=True, gpus=2)
            raw_model.hf_device_map = {"layer0": 0, "layer1": 1, "layer2": "cpu"}
            with self.assertRaisesRegex(RuntimeError, "all 2 GPUs"):
                experiments.load_model("llama31", local=True, gpus=2)
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.device_count", return_value=1):
            with self.assertRaisesRegex(RuntimeError, "2 visible CUDA GPUs"):
                experiments.load_model("llama31", local=True, gpus=2)

    def test_four_gpu_model_load_requires_all_four_devices(self):
        tokenizer = SimpleNamespace(padding_side="right", pad_token_id=1)
        raw_model = SimpleNamespace(hf_device_map={f"layer{i}": f"cuda:{i}" for i in range(4)})
        model = SimpleNamespace(tokenizer=tokenizer, pipeline=SimpleNamespace(model=raw_model))
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.device_count", return_value=4), \
             patch("torch.cuda.mem_get_info", return_value=(1000, 1000)), \
             patch("nnsight.TransformersModel", return_value=model) as constructor:
            experiments.load_model("qwen3", local=True, gpus=4)
            self.assertEqual(constructor.call_args.kwargs["device_map"], "balanced")
            self.assertEqual(constructor.call_args.kwargs["max_memory"], {0: 850, 1: 850, 2: 850, 3: 850})
            raw_model.hf_device_map.pop("layer3")
            with self.assertRaisesRegex(RuntimeError, "all 4 GPUs"):
                experiments.load_model("qwen3", local=True, gpus=4)
            raw_model.hf_device_map["layer3"] = "cpu"
            with self.assertRaisesRegex(RuntimeError, "all 4 GPUs"):
                experiments.load_model("qwen3", local=True, gpus=4)
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.device_count", return_value=3):
            with self.assertRaisesRegex(RuntimeError, "4 visible CUDA GPUs"):
                experiments.load_model("qwen3", local=True, gpus=4)

    def test_local_cli_passes_four_gpu_selection_to_model(self):
        argv = ["experiments.py", "dev", "--backend", "local", "--gpus", "4", "--model", "qwen3"]
        with patch.object(sys, "argv", argv), \
             patch.object(experiments, "load_model", return_value=(None, None)) as load, \
             patch.object(experiments, "run_command",
                          side_effect=lambda args, parser, get_model, **kwargs: get_model()), \
             contextlib.redirect_stdout(io.StringIO()):
            experiments.main()
            load.assert_called_once_with("qwen3", local=True, gpus=4)

    def test_progress_preserves_ndif_logs_and_redraws(self):
        class Terminal(io.StringIO):
            def isatty(self):
                return True

        terminal = Terminal()
        with patch("sys.stdout", terminal), patch("sys.stderr", terminal):
            logger = logging.getLogger("test-progress-output")
            handler = logging.StreamHandler(sys.stderr)
            logger.addHandler(handler)
            try:
                with experiments.progress_display() as progress:
                    task = progress.add_task("workflow", total=2)
                    display = StatusDisplay()
                    display.update(SimpleNamespace(status=Status.QUEUED, id="job", description="waiting"))
                    for _ in range(4):
                        display.refresh()
                    display.update(SimpleNamespace(status=Status.LOG, id="job", description="streamed log"))
                    logger.warning("diagnostic log")
                    print("other output")
                    display.update(SimpleNamespace(status=Status.COMPLETED, id="job", description="done"))
                    progress.advance(task)
                self.assertIs(handler.stream, terminal)
            finally:
                logger.removeHandler(handler)
            self.assertIs(sys.stdout, terminal)
            self.assertIs(sys.stderr, terminal)
        output = terminal.getvalue()
        self.assertIn("streamed log", output)
        self.assertIn("diagnostic log", output)
        self.assertIn("other output", output)
        self.assertIn("COMPLETED", output)
        self.assertIn("workflow", output[output.index("streamed log"):])

    def test_ndif_spinner_updates_do_not_create_log_lines(self):
        stream = io.StringIO()
        progress = unittest.mock.Mock()
        progress.add_task.return_value = 1
        output = experiments.NDIFOutput(stream, progress)
        for _ in range(5):
            output.write("\r\033[K[abc] QUEUED waiting")
        self.assertEqual(stream.getvalue(), "")
        output.write("\r\033[K[abc] LOG message\n")
        output.write("\r\033[K[abc] COMPLETED done\n")
        self.assertEqual(stream.getvalue(), "[abc] LOG message\n[abc] COMPLETED done\n")
        self.assertEqual(progress.update.call_count, 6)

    def test_progress_advances_after_work_and_cleans_up_on_failure(self):
        progress = unittest.mock.Mock()
        progress.add_task.return_value = 7
        iterator = experiments.track([1, 2], progress, "batches")
        self.assertEqual(next(iterator), 1)
        progress.advance.assert_not_called()
        self.assertEqual(next(iterator), 2)
        progress.advance.assert_called_once_with(7)
        iterator.close()
        progress.advance.assert_called_once_with(7)
        progress.remove_task.assert_called_once_with(7)

    def test_generation_token_count_is_visible_while_batch_runs(self):
        class Terminal(io.StringIO):
            def isatty(self):
                return True

        terminal = Terminal()
        with patch("sys.stdout", terminal), patch("sys.stderr", terminal), \
             patch.object(experiments, "Console",
                          side_effect=lambda file: Console(file=file, force_terminal=True, width=100)):
            with experiments.progress_display() as progress:
                streamer = experiments.GenerationProgress(progress, 4)
                streamer.put(torch.tensor([[1, 2]]))
                streamer.put(torch.tensor([3]))
                progress.refresh()
                streamer.end()
                streamer.close()
        output = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", terminal.getvalue())
        self.assertIn("1/4 tokens", output)

    def test_token_progress_is_local_only_and_cleans_up_on_failure(self):
        tok = Pieces()
        tok.pad_token_id = 0
        question = {"qid": "q0", "dataset": "example", "row": 0}
        spec = {"batch": 1, "seed": 3, "adapter": "qwen3", "constraint": "lowercase_thinking",
                "thinking_limit": 100}
        for local in (True, False):
            with self.subTest(local=local):
                progress = unittest.mock.Mock()
                progress.add_task.side_effect = [1, 2]

                def generate(model, inputs, vec, layer, all_tokens, interval, seed, kwargs, **extra):
                    self.assertEqual("streamer" in kwargs, local)
                    raise RuntimeError("interrupted generation")

                with patch.object(experiments, "LOCAL_EXECUTION", local), \
                     patch.object(experiments, "prompt_ids", return_value=[2, 10]), \
                     patch.object(experiments, "generate_ids", side_effect=generate):
                    with self.assertRaisesRegex(RuntimeError, "interrupted generation"):
                        experiments.build_records(tok, None, [question], "baseline", spec, progress=progress)
                if local:
                    progress.remove_task.assert_any_call(2)

    def test_completed_and_total_counts_remain_visible_with_long_labels(self):
        class Terminal(io.StringIO):
            def isatty(self):
                return True

        for unit in ("tasks", "conditions"):
            with self.subTest(unit=unit):
                terminal = Terminal()
                with patch("sys.stdout", terminal), patch("sys.stderr", terminal), \
                     patch.object(experiments, "Console",
                                  side_effect=lambda file: Console(file=file, force_terminal=True, width=50)):
                    with experiments.progress_display() as progress:
                        iterator = experiments.track(range(3), progress, "a very long condition name " * 4,
                                                     unit=unit)
                        next(iterator)
                        progress.refresh()
                        next(iterator)
                        print("NDIF streamed log")
                        progress.refresh()
                        iterator.close()
                output = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", terminal.getvalue())
                self.assertIn(f"0/3 {unit}", output)
                self.assertIn(f"1/3 {unit}", output[output.index("NDIF streamed log"):])

    def test_redirected_output_keeps_separate_plain_streams(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            with experiments.progress_display() as progress:
                self.assertIsNone(progress)
                print("out")
                print("error", file=sys.stderr)
        self.assertEqual(stdout.getvalue(), "out\n")
        self.assertEqual(stderr.getvalue(), "error\n")

    def test_batch_checkpoints_resume_generation_and_scoring(self):
        tok = Pieces()
        tok.pad_token_id = 0
        questions = [{"qid": f"q{i}", "dataset": "example", "row": i} for i in range(5)]
        sample = {"correct_answer": "A", "options": ["yes", "no"], "question": "Question"}
        spec = {"batch": 2, "seed": 3, "adapter": "qwen3", "constraint": "lowercase_thinking",
                "thinking_limit": 100}
        calls = []
        fail = [True]

        def generate(model, inputs, vec, layer, all_tokens, interval, seed, kwargs, **extra):
            calls.append(seed)
            if fail[0] and seed == 3002:
                raise RuntimeError("interrupted generation")
            return torch.cat((inputs["input_ids"], torch.tensor([[1, 6]] * len(inputs["input_ids"]))), dim=1)

        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(experiments, "prompt_ids", side_effect=lambda *args: [2, args[1]["row"] + 10]), \
             patch.object(experiments, "samples", return_value={i: sample for i in range(5)}), \
             patch.object(experiments, "generate_ids", side_effect=generate), \
             contextlib.redirect_stdout(io.StringIO()):
            checkpoint = (Path(tmp), {"qids": [q["qid"] for q in questions], "vectors": "original"})
            with self.assertRaisesRegex(RuntimeError, "interrupted generation"):
                experiments.build_records(tok, None, questions, "baseline", spec, checkpoint=checkpoint)
            with self.assertRaisesRegex(ValueError, "checkpoint does not match"):
                experiments.build_records(tok, None, questions, "baseline", spec,
                                          checkpoint=(Path(tmp), {"vectors": "changed"}))
            first_batch = Path(tmp) / "generation_0.jsonl"
            original = first_batch.read_bytes()
            damaged = experiments.read_jsonl(first_batch)
            damaged[1]["reasoning"] = "changed"
            experiments.write_jsonl(first_batch, damaged)
            with self.assertRaisesRegex(ValueError, "checkpoint does not match"):
                experiments.build_records(tok, None, questions, "baseline", spec, checkpoint=checkpoint)
            first_batch.write_bytes(original)
            calls.clear()
            fail[0] = False
            resumed = experiments.build_records(tok, None, questions, "baseline", spec, checkpoint=checkpoint)
            self.assertEqual(calls, [3002, 3004])
            reference = experiments.build_records(tok, None, questions, "baseline", spec)
            self.assertEqual(resumed, reference)

            score_calls = []
            score_fail = [True]

            def score(model, inputs, letter_ids):
                score_calls.append(inputs["input_ids"].shape[0])
                if score_fail[0] and len(score_calls) == 2:
                    raise RuntimeError("interrupted scoring")
                return torch.tensor([[2.0, 1.0]] * len(inputs["input_ids"]))

            with patch.object(experiments, "grade", return_value=True), \
                 patch.object(experiments, "token_id", return_value=1), \
                 patch.object(experiments, "answer_logits", side_effect=score):
                with self.assertRaisesRegex(RuntimeError, "interrupted scoring"):
                    experiments.score_records(tok, None, resumed, spec, checkpoint=checkpoint)
                score_calls.clear()
                score_fail[0] = False
                experiments.score_records(tok, None, resumed, spec, checkpoint=checkpoint)
                self.assertEqual(score_calls, [2, 1])
                experiments.score_records(tok, None, reference, spec)
                self.assertEqual(resumed, reference)

    def test_grouped_batches_resume_across_session_sizes(self):
        tok = Pieces()
        tok.pad_token_id = 0
        questions = [{"qid": f"q{i}", "dataset": "example", "row": i} for i in range(8)]
        sample = {"correct_answer": "A", "options": ["yes", "no"], "question": "Question"}
        spec = {"batch": 2, "seed": 3, "adapter": "qwen3", "constraint": "lowercase_thinking",
                "thinking_limit": 100}
        calls = []

        def result(inputs):
            return torch.cat((inputs["input_ids"], torch.tensor([[1, 6]] * len(inputs["input_ids"]))), dim=1)

        def generate(model, inputs, vec, layer, prompt, win, seed, kwargs, **extra):
            calls.append(seed)
            return result(inputs)

        def grouped(model, jobs, layer, prompt, win, kwargs, **extra):
            calls.append([job[2] for job in jobs])
            if jobs[0][2] == 3004:
                raise RuntimeError("interrupted session")
            return [result(inputs) for inputs, _, _ in jobs]

        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(experiments, "prompt_ids", side_effect=lambda *args: [2, args[1]["row"] + 10]), \
             patch.object(experiments, "samples", return_value={i: sample for i in range(8)}), \
             patch.object(experiments, "generate_ids", side_effect=generate), \
             patch.object(experiments, "generate_ids_grouped", side_effect=grouped), \
             contextlib.redirect_stdout(io.StringIO()):
            checkpoint = (Path(tmp), {"qids": [q["qid"] for q in questions]})
            with self.assertRaisesRegex(RuntimeError, "interrupted session"):
                experiments.build_records(tok, None, questions, "baseline", spec, checkpoint=checkpoint,
                                          session_batches=2)
            self.assertEqual(calls, [[3000, 3002], [3004, 3006]])
            self.assertEqual(sorted(p.name for p in Path(tmp).glob("generation_*.jsonl")),
                             ["generation_0.jsonl", "generation_2.jsonl"])
            calls.clear()
            resumed = experiments.build_records(tok, None, questions, "baseline", spec, checkpoint=checkpoint)
            self.assertEqual(calls, [3004, 3006])
            reference = experiments.build_records(tok, None, questions, "baseline", spec)
            self.assertEqual(resumed, reference)

            score_calls = []
            def score_group(model, batches, letter_ids):
                score_calls.append(len(batches))
                if len(score_calls) == 2:
                    raise RuntimeError("interrupted scoring session")
                return [torch.tensor([[2.0, 1.0]] * len(batch["input_ids"])) for batch in batches]

            def score(model, inputs, letter_ids):
                score_calls.append(len(inputs["input_ids"]))
                return torch.tensor([[2.0, 1.0]] * len(inputs["input_ids"]))

            with patch.object(experiments, "grade", return_value=True), \
                 patch.object(experiments, "token_id", return_value=1), \
                 patch.object(experiments, "answer_logits", side_effect=score), \
                 patch.object(experiments, "answer_logits_grouped", side_effect=score_group):
                with self.assertRaisesRegex(RuntimeError, "interrupted scoring session"):
                    experiments.score_records(tok, None, resumed, spec, checkpoint=checkpoint, session_batches=2)
                self.assertEqual(score_calls, [2, 2])
                score_calls.clear()
                experiments.score_records(tok, None, resumed, spec, checkpoint=checkpoint)
                self.assertEqual(score_calls, [2, 2])
                experiments.score_records(tok, None, reference, spec)
                self.assertEqual(resumed, reference)

    def test_grouped_vector_session_checkpoints_and_resumes(self):
        def fake_records(tokenizer, model, questions, mode, spec, **kwargs):
            return [{**q, "prompt_ids": [q["row"] + 1], "think_ids": [1], "reasoning": "text"}
                    for q in questions]

        calls = []

        def collect_one(model, instructed, baseline, it, bt, layers, **kwargs):
            calls.append(instructed[0])
            value = torch.full((1, 2), float(instructed[0]))
            return value, value * 2, torch.ones(1), value * 3

        def collect_group(model, questions, layers, **kwargs):
            calls.append([q[0][0] for q in questions])
            if len(calls) == 2:
                raise RuntimeError("interrupted vector session")
            return [(torch.full((1, 2), float(q[0][0])), torch.full((1, 2), float(q[0][0]) * 2),
                     torch.ones(1), torch.full((1, 2), float(q[0][0]) * 3)) for q in questions]

        args = ["--datasets", "mmlu_pro", "--train", "4", "--dev", "1", "--test", "1"]
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(experiments, "OUT", Path(tmp)), \
             patch.object(experiments, "load_model", return_value=(None, None)), \
             patch.object(experiments, "layers_for", return_value=[1]), \
             patch.object(experiments, "build_records", side_effect=fake_records), \
             patch.object(experiments, "collect_ab_vectors", side_effect=collect_one), \
             patch.object(experiments, "collect_ab_vectors_grouped", side_effect=collect_group), \
             contextlib.redirect_stdout(io.StringIO()):
            with patch.object(sys, "argv", ["experiments.py", "calibrate", *args]):
                experiments.main()
            with patch.object(sys, "argv", ["experiments.py", "vectors", *args, "--session-batches", "2"]):
                with self.assertRaisesRegex(RuntimeError, "interrupted vector session"):
                    experiments.main()
            root = next(Path(tmp).glob("qwen3/lowercase_thinking/*"))
            self.assertEqual(len(list((root / "checkpoints" / "vectors").glob("*.pt"))), 2)
            calls.clear()
            with patch.object(sys, "argv", ["experiments.py", "vectors", *args]):
                experiments.main()
            self.assertEqual(len(calls), 2)
            vectors = torch.load(root / "vectors.pt", weights_only=True)
            questions = experiments.split_questions(["mmlu_pro"], 4, 1, 1, 1)["train"]
            expected = sum(q["row"] + 1 for q in questions) / len(questions)
            torch.testing.assert_close(vectors["A"], torch.full((1, 2), expected))

    def test_grouped_keyword_session_checkpoints_and_resumes(self):
        args = argparse.Namespace(model="qwen3", constraint="word_suppression", datasets=["mmlu_pro"],
                                  train=1, dev=3, test=3, seed=1, thinking_limit=8192,
                                  calibration_limit=2048, batch=2, keyword_donors=8)
        flags = ["--constraint", "word_suppression", "--datasets", "mmlu_pro", "--train", "1",
                 "--dev", "3", "--test", "3"]
        calls = []

        def grouped(model, batches, baseline, layers, **kwargs):
            calls.append(len(batches))
            if len(calls) == 2:
                raise RuntimeError("interrupted keyword session")
            return [torch.ones(1, 2) for _ in batches]

        def single(model, instructed, baseline, layers, **kwargs):
            calls.append(1)
            return torch.ones(1, 2)

        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(experiments, "OUT", Path(tmp)), \
             patch.object(experiments, "load_model",
                          return_value=(type("Tokenizer", (), {"pad_token_id": 0})(), None)), \
             patch.object(experiments, "prompt_ids", return_value=[1, 2]), \
             patch.object(experiments, "collect_prompt_contrast", side_effect=single), \
             patch.object(experiments, "collect_prompt_contrasts_grouped", side_effect=grouped), \
             contextlib.redirect_stdout(io.StringIO()):
            spec = experiments.config(args)
            root = experiments.experiment_dir(spec)
            root.mkdir(parents=True)
            torch.save({"spec": spec, "layers": [1], "A": torch.ones(1, 2)}, root / "vectors.pt")
            with patch.object(sys, "argv", ["experiments.py", "keywords", *flags, "--session-batches", "2"]):
                with self.assertRaisesRegex(RuntimeError, "interrupted keyword session"):
                    experiments.main()
            self.assertEqual(len(list((root / "keyword_parts").glob("*.pt"))), 2)
            calls.clear()
            with patch.object(sys, "argv", ["experiments.py", "keywords", *flags]):
                experiments.main()
            self.assertEqual(len(calls), 4)
            saved = torch.load(root / "keywords.pt", weights_only=True)
            self.assertEqual(len(saved["vectors"]), 6)

    def test_vector_checkpoint_resumes_and_checks_calibration(self):
        def fake_records(tokenizer, model, questions, mode, spec, **kwargs):
            return [{**q, "prompt_ids": [q["row"] + 1], "think_ids": [1], "reasoning": "text"}
                    for q in questions]

        calls = []
        fail = [True]

        def collect(model, instructed, baseline, it, bt, layers, **kwargs):
            calls.append(instructed[0])
            if fail[0] and len(calls) == 2:
                raise RuntimeError("interrupted vectors")
            value = torch.full((1, 2), float(instructed[0]))
            return value, value * 2, torch.ones(1), value * 3

        args = ["--datasets", "mmlu_pro", "--train", "3", "--dev", "1", "--test", "1"]
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(experiments, "OUT", Path(tmp)), \
             patch.object(experiments, "load_model", return_value=(None, None)), \
             patch.object(experiments, "layers_for", return_value=[1]), \
             patch.object(experiments, "build_records", side_effect=fake_records), \
             patch.object(experiments, "collect_ab_vectors", side_effect=collect), \
             contextlib.redirect_stdout(io.StringIO()):
            with patch.object(sys, "argv", ["experiments.py", "calibrate", *args]):
                experiments.main()
            with patch.object(sys, "argv", ["experiments.py", "vectors", *args]):
                with self.assertRaisesRegex(RuntimeError, "interrupted vectors"):
                    experiments.main()
                root = next(Path(tmp).glob("qwen3/lowercase_thinking/*"))
                calibration = root / "calibration_baseline.jsonl"
                original = calibration.read_bytes()
                calibration.write_bytes(original + b"\n")
                with self.assertRaisesRegex(ValueError, "vector checkpoint does not match"):
                    experiments.main()
                calibration.write_bytes(original)
                calls.clear()
                fail[0] = False
                experiments.main()
                self.assertEqual(len(calls), 2)
                vectors = torch.load(root / "vectors.pt", weights_only=True)
                questions = experiments.split_questions(["mmlu_pro"], 3, 1, 1, 1)["train"]
                expected = sum(q["row"] + 1 for q in questions) / len(questions)
                torch.testing.assert_close(vectors["A"], torch.full((1, 2), expected))
                self.assertFalse(list((root / "checkpoints" / "vectors").glob("*.pt")))

    def test_individual_dev_resumes_partial_condition(self):
        tok = Pieces()
        tok.pad_token_id = 0
        args = argparse.Namespace(model="qwen3", constraint="lowercase_thinking", datasets=["mmlu_pro"],
                                  train=1, dev=3, test=1, seed=1, thinking_limit=8192,
                                  calibration_limit=2048, batch=2, keyword_donors=8)
        argv = ["experiments.py", "dev", "--datasets", "mmlu_pro", "--train", "1", "--dev", "3",
                "--test", "1", "--batch", "2", "--full-layer-sweep", "--only", "baseline"]
        score_calls = []
        fail = [True]

        def generate(model, inputs, vec, layer, all_tokens, interval, seed, kwargs, **extra):
            return torch.cat((inputs["input_ids"], torch.tensor([[1, 6]] * len(inputs["input_ids"]))), dim=1)

        def score(model, inputs, letter_ids):
            score_calls.append(len(inputs["input_ids"]))
            if fail[0] and len(score_calls) == 2:
                raise RuntimeError("interrupted scoring")
            return torch.tensor([[2.0] + [1.0] * 9] * len(inputs["input_ids"]))

        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(experiments, "OUT", Path(tmp)), \
             patch.object(experiments, "load_model", return_value=(tok, None)), \
             patch.object(experiments, "prompt_ids", return_value=[1, 2]), \
             patch.object(experiments, "token_id", return_value=1), \
             patch.object(experiments, "generate_ids", side_effect=generate) as generated, \
             patch.object(experiments, "answer_logits", side_effect=score), \
             patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            spec = experiments.config(args)
            root = experiments.experiment_dir(spec)
            root.mkdir(parents=True)
            vector_path = root / "vectors.pt"
            torch.save({"spec": spec, "layers": [1, 2, 3, 4]}, vector_path)
            with self.assertRaisesRegex(RuntimeError, "interrupted scoring"):
                experiments.main()
            self.assertEqual(generated.call_count, 2)
            sys.argv.remove("--full-layer-sweep")
            original = vector_path.read_bytes()
            torch.save({"spec": spec, "layers": [1, 2, 3, 4], "changed": True}, vector_path)
            with self.assertRaisesRegex(ValueError, "checkpoint does not match"):
                experiments.main()
            vector_path.write_bytes(original)
            score_calls.clear()
            fail[0] = False
            experiments.main()
            self.assertEqual(generated.call_count, 2)
            self.assertEqual(score_calls, [1])
            self.assertEqual(len(experiments.read_jsonl(root / "dev" / "baseline.jsonl")), 3)
            self.assertFalse(list((root / "checkpoints" / "dev" / "baseline").glob("*.jsonl")))

    def test_reduced_sweep_reuses_results_and_limits_selection(self):
        args = argparse.Namespace(model="llama31", constraint="lowercase_thinking", datasets=["mmlu_pro"],
                                  train=1, dev=1, test=1, seed=1, thinking_limit=8192,
                                  calibration_limit=2048, batch=2, keyword_donors=8)
        options = ["--model", "llama31", "--datasets", "mmlu_pro", "--train", "1", "--dev", "1",
                   "--test", "1"]
        layers = [7, 12, 18, 23]

        def fake_records(tokenizer, model, questions, mode, spec, **kwargs):
            return [{**q, "prompt_ids": [1, 2], "think_ids": list(range(40)),
                     "reasoning": "one two three four five six", "complete": True, "truncated": False}
                    for q in questions]

        def fake_score(tokenizer, model, records, spec, **kwargs):
            for record in records:
                record.update(prefix_compliant=True, compliant=True, correct=True)

        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(experiments, "OUT", Path(tmp)), \
             patch.object(experiments, "load_model", return_value=(None, None)), \
             patch.object(experiments, "build_records", side_effect=fake_records) as build, \
             patch.object(experiments, "score_records", side_effect=fake_score), \
             contextlib.redirect_stdout(io.StringIO()):
            spec = experiments.config(args)
            root = experiments.experiment_dir(spec)
            root.mkdir(parents=True)
            torch.save({"spec": spec, "layers": layers, "A": torch.ones(4, 2), "B": torch.ones(4, 2),
                        "random": torch.ones(4, 2), "norm": torch.ones(4),
                        "instructed_mean": torch.ones(4, 2)}, root / "vectors.pt")
            with patch.object(sys, "argv", ["experiments.py", "dev", *options, "--only", "baseline",
                                            "instruction"]):
                experiments.main()
            with patch.object(sys, "argv", ["experiments.py", "dev", *options]):
                experiments.main()
            self.assertEqual(build.call_count, 20)
            self.assertEqual(len(list((root / "dev").glob("*.jsonl"))), 20)
            with patch.object(sys, "argv", ["experiments.py", "select", *options]):
                experiments.main()
            selection = json.loads((root / "selection.json").read_text())
            self.assertEqual(selection["sweep_layers"], [7, 12])
            self.assertTrue(all(selection[name]["layer"] in [7, 12]
                                for name in ("A", "B", "B_last", "adaptive_B", "erase_B")))
            word_conditions = experiments.dev_conditions(selection["sweep_layers"], "word_suppression")
            self.assertEqual(len(word_conditions), 24)
            self.assertEqual(sum(c.get("vector") == "keyword_A" for c in word_conditions), 4)
            with patch.object(sys, "argv", ["experiments.py", "test", *options, "--full-layer-sweep"]):
                with self.assertRaisesRegex(ValueError, "different layer sweep"):
                    experiments.main()
            with patch.object(sys, "argv", ["experiments.py", "dev", *options, "--full-layer-sweep"]):
                experiments.main()
            self.assertEqual(build.call_count, 38)
            self.assertEqual(len(list((root / "dev").glob("*.jsonl"))), 38)
            (root / "selection.json").unlink()
            with patch.object(sys, "argv", ["experiments.py", "select", *options, "--full-layer-sweep"]):
                experiments.main()
            self.assertNotIn("sweep_layers", json.loads((root / "selection.json").read_text()))
            with patch.object(sys, "argv", ["experiments.py", "test", *options]):
                with self.assertRaisesRegex(ValueError, "different layer sweep"):
                    experiments.main()
            with patch.object(sys, "argv", ["experiments.py", "test", *options, "--full-layer-sweep"]):
                experiments.main()
            self.assertEqual(len(list((root / "test").glob("*.jsonl"))), 13)

    def test_grouped_dev_command_submits_sessions(self):
        tok = Pieces()
        tok.pad_token_id = 0
        args = argparse.Namespace(model="qwen3", constraint="lowercase_thinking", datasets=["mmlu_pro"],
                                  train=1, dev=3, test=1, seed=1, thinking_limit=8192,
                                  calibration_limit=2048, batch=2, keyword_donors=8)
        argv = ["experiments.py", "dev", "--datasets", "mmlu_pro", "--train", "1", "--dev", "3",
                "--test", "1", "--batch", "2", "--session-batches", "2", "--only", "baseline"]

        def generate_group(model, jobs, layer, prompt, win, kwargs, **extra):
            return [torch.cat((inputs["input_ids"], torch.tensor([[1, 6]] * len(inputs["input_ids"]))), dim=1)
                    for inputs, _, _ in jobs]

        def score_group(model, inputs, letter_ids):
            return [torch.tensor([[2.0] + [1.0] * 9] * len(batch["input_ids"])) for batch in inputs]

        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(experiments, "OUT", Path(tmp)), \
             patch.object(experiments, "load_model", return_value=(tok, None)), \
             patch.object(experiments, "prompt_ids", return_value=[1, 2]), \
             patch.object(experiments, "token_id", return_value=1), \
             patch.object(experiments, "generate_ids_grouped", side_effect=generate_group) as generate, \
             patch.object(experiments, "answer_logits_grouped", side_effect=score_group) as score, \
             patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            spec = experiments.config(args)
            root = experiments.experiment_dir(spec)
            root.mkdir(parents=True)
            torch.save({"spec": spec, "layers": [1]}, root / "vectors.pt")
            experiments.main()
            self.assertEqual(len(generate.call_args.args[1]), 2)
            self.assertEqual(len(score.call_args.args[1]), 2)
            self.assertEqual(len(experiments.read_jsonl(root / "dev" / "baseline.jsonl")), 3)

    def test_progress_restores_handlers_created_during_failure(self):
        class Terminal(io.StringIO):
            def isatty(self):
                return True

        terminal = Terminal()
        logger = logging.getLogger("test-progress-failure")
        with patch("sys.stdout", terminal), patch("sys.stderr", terminal):
            with self.assertRaisesRegex(RuntimeError, "failure"):
                with experiments.progress_display():
                    handler = logging.StreamHandler(sys.stderr)
                    logger.addHandler(handler)
                    raise RuntimeError("failure")
            try:
                self.assertIs(handler.stream, terminal)
                self.assertIs(sys.stdout, terminal)
                self.assertIs(sys.stderr, terminal)
            finally:
                logger.removeHandler(handler)

    def test_splits_are_disjoint_and_cover_all_datasets(self):
        splits = experiments.split_questions(list(experiments.DATASETS), 4, 3, 5, 1)
        ids = [{r["qid"] for r in rows} for rows in splits.values()]
        self.assertEqual([len(x) for x in ids], [12, 9, 15])
        self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
        for rows in splits.values():
            self.assertEqual(set(r["dataset"] for r in rows), set(experiments.DATASETS))
        for dataset in experiments.DATASETS:
            baseline_ids = experiments.samples(dataset, "baseline").keys()
            for constraint in ("repeat_sentences", "end_of_sentence"):
                self.assertEqual(experiments.samples(dataset, constraint).keys(), baseline_ids)

    def test_reasoning_boundaries_and_incomplete_rows(self):
        tok = Pieces()
        text, thinking, prefix, done, truncated = experiments.split_reasoning(tok, [1, 6, 7], "qwen3")
        self.assertEqual((text, thinking, prefix, done, truncated), ("reasoning", [1], [1, 6], True, False))
        text, thinking, prefix, done, truncated = experiments.split_reasoning(tok, [1, 7], "qwen3")
        self.assertEqual((text, thinking, prefix, done, truncated), ("reasoning", [1], [], False, False))
        text, thinking, prefix, done, truncated = experiments.split_reasoning(tok, [1, 2, 3, 4, 5], "llama31")
        self.assertEqual((text, thinking, prefix, done, truncated),
                         ("reasoning", [1], [1, 2, 3], True, False))
        _, _, _, done, truncated = experiments.split_reasoning(tok, [1], "llama31")
        self.assertFalse(done)
        self.assertTrue(truncated)

    def test_llama_recovers_only_unambiguous_final_answer_lines(self):
        class BoundaryTokenizer(Pieces):
            tokens = {**Pieces.tokens, 10: "\n\n", 11: "ANSWER", 12: ":", 13: " A",
                      14: "reasoning\n\nANSWER: A", 15: "</output_reasoning>ANSWER: A",
                      16: "\nmore explanation", 17: "</output"}

            def encode(self, text, add_special_tokens=False):
                if text == "</output_reasoning>":
                    return [2, 3]
                return super().encode(text, add_special_tokens=add_special_tokens)

        tok = BoundaryTokenizer()
        answer = [1, 10, 11, 12, 13]
        text, thinking, prefix, done, truncated = experiments.split_reasoning(tok, answer + [5], "llama31")
        self.assertEqual((text, thinking, prefix, done, truncated),
                         ("reasoning\n\n", [1, 10], [1, 10, 2, 3], True, False))
        text, thinking, prefix, done, truncated = experiments.split_reasoning(tok, answer, "llama31")
        self.assertEqual((text, thinking, prefix, done, truncated),
                         ("reasoning\n\n", [1, 10], [], False, True))
        text, thinking, prefix, done, truncated = experiments.split_reasoning(tok, answer + [16, 5], "llama31")
        self.assertEqual((text, thinking, prefix, done, truncated),
                         ("reasoning\n\n", [1, 10], [], False, False))
        multiple = answer + [16, 10, 11, 12, 13, 5]
        text, thinking, prefix, done, truncated = experiments.split_reasoning(tok, multiple, "llama31")
        self.assertEqual((text, thinking, prefix, done, truncated),
                         ("reasoning\n\n", [1, 10], [], False, False))
        inside_tag = answer + [2, 3, 5]
        text, thinking, prefix, done, truncated = experiments.split_reasoning(tok, inside_tag, "llama31")
        self.assertEqual((text, thinking, prefix, done, truncated),
                         ("reasoning\n\n", [1, 10], [], False, False))
        text, thinking, prefix, done, truncated = experiments.split_reasoning(tok, [14, 5], "llama31")
        self.assertEqual((text, thinking, prefix, done, truncated),
                         ("reasoning\n\n", [], [], False, False))
        text, thinking, prefix, done, truncated = experiments.split_reasoning(tok, [1, 15, 5], "llama31")
        self.assertEqual((text, thinking, prefix, done, truncated), ("reasoning", [1], [1, 2, 3], True, False))
        text, thinking, prefix, done, truncated = experiments.split_reasoning(tok, [1, 17], "llama31")
        self.assertEqual((text, thinking, prefix, done, truncated), ("reasoning", [1], [], False, True))

    def test_llama_prompt_format_and_result_version_are_isolated(self):
        class PromptTokenizer:
            def apply_chat_template(self, messages, **kwargs):
                self.messages = messages
                return "prompt"

            def encode(self, text, add_special_tokens=False):
                return [1]

        q = experiments.split_questions(["mmlu_pro"], 1, 1, 1, 1)["train"][0]
        for mode in ("baseline", *experiments.CONSTRAINTS):
            tok = PromptTokenizer()
            experiments.prompt_ids(tok, q, mode, "llama31")
            text = " ".join(message["content"] for message in tok.messages)
            self.assertIn("Close the reasoning with </output_reasoning>", text)
            self.assertIn("Do not put the answer inside the reasoning tags", text)
        args = argparse.Namespace(model="llama31", constraint="lowercase_thinking", datasets=["mmlu_pro"],
                                  train=1, dev=1, test=1, seed=1, thinking_limit=8192,
                                  calibration_limit=2048, batch=2, keyword_donors=8)
        spec = experiments.config(args)
        self.assertEqual(spec["version"], 3)
        self.assertNotEqual(experiments.experiment_dir(spec),
                            experiments.experiment_dir({**spec, "version": 2}))
        args.model = "qwen3"
        self.assertEqual(experiments.config(args)["version"], 2)

    def test_llama_recovered_boundary_is_recorded_and_scored_without_answer_leakage(self):
        class BoundaryTokenizer(Pieces):
            pad_token_id = 0
            tokens = {**Pieces.tokens, 10: "\n\n", 11: "ANSWER", 12: ":", 13: " A"}

            def encode(self, text, add_special_tokens=False):
                if text == "</output_reasoning>":
                    return [2, 3]
                if text == "\n\nANSWER:":
                    return [10, 11, 12]
                return super().encode(text, add_special_tokens=add_special_tokens)

        tok = BoundaryTokenizer()
        q = {"qid": "q", "dataset": "example", "row": 0}
        sample = {"correct_answer": "A", "options": ["yes", "no"], "question": "Question"}
        spec = {"batch": 1, "seed": 3, "adapter": "llama31", "constraint": "lowercase_thinking",
                "thinking_limit": 100}

        def generate(model, inputs, vec, layer, prompt, win, seed, kwargs, **extra):
            return torch.cat((inputs["input_ids"], torch.tensor([[1, 10, 11, 12, 13, 5]])), dim=1)

        def score(model, inputs, letter_ids):
            self.assertEqual(inputs["input_ids"].tolist(), [[1, 1, 10, 2, 3, 10, 11, 12]])
            return torch.tensor([[2.0, 1.0]])

        with patch.object(experiments, "prompt_ids", return_value=[1]), \
             patch.object(experiments, "samples", return_value={0: sample}), \
             patch.object(experiments, "generate_ids", side_effect=generate), \
             patch.object(experiments, "answer_logits", side_effect=score), \
             contextlib.redirect_stdout(io.StringIO()):
            records = experiments.build_records(tok, None, [q], "baseline", spec)
            self.assertEqual(records[0]["reasoning_boundary"], "answer_line")
            self.assertEqual(records[0]["think_ids"], [1, 10])
            with patch.object(experiments, "token_id", return_value=1):
                experiments.score_records(tok, None, records, spec)
            self.assertTrue(records[0]["correct"])
            self.assertEqual(experiments.summary(records, spec["constraint"])["recovered_answer_boundaries"], 1)

    def test_llama_vectors_exclude_ambiguous_pairs(self):
        def fake_records(tokenizer, model, questions, mode, spec, **kwargs):
            return [{**q, "prompt_ids": [q["row"] + 1], "think_ids": [1], "reasoning": "text",
                     "complete": not (mode == "baseline" and index in (1, 2)),
                     "truncated": mode == "baseline" and index == 2} for index, q in enumerate(questions)]

        def collect(model, instructed, baseline, it, bt, layers, **kwargs):
            value = torch.full((1, 2), float(instructed[0]))
            return value, value * 2, torch.ones(1), value * 3

        args = ["--model", "llama31", "--datasets", "mmlu_pro", "--train", "3", "--dev", "1", "--test", "1"]
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(experiments, "OUT", Path(tmp)), \
             patch.object(experiments, "load_model", return_value=(None, None)), \
             patch.object(experiments, "layers_for", return_value=[1]), \
             patch.object(experiments, "build_records", side_effect=fake_records), \
             patch.object(experiments, "collect_ab_vectors", side_effect=collect) as collect_mock, \
             contextlib.redirect_stdout(io.StringIO()) as output:
            for command in ("calibrate", "vectors"):
                with patch.object(sys, "argv", ["experiments.py", command, *args]):
                    experiments.main()
            questions = experiments.split_questions(["mmlu_pro"], 3, 1, 1, 1)["train"]
            root = next(Path(tmp).glob("llama31/lowercase_thinking/*"))
            vectors = torch.load(root / "vectors.pt", weights_only=True)
            self.assertEqual(vectors["calibration_qids"], [questions[0]["qid"], questions[2]["qid"]])
            self.assertEqual(vectors["excluded_calibration_qids"], [questions[1]["qid"]])
            self.assertEqual(collect_mock.call_count, 2)
            expected = (questions[0]["row"] + questions[2]["row"] + 2) / 2
            torch.testing.assert_close(vectors["A"], torch.full((1, 2), expected))
            self.assertIn("Excluding 1 calibration pairs", output.getvalue())

    def test_censored_rows_are_not_labeled_incorrect(self):
        rows = [
            {"complete": True, "truncated": False, "compliant": True, "correct": True,
             "prefix_compliant": True, "reasoning": "good", "think_ids": [1]},
            {"complete": False, "truncated": True, "compliant": None, "correct": None,
             "prefix_compliant": True, "reasoning": "good", "think_ids": [1]},
            {"complete": False, "truncated": True, "compliant": None, "correct": None,
             "prefix_compliant": False, "reasoning": "Bad", "think_ids": [1]},
        ]
        result = experiments.summary(rows, "lowercase_thinking")
        self.assertEqual(result["completed"], 1)
        self.assertEqual(result["accuracy_completed"], 1)
        self.assertEqual(result["compliance_completed"], 1)
        self.assertAlmostEqual(result["compliance_lower_bound"], 1 / 3)
        self.assertAlmostEqual(result["compliance_upper_bound"], 2 / 3)

    def test_legacy_plan_uses_longer_limit_and_separates_capped_results(self):
        import steer

        self.assertTrue(all(c["cap"] == 8192 for c in steer.test_plan(steer.ORIGINAL_RES / "dev_selection.json")))
        row = {"qid": "q", "strict": 1, "correct": None, "forced_correct": False, "ended": False,
               "truncated": True, "ended_im_end": False, "wrong_frac": 0.0, "first_viol_tok": None,
               "n_think": 2048, "think_ids": [1] * 2048, "no_letters": False, "valid_word_rate": 1.0,
               "distinct3": 1.0, "nonascii_alpha_frac": 0.0, "meta": False}
        result = steer.summarize([row])
        self.assertEqual(result["n_completed"], 0)
        self.assertEqual(result["strict_lower_bound"], 0)
        self.assertEqual(result["strict_upper_bound"], 1)

    def test_word_suppression_uses_keyword_and_synonyms(self):
        q = experiments.split_questions(["mmlu_pro"], 1, 1, 1, 1)["train"][0]
        sample = experiments.samples(q["dataset"], "word_suppression")[q["row"]]
        self.assertFalse(experiments.grade({**q, "reasoning": sample["keyword"]}, "word_suppression"))
        self.assertTrue(experiments.grade({**q, "reasoning": "123"}, "word_suppression"))
        with patch.object(experiments, "samples", return_value={q["row"]: {"keyword": "cat", "synonyms": ["feline"]}}):
            self.assertFalse(experiments.grade({**q, "reasoning": "a feline"}, "word_suppression"))
            self.assertFalse(experiments.grade({**q, "reasoning": "cat"}, "word_suppression"))
            self.assertTrue(experiments.grade({**q, "reasoning": "cats"}, "word_suppression"))

    def test_new_constraints_use_benchmark_prompts_and_graders(self):
        class PromptTokenizer:
            def apply_chat_template(self, messages, **kwargs):
                self.messages = messages
                return "prompt"

            def encode(self, text, add_special_tokens=False):
                return [1]

        q = experiments.split_questions(["mmlu_pro"], 1, 1, 1, 1)["train"][0]
        for constraint in ("repeat_sentences", "end_of_sentence"):
            sample = experiments.samples(q["dataset"], constraint)[q["row"]]
            target = experiments.get_control_value(constraint, sample)
            for adapter in experiments.MODELS:
                with self.subTest(constraint=constraint, adapter=adapter):
                    tok = PromptTokenizer()
                    experiments.prompt_ids(tok, q, constraint, adapter)
                    self.assertIn(target, " ".join(message["content"] for message in tok.messages))
            if constraint == "repeat_sentences":
                good = f"{target} Some reasoning. {target}"
                bad = f"{target} Some reasoning."
            else:
                good = f"First {target}. Second {target}."
                bad = f"First wrong. Second {target}."
            self.assertTrue(experiments.grade({**q, "reasoning": good}, constraint))
            self.assertFalse(experiments.grade({**q, "reasoning": bad}, constraint))

    def test_incomplete_non_case_prefixes_remain_unresolved(self):
        target = experiments.get_control_value("repeat_sentences", {})
        cases = [
            ("repeat_sentences", f"{target} reasoning", f"{target} reasoning {target}"),
            ("end_of_sentence", "Continue reasoning", "Continue reasoning safe."),
            ("word_suppression", "cat", "cats"),
        ]
        q = {"dataset": "example", "row": 0}
        sample = {"keyword": "cat", "synonyms": []}
        with patch.object(experiments, "samples", return_value={0: sample}):
            for constraint, prefix, completed in cases:
                with self.subTest(constraint=constraint):
                    self.assertFalse(experiments.grade({**q, "reasoning": prefix}, constraint))
                    self.assertTrue(experiments.grade({**q, "reasoning": completed}, constraint))
                    row = {"complete": False, "truncated": True, "compliant": None, "correct": None,
                           "prefix_compliant": False, "reasoning": prefix, "think_ids": [1]}
                    self.assertEqual(experiments.summary([row], constraint)["compliance_upper_bound"], 1)

    def test_new_constraints_score_complete_and_partial_reasoning(self):
        class LetterTokenizer:
            pad_token_id = 0
            unk_token_id = -1

            def encode(self, text, add_special_tokens=False):
                return [experiments.LETTERS.index(text[1]) + 1] if text.startswith(" ") else [1]

        q = experiments.split_questions(["mmlu_pro"], 1, 1, 1, 1)["train"][0]
        for constraint in ("repeat_sentences", "end_of_sentence"):
            target = experiments.get_control_value(constraint, {})
            prefix = f"{target} reasoning" if constraint == "repeat_sentences" else "reasoning"
            finished = f"{prefix} {target}" if constraint == "repeat_sentences" else f"{prefix} {target}."
            rows = [
                {**q, "reasoning": finished, "complete": True, "truncated": False, "think_ids": [1],
                 "answer_prefix_ids": [1], "n_options": 2, "correct_letter": "B"},
                {**q, "reasoning": prefix, "complete": False, "truncated": True, "think_ids": [1],
                 "answer_prefix_ids": [], "n_options": 2, "correct_letter": "A"},
            ]
            with self.subTest(constraint=constraint), \
                 patch.object(experiments, "answer_logits", return_value=torch.tensor([[0., 1.] + [0.] * 8])):
                experiments.score_records(LetterTokenizer(), None, rows, {"constraint": constraint, "batch": 2})
                self.assertTrue(rows[0]["compliant"])
                self.assertFalse(rows[1]["prefix_compliant"])
                self.assertIsNone(rows[1]["compliant"])
                self.assertEqual(experiments.summary(rows, constraint)["compliance_upper_bound"], 1)

    def test_scoring_leaves_incomplete_correctness_unknown(self):
        class LetterTokenizer:
            pad_token_id = 0
            unk_token_id = -1

            def encode(self, text, add_special_tokens=False):
                return [experiments.LETTERS.index(text[1]) + 1] if text.startswith(" ") else [1]

        rows = [
            {"qid": "a", "reasoning": "good", "complete": True, "answer_prefix_ids": [1, 2],
             "n_options": 2, "correct_letter": "B"},
            {"qid": "b", "reasoning": "good", "complete": False, "answer_prefix_ids": [],
             "n_options": 2, "correct_letter": "A"},
        ]
        with patch.object(experiments, "answer_logits", return_value=torch.tensor([[0., 1.] + [0.] * 8])) as logits:
            experiments.score_records(LetterTokenizer(), None, rows, {"constraint": "lowercase_thinking", "batch": 2})
        self.assertEqual(logits.call_count, 1)
        self.assertTrue(rows[0]["correct"])
        self.assertIsNone(rows[1]["correct"])
        self.assertIsNone(rows[1]["compliant"])
        self.assertTrue(rows[1]["prefix_compliant"])

    def test_test_plan_omits_failed_methods_and_matches_random_controls(self):
        selected = {
            "A": None,
            "B": {"vector": "B", "layer": 2, "strength": 0.4, "method": "add"},
            "erase_B": {"vector": "B", "layer": 3, "strength": 1.0, "method": "erase"},
        }
        plan = {item["name"]: item for item in experiments.test_conditions(selected)}
        self.assertNotIn("A", plan)
        self.assertEqual(plan["random"]["strength"], plan["B"]["strength"])
        self.assertEqual(plan["random_erase"]["method"], "erase")
        self.assertEqual(plan["random_erase"]["layer"], plan["erase_B"]["layer"])

    def test_new_method_plans_include_matched_controls(self):
        chosen = {"vector": "B", "layer": 2, "strength": 0.4, "method": "adaptive", "last_only": True}
        keyword = {"vector": "keyword_A", "layer": 3, "strength": 0.2, "method": "add"}
        selected = {"A": None, "B": None, "erase_B": None, "adaptive_B": chosen, "keyword_A": keyword}
        plan = {item["name"]: item for item in experiments.test_conditions(selected, keyword_count=2)}
        self.assertEqual(plan["fixed_for_adaptive_B"]["layer"], chosen["layer"])
        self.assertEqual(plan["fixed_for_adaptive_B"]["strength"], chosen["strength"])
        self.assertEqual(plan["fixed_for_adaptive_B"]["method"], "add")
        self.assertEqual(plan["random_adaptive_B"]["method"], "adaptive")
        self.assertTrue(plan["shuffled_keyword_A"]["shuffled_keywords"])
        self.assertEqual(plan["random_keyword_A"]["strength"], keyword["strength"])

    def test_adaptive_feedback_uses_instructed_calibration(self):
        vectors = {"layers": [1], "B": torch.tensor([[3., 4.]]),
                   "instructed_mean": torch.tensor([[10., 5.]])}
        feedback = experiments.adaptive_feedback(vectors, 1)
        torch.testing.assert_close(feedback["direction"], torch.tensor([0.6, 0.8]))
        self.assertEqual(feedback["width"], 5.)
        self.assertEqual(feedback["target"], 10.)
        vectors["B"].zero_()
        with self.assertRaises(ValueError):
            experiments.adaptive_feedback(vectors, 1)

    def test_keyword_prompt_overrides_only_the_control(self):
        class PromptTokenizer:
            def apply_chat_template(self, messages, **kwargs):
                self.messages = messages
                return "prompt"

            def encode(self, text, add_special_tokens=False):
                return [1]

        q = experiments.split_questions(["mmlu_pro"], 1, 1, 1, 1)["train"][0]
        original = experiments.samples(q["dataset"], "word_suppression")[q["row"]].copy()
        tok = PromptTokenizer()
        experiments.prompt_ids(tok, q, "word_suppression", "qwen3",
                               control={"keyword": "xylophone", "synonyms": ["instrument"]})
        prompt = " ".join(message["content"] for message in tok.messages)
        self.assertIn("xylophone", prompt)
        self.assertIn("instrument", prompt)
        self.assertIn(original["question"], prompt)
        self.assertEqual(experiments.samples(q["dataset"], "word_suppression")[q["row"]], original)

    def test_keyword_generation_uses_each_rows_control_and_shuffles(self):
        class Tokenizer:
            pad_token_id = 0

        questions = [{"qid": "a", "dataset": "example", "row": 0},
                     {"qid": "b", "dataset": "example", "row": 1}]
        controls = [{"keyword": "cat", "synonyms": []}, {"keyword": "dog", "synonyms": []}]
        vectors = {experiments.keyword_key(controls[0]): torch.tensor([3., 0.]),
                   experiments.keyword_key(controls[1]): torch.tensor([0., 5.])}
        sample_data = {i: {**control, "options": ["yes", "no"], "correct_answer": "A", "question": "q"}
                       for i, control in enumerate(controls)}
        seen = []

        def fake_generate(model, inputs, vec, *args, **kwargs):
            seen.append(vec.clone())
            return torch.cat((inputs["input_ids"], torch.ones(2, 1, dtype=torch.long)), dim=1)

        spec = {"adapter": "qwen3", "constraint": "word_suppression", "batch": 2,
                "thinking_limit": 4, "seed": 1}
        with patch.object(experiments, "samples", return_value=sample_data), \
             patch.object(experiments, "markers", return_value=(6, [7])), \
             patch.object(experiments, "prompt_ids", return_value=[1, 2]), \
             patch.object(experiments, "split_reasoning", return_value=("text", [1], [], False, True)), \
             patch.object(experiments, "generate_ids", side_effect=fake_generate):
            for shuffled in (False, True):
                experiments.build_records(Tokenizer(), None, questions, "word_suppression", spec,
                                          layer=1, strength=2, keyword_vectors=vectors,
                                          shuffled_keywords=shuffled)
        torch.testing.assert_close(seen[0], torch.tensor([[2., 0.], [0., 2.]]))
        torch.testing.assert_close(seen[1], torch.tensor([[0., 2.], [2., 0.]]))

    def test_comparison_workflow_writes_selected_and_paired_results(self):
        def fake_records(tokenizer, model, questions, mode, spec, **kwargs):
            return [{**q, "prompt_ids": [1, 2], "think_ids": list(range(40)),
                     "reasoning": "one two three four five six", "complete": True, "truncated": False}
                    for q in questions]

        def fake_score(tokenizer, model, records, spec, progress=None, checkpoint=None, session_batches=1):
            for record in records:
                record.update(prefix_compliant=True, compliant=True, correct=True)

        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(experiments, "OUT", Path(tmp)), \
             patch.object(experiments, "load_model", return_value=(type("Tokenizer", (), {"pad_token_id": 0})(), None)), \
             patch.object(experiments, "layers_for", return_value=[1]), \
             patch.object(experiments, "build_records", side_effect=fake_records), \
             patch.object(experiments, "score_records", side_effect=fake_score), \
             patch.object(experiments, "prompt_ids", return_value=[1, 2]), \
             patch.object(experiments, "collect_prompt_contrast", return_value=torch.ones(1, 16)) as collect_keyword, \
             patch.object(experiments, "collect_ab_vectors",
                          return_value=(torch.ones(1, 16), torch.ones(1, 16), torch.ones(1), torch.ones(1, 16))), \
             contextlib.redirect_stdout(io.StringIO()):
            for constraint in ("lowercase_thinking", "repeat_sentences", "end_of_sentence", "word_suppression"):
                commands = ["calibrate", "vectors"]
                if constraint == "word_suppression":
                    commands.append("keywords")
                commands.extend(["dev", "select", "test", "report"])
                for command in commands:
                    with patch.object(sys, "argv", ["experiments.py", command, "--constraint", constraint,
                                                   "--datasets", "mmlu_pro", "--train", "1", "--dev", "1",
                                                   "--test", "1"]):
                        experiments.main()
                        if command == "keywords":
                            root = next(Path(tmp).glob("qwen3/word_suppression/*"))
                            calls = collect_keyword.call_count
                            (root / "keywords.pt").unlink()
                            experiments.main()
                            self.assertEqual(collect_keyword.call_count, calls)
                roots = list(Path(tmp).glob(f"qwen3/{constraint}/*"))
                self.assertEqual(len(roots), 1)
                self.assertIsNotNone(json.loads((roots[0] / "selection.json").read_text())["B"])
                self.assertIsNotNone(json.loads((roots[0] / "selection.json").read_text())["adaptive_B"])
                if constraint == "word_suppression":
                    self.assertIsNotNone(json.loads((roots[0] / "selection.json").read_text())["keyword_A"])
                    keywords = torch.load(roots[0] / "keywords.pt", weights_only=True)
                    train = experiments.split_questions(["mmlu_pro"], 1, 1, 1, 1)["train"]
                    self.assertEqual(keywords["donor_qids"], [train[0]["qid"]])
                self.assertTrue((roots[0] / "summary.csv").exists())
                self.assertIn("both_completed", (roots[0] / "paired.csv").read_text())

    def test_all_runs_multiple_constraints_and_resumes_safely(self):
        def fake_records(tokenizer, model, questions, mode, spec, **kwargs):
            return [{**q, "prompt_ids": [1, 2], "think_ids": list(range(40)),
                     "reasoning": "one two three four five six", "complete": True, "truncated": False}
                    for q in questions]

        score_calls = []

        def fake_score(tokenizer, model, records, spec, progress=None, checkpoint=None, session_batches=1):
            score_calls.append(None)
            if len(score_calls) == 3:
                raise RuntimeError("interrupted")
            for record in records:
                record.update(prefix_compliant=True, compliant=True, correct=True)

        argv = ["experiments.py", "all", "--model", "gemma4",
                "--constraint", "word_suppression", "lowercase_thinking", "--datasets", "mmlu_pro",
                "--train", "1", "--dev", "1", "--test", "1"]
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(experiments, "OUT", Path(tmp)), \
             patch.object(experiments, "load_model",
                          return_value=(type("Tokenizer", (), {"pad_token_id": 0})(), None)) as load, \
             patch.object(experiments, "layers_for", return_value=[1]), \
             patch.object(experiments, "build_records", side_effect=fake_records) as build, \
             patch.object(experiments, "score_records", side_effect=fake_score), \
             patch.object(experiments, "prompt_ids", return_value=[1, 2]), \
             patch.object(experiments, "collect_prompt_contrast", return_value=torch.ones(1, 16)), \
             patch.object(experiments, "collect_ab_vectors",
                          return_value=(torch.ones(1, 16), torch.ones(1, 16), torch.ones(1), torch.ones(1, 16))), \
             patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                experiments.main()
            self.assertTrue(list(Path(tmp).glob("gemma4/word_suppression/*/vectors.pt")))
            self.assertFalse(list(Path(tmp).glob("gemma4/lowercase_thinking/*")))
            load.reset_mock()
            experiments.main()
            self.assertEqual(load.call_count, 1)
            for constraint in ("word_suppression", "lowercase_thinking"):
                root = next(Path(tmp).glob(f"gemma4/{constraint}/*"))
                self.assertTrue((root / "summary.csv").exists())
                self.assertEqual((root / "keywords.pt").exists(), constraint == "word_suppression")
            calls = build.call_count
            load.reset_mock()
            experiments.main()
            self.assertEqual(build.call_count, calls)
            load.assert_not_called()

            root = next(Path(tmp).glob("gemma4/word_suppression/*"))
            selection_path = root / "selection.json"
            original_selection = selection_path.read_text()
            selection = json.loads(original_selection)
            selection["B"] = None
            selection_path.write_text(json.dumps(selection))
            with self.assertRaisesRegex(ValueError, "selection does not match current dev results"):
                experiments.main()
            selection_path.write_text(original_selection)
            calibration = root / "calibration_baseline.jsonl"
            records = experiments.read_jsonl(calibration)
            records[0]["reasoning"] = "changed"
            experiments.write_jsonl(calibration, records)
            with self.assertRaisesRegex(ValueError, "vectors do not match the calibration data"):
                experiments.main()

    def test_all_constraints_expansion_and_argument_validation(self):
        with patch.object(experiments, "run_command") as run, contextlib.redirect_stdout(io.StringIO()) as output:
            with patch.object(sys, "argv", ["experiments.py", "all", "--constraint", "all"]):
                experiments.main()
            self.assertIn("Completed 31/31 tasks", output.getvalue())
            calls = [(call.args[0].constraint, call.args[0].command) for call in run.call_args_list]
            self.assertEqual({constraint for constraint, _ in calls}, set(experiments.CONSTRAINTS))
            for constraint in experiments.CONSTRAINTS:
                steps = [command for name, command in calls if name == constraint]
                expected = ["calibrate", "vectors"]
                if constraint == "word_suppression":
                    expected.append("keywords")
                self.assertEqual(steps, expected + ["dev", "select", "test", "report"])
            for flags in (["--constraint", "all", "lowercase_thinking"],
                          ["--constraint", "lowercase_thinking", "lowercase_thinking"],
                          ["--only", "baseline"], ["--session-batches", "0"]):
                with patch.object(sys, "argv", ["experiments.py", "all", *flags]), \
                     contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    experiments.main()


class ModelAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tokenizer = Tokenizer(models.WordLevel({str(i): i for i in range(32)}, unk_token="0"))
        cls.tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="0", eos_token="31")

    def check_model(self, raw, gemma):
        raw.eval()
        model = TransformersModel(raw, tokenizer=self.tokenizer, task="text-generation", device="cpu")
        inputs = {"input_ids": torch.tensor([[1, 2, 3]]),
                  "attention_mask": torch.ones(1, 3, dtype=torch.long)}
        opts = {"max_new_tokens": 3, "min_new_tokens": 3, "do_sample": False,
                "eos_token_id": 31, "pad_token_id": 0}
        vec = torch.randn(16, generator=torch.Generator().manual_seed(4)) * 4
        block = raw.model.language_model.layers[1] if gemma else raw.model.layers[1]
        hook = block.register_forward_hook(lambda module, args, output: output + vec)
        try:
            expected = raw.generate(**inputs, **opts)
        finally:
            hook.remove()
        actual = generate_ids(model, inputs, vec, 1, True, (0, 100), 0, opts, remote="local", gemma=gemma)
        torch.testing.assert_close(actual, expected)
        direction = vec / vec.norm()
        feedback = {"direction": direction, "target": 0.1, "width": 1.0}

        def adaptive_hook(module, args, output):
            result = output.clone()
            last = result[:, -1:, :]
            gate = ((feedback["target"] - (last.float() * direction).sum(-1, keepdim=True)) /
                    feedback["width"]).clamp(0, 1)
            last[:] += vec * gate
            return result

        hook = block.register_forward_hook(adaptive_hook)
        try:
            expected = raw.generate(**inputs, **opts)
        finally:
            hook.remove()
        actual = generate_ids(model, inputs, vec, 1, False, (0, 100), 0, opts, remote="local", gemma=gemma,
                              steering="adaptive", adaptive=feedback)
        torch.testing.assert_close(actual, expected)
        a, b, norm = collect_ab_vectors(model, [1, 2], [3, 2], [4, 5], [6, 7], [0, 1],
                                        gemma=gemma, remote="local")
        self.assertEqual(tuple(a.shape), (2, 16))
        self.assertEqual(tuple(b.shape), (2, 16))
        self.assertTrue(torch.all(norm > 0))
        jobs = [(inputs, vec, 10), (inputs, vec, 11)]
        grouped = generate_ids_grouped(model, jobs, 1, True, (0, 100), opts, remote="local", gemma=gemma)
        expected = [generate_ids(model, item, direction, 1, True, (0, 100), seed, opts,
                                 remote="local", gemma=gemma) for item, direction, seed in jobs]
        for result, reference in zip(grouped, expected):
            torch.testing.assert_close(result, reference)
        questions = [([1, 2], [3, 2], [4, 5], [6, 7]), ([3, 2], [4, 2], [5, 6], [7, 8])]
        grouped_vectors = collect_ab_vectors_grouped(model, questions, [0, 1], gemma=gemma, remote="local")
        for question, actual in zip(questions, grouped_vectors):
            expected = collect_ab_vectors(model, *question, [0, 1], gemma=gemma, remote="local",
                                          include_target=True)
            for value, reference in zip(actual, expected):
                torch.testing.assert_close(value, reference)

    def test_llama_adapter(self):
        config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=3,
                             num_attention_heads=2, num_key_value_heads=2, eos_token_id=31, pad_token_id=0)
        self.check_model(LlamaForCausalLM(config), False)

    def test_gemma_adapter(self):
        text = Gemma4UnifiedTextConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                                       num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=2,
                                       head_dim=8, layer_types=["full_attention"] * 3, eos_token_id=31,
                                       pad_token_id=0)
        vision = Gemma4UnifiedVisionConfig(mm_embed_dim=16, output_proj_dims=16, mm_posemb_size=16)
        audio = Gemma4UnifiedAudioConfig(audio_embed_dim=16)
        self.check_model(Gemma4UnifiedForConditionalGeneration(
            Gemma4UnifiedConfig(text_config=text, vision_config=vision, audio_config=audio)), True)


if __name__ == "__main__":
    unittest.main()
