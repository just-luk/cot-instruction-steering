import unittest
from unittest.mock import Mock, patch

import torch
from nnsight import TransformersModel
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from ndif_backend import (answer_logits, answer_logits_grouped, collect_ab_vectors, collect_ab_vectors_grouped,
                          collect_prompt_contrast, collect_prompt_contrasts_grouped, collect_vectors, generate_ids,
                          generate_ids_grouped)


class NDIFBackendTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(7)
        config = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=3, num_attention_heads=2,
                             num_key_value_heads=2, head_dim=8,
                             eos_token_id=31, pad_token_id=0)
        cls.raw_model = Qwen3ForCausalLM(config).eval()
        tokenizer = Tokenizer(models.WordLevel({str(i): i for i in range(32)}, unk_token="0"))
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="0", eos_token="31")
        cls.model = TransformersModel(cls.raw_model, tokenizer=tokenizer, task="text-generation", device="cpu")

    def test_local_generation_progress_preserves_results(self):
        from experiments import GenerationProgress

        inputs = {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.ones(1, 3, dtype=torch.long)}
        opts = {"max_new_tokens": 4, "min_new_tokens": 4, "do_sample": True,
                "eos_token_id": 31, "pad_token_id": 0}
        direction = torch.ones(16) * 0.1
        progress = Mock()
        progress.add_task.return_value = 7
        streamer = GenerationProgress(progress, 4)
        for vec in (None, direction):
            expected = generate_ids(self.model, inputs, vec, 1, True, (0, 100), 42, opts, remote=False)
            actual = generate_ids(self.model, inputs, vec, 1, True, (0, 100), 42,
                                  {**opts, "streamer": streamer}, remote=False)
            torch.testing.assert_close(actual, expected)
        self.assertEqual(progress.reset.call_count, 2)
        self.assertEqual(progress.advance.call_count, 8)
        self.assertEqual(progress.update.call_count, 2)
        streamer.close()
        progress.remove_task.assert_called_once_with(7)

    def test_grouped_local_generation_progress_resets_for_each_batch(self):
        from experiments import GenerationProgress

        inputs = {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.ones(1, 3, dtype=torch.long)}
        opts = {"max_new_tokens": 2, "min_new_tokens": 2, "do_sample": False,
                "eos_token_id": 31, "pad_token_id": 0}
        progress = Mock()
        progress.add_task.return_value = 7
        streamer = GenerationProgress(progress, 2)
        jobs = [(inputs, None, 42), (inputs, None, 43)]
        expected = generate_ids_grouped(self.model, jobs, 1, True, (0, 100), opts, remote=False)
        actual = generate_ids_grouped(self.model, jobs, 1, True, (0, 100), {**opts, "streamer": streamer},
                                      remote=False)
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result, reference)
        self.assertEqual(progress.reset.call_count, 2)
        self.assertEqual(progress.advance.call_count, 4)
        self.assertEqual(progress.update.call_count, 2)
        streamer.close()

    def test_direct_local_grouped_execution(self):
        batches = [{"input_ids": torch.tensor([[n, 2]]), "attention_mask": torch.ones(1, 2, dtype=torch.long)}
                   for n in (3, 4)]
        options = {"max_new_tokens": 2, "min_new_tokens": 2, "do_sample": False,
                   "eos_token_id": 31, "pad_token_id": 0}
        vec = torch.ones(16) * 0.1
        jobs = [(batch, vec, 42 + i) for i, batch in enumerate(batches)]
        expected = [generate_ids(self.model, batch, direction, 1, True, (0, 100), seed, options, remote=False)
                    for batch, direction, seed in jobs]
        actual = generate_ids_grouped(self.model, jobs, 1, True, (0, 100), options, remote=False)
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result, reference)
        expected_logits = [answer_logits(self.model, batch, [4, 5], remote=False) for batch in batches]
        for result, reference in zip(answer_logits_grouped(self.model, batches, [4, 5], remote=False),
                                     expected_logits):
            torch.testing.assert_close(result, reference)
        questions = [([1, 2], [3, 2], [4, 5], [6, 7]), ([4, 2], [5, 2], [6, 7], [8, 9])]
        expected_vectors = [collect_ab_vectors(self.model, *q, [0, 1], remote=False, include_target=True)
                            for q in questions]
        for result, reference in zip(collect_ab_vectors_grouped(self.model, questions, [0, 1], remote=False),
                                     expected_vectors):
            for value, expected_value in zip(result, reference):
                torch.testing.assert_close(value, expected_value)

    def test_vectors_match_local_hidden_states(self):
        a, b, c, norm = collect_vectors(self.model, [1, 2], [3, 2], [4, 5], [6, 7], [8, 9],
                                        [0, 1], remote="local")

        def states(ids):
            with torch.no_grad():
                output = self.raw_model(torch.tensor([ids]), output_hidden_states=True)
            return torch.stack([output.hidden_states[i + 1][0].float() for i in [0, 1]])

        ip, bp = states([1, 2]), states([3, 2])
        it, bt, lt = states([1, 2, 4, 5]), states([3, 2, 6, 7]), states([3, 2, 8, 9])
        torch.testing.assert_close(a, ip[:, -1] - bp[:, -1])
        torch.testing.assert_close(b, it[:, 2:].mean(1) - bt[:, 2:].mean(1))
        torch.testing.assert_close(c, lt[:, 2:].mean(1) - bt[:, 2:].mean(1))
        torch.testing.assert_close(norm, bt[:, 2:].norm(dim=-1).mean(1))
        ab = collect_ab_vectors(self.model, [1, 2], [3, 2], [4, 5], [6, 7], [0, 1], remote="local")
        for actual, expected in zip(ab, (a, b, norm)):
            torch.testing.assert_close(actual, expected)
        *_, target = collect_ab_vectors(self.model, [1, 2], [3, 2], [4, 5], [6, 7], [0, 1],
                                        remote="local", include_target=True)
        torch.testing.assert_close(target, it[:, 2:].mean(1))

    def test_keyword_prompt_contrast_averages_padded_donors(self):
        baseline = {"input_ids": torch.tensor([[1, 2, 3], [0, 4, 5]]),
                    "attention_mask": torch.tensor([[1, 1, 1], [0, 1, 1]])}
        instructed = {"input_ids": torch.tensor([[6, 2, 3], [0, 7, 5]]),
                      "attention_mask": baseline["attention_mask"]}
        actual = collect_prompt_contrast(self.model, instructed, baseline, [0, 1], remote="local")
        with torch.no_grad():
            positive = self.raw_model(**instructed, output_hidden_states=True).hidden_states
            negative = self.raw_model(**baseline, output_hidden_states=True).hidden_states
        expected = torch.stack([(positive[i + 1][:, -1].float() -
                                 negative[i + 1][:, -1].float()).mean(0) for i in [0, 1]])
        torch.testing.assert_close(actual, expected)

    def test_generation_and_forced_choice(self):
        inputs = {"input_ids": torch.tensor([[1, 2, 3]]),
                  "attention_mask": torch.ones(1, 3, dtype=torch.long)}
        opts = {"max_new_tokens": 4, "min_new_tokens": 4, "do_sample": False,
                "eos_token_id": 31, "pad_token_id": 0}
        actual = generate_ids(self.model, inputs, None, None, False, (0, 0), 0, opts, remote="local")
        expected = self.raw_model.generate(**inputs, **opts)
        torch.testing.assert_close(actual, expected)
        shapes = []
        handle = self.raw_model.lm_head.register_forward_hook(
            lambda module, args, output: shapes.append(tuple(output.shape)))
        try:
            actual_logits = answer_logits(self.model, inputs, [4, 5, 6], remote="local")
        finally:
            handle.remove()
        self.assertEqual(shapes, [(1, 1, 32)])
        with torch.no_grad():
            expected_logits = self.raw_model(**inputs).logits[:, -1, [4, 5, 6]]
        torch.testing.assert_close(actual_logits, expected_logits)

    def test_generation_applies_steering_at_every_step(self):
        inputs = {"input_ids": torch.tensor([[1, 2, 3], [0, 4, 5]]),
                  "attention_mask": torch.tensor([[1, 1, 1], [0, 1, 1]])}
        opts = {"max_new_tokens": 4, "min_new_tokens": 4, "do_sample": False,
                "eos_token_id": 31, "pad_token_id": 0}
        vec = torch.randn(16, generator=torch.Generator().manual_seed(4)) * 8
        baseline = self.raw_model.generate(**inputs, **opts)
        for prompt, win in [(True, (0, 100)), (True, (0, 0)),
                            (False, (0, 1)), (False, (1, 3))]:
            with self.subTest(prompt=prompt, win=win):
                count = [0]

                def hook(module, args, output):
                    step = count[0]
                    count[0] += 1
                    result = output.clone()
                    if step == 0 and prompt:
                        result += vec
                    elif step == 0 and win[0] == 0 < win[1]:
                        result[:, -1] += vec
                    elif step > 0 and win[0] <= step < win[1]:
                        result += vec
                    return result

                handle = self.raw_model.model.layers[1].register_forward_hook(hook)
                try:
                    expected = self.raw_model.generate(**inputs, **opts)
                finally:
                    handle.remove()
                actual = generate_ids(self.model, inputs, vec, 1, prompt, win, 0, opts, remote="local")
                self.assertEqual(count[0], 4)
                torch.testing.assert_close(actual, expected)
                self.assertFalse(torch.equal(actual, baseline))

    def test_steered_generation_returns_when_eos_occurs_early(self):
        inputs = {"input_ids": torch.tensor([[1, 2, 3]]),
                  "attention_mask": torch.ones(1, 3, dtype=torch.long)}
        vec = torch.randn(16, generator=torch.Generator().manual_seed(4)) * 8
        opts = {"max_new_tokens": 4, "min_new_tokens": 4, "do_sample": False,
                "eos_token_id": 31, "pad_token_id": 0}
        full = generate_ids(self.model, inputs, vec, 1, True, (0, 100), 0, opts, remote="local")
        opts["eos_token_id"] = int(full[0, 3])
        opts.pop("min_new_tokens")
        early = generate_ids(self.model, inputs, vec, 1, True, (0, 100), 0, opts, remote="local")
        torch.testing.assert_close(early, full[:, :4])

    def test_projection_erasure_matches_direct_hook(self):
        inputs = {"input_ids": torch.tensor([[1, 2, 3]]),
                  "attention_mask": torch.ones(1, 3, dtype=torch.long)}
        opts = {"max_new_tokens": 4, "min_new_tokens": 4, "do_sample": False,
                "eos_token_id": 31, "pad_token_id": 0}
        vec = torch.randn(16, generator=torch.Generator().manual_seed(4))
        vec /= vec.norm()

        def hook(module, args, output):
            return output - (output * vec).sum(dim=-1, keepdim=True) * vec

        handle = self.raw_model.model.layers[1].register_forward_hook(hook)
        try:
            expected = self.raw_model.generate(**inputs, **opts)
        finally:
            handle.remove()
        actual = generate_ids(self.model, inputs, vec, 1, True, (0, 100), 0, opts,
                              remote="local", steering="erase")
        torch.testing.assert_close(actual, expected)

    def test_adaptive_generation_matches_per_row_feedback_hook(self):
        inputs = {"input_ids": torch.tensor([[1, 2, 3], [0, 4, 5]]),
                  "attention_mask": torch.tensor([[1, 1, 1], [0, 1, 1]])}
        opts = {"max_new_tokens": 4, "min_new_tokens": 4, "do_sample": False,
                "eos_token_id": 31, "pad_token_id": 0}
        vectors = torch.randn(2, 16, generator=torch.Generator().manual_seed(4)) * 3
        direction = torch.randn(16, generator=torch.Generator().manual_seed(5))
        direction /= direction.norm()
        feedback = {"direction": direction, "target": 0.1, "width": 0.5}
        gates = []

        def hook(module, args, output):
            result = output.clone()
            target = result[:, -1:, :]
            gate = ((feedback["target"] - (target.float() * direction).sum(-1, keepdim=True)) /
                    feedback["width"]).clamp(0, 1)
            gates.append(gate.detach().clone())
            target[:] += vectors[:, None, :] * gate
            return result

        handle = self.raw_model.model.layers[1].register_forward_hook(hook)
        try:
            expected = self.raw_model.generate(**inputs, **opts)
        finally:
            handle.remove()
        actual = generate_ids(self.model, inputs, vectors, 1, False, (0, 100), 0, opts, remote="local",
                              steering="adaptive", adaptive=feedback)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(len(gates), 4)
        self.assertTrue(any(torch.any(gate > 0) for gate in gates))
        self.assertTrue(any(torch.any(gate < 1) for gate in gates))
        off = generate_ids(self.model, inputs, vectors, 1, False, (0, 100), 0, opts, remote="local",
                           steering="adaptive", adaptive={**feedback, "target": -1e6})
        baseline = self.raw_model.generate(**inputs, **opts)
        torch.testing.assert_close(off, baseline)
        on = generate_ids(self.model, inputs, vectors, 1, False, (0, 100), 0, opts, remote="local",
                          steering="adaptive", adaptive={**feedback, "target": 1e6})
        fixed = generate_ids(self.model, inputs, vectors, 1, False, (0, 100), 0, opts, remote="local")
        torch.testing.assert_close(on, fixed)
        with self.assertRaises(ValueError):
            generate_ids(self.model, inputs, vectors, 1, False, (0, 100), 0, opts, remote="local",
                         steering="adaptive", adaptive={**feedback, "width": 0.})

    def test_remote_sampling_seed_is_reproducible(self):
        inputs = {"input_ids": torch.tensor([[1, 2, 3]]),
                  "attention_mask": torch.ones(1, 3, dtype=torch.long)}
        opts = {"max_new_tokens": 6, "min_new_tokens": 6, "do_sample": True,
                "eos_token_id": 31, "pad_token_id": 0}
        first = generate_ids(self.model, inputs, None, None, False, (0, 0), 42, opts, remote="local")
        repeated = generate_ids(self.model, inputs, None, None, False, (0, 0), 42, opts, remote="local")
        other = generate_ids(self.model, inputs, None, None, False, (0, 0), 43, opts, remote="local")
        torch.testing.assert_close(first, repeated)
        self.assertFalse(torch.equal(first, other))

    def test_grouped_generation_and_scoring_match_separate_jobs(self):
        batches = [
            {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.ones(1, 3, dtype=torch.long)},
            {"input_ids": torch.tensor([[4, 5]]), "attention_mask": torch.ones(1, 2, dtype=torch.long)},
        ]
        opts = {"max_new_tokens": 4, "min_new_tokens": 4, "do_sample": True,
                "eos_token_id": 31, "pad_token_id": 0}
        vec = torch.randn(16, generator=torch.Generator().manual_seed(4))
        jobs = [(batches[0], vec, 42), (batches[1], vec, 43)]
        expected = [generate_ids(self.model, inputs, direction, 1, True, (0, 100), seed, opts, remote="local")
                    for inputs, direction, seed in jobs]
        actual = generate_ids_grouped(self.model, jobs, 1, True, (0, 100), opts, remote="local")
        self.assertEqual(len(actual), len(expected))
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result, reference)
        early_opts = {**opts, "eos_token_id": int(expected[0][0, 3])}
        early_opts.pop("min_new_tokens")
        expected_early = [generate_ids(self.model, inputs, direction, 1, True, (0, 100), seed, early_opts,
                                       remote="local") for inputs, direction, seed in jobs]
        actual_early = generate_ids_grouped(self.model, jobs, 1, True, (0, 100), early_opts, remote="local")
        self.assertEqual(len(actual_early), len(expected_early))
        for result, reference in zip(actual_early, expected_early):
            torch.testing.assert_close(result, reference)
        direction = vec / vec.norm()
        feedback = {"direction": direction, "target": 0.1, "width": 1.0}
        for method, adaptive in (("erase", None), ("adaptive", feedback)):
            expected_method = [generate_ids(self.model, inputs, direction, 1, False, (0, 100), seed, opts,
                                            remote="local", steering=method, adaptive=adaptive)
                               for inputs, _, seed in jobs]
            method_jobs = [(inputs, direction, seed) for inputs, _, seed in jobs]
            actual_method = generate_ids_grouped(self.model, method_jobs, 1, False, (0, 100), opts, remote="local",
                                                 steering=method, adaptive=adaptive)
            self.assertEqual(len(actual_method), len(expected_method))
            for result, reference in zip(actual_method, expected_method):
                torch.testing.assert_close(result, reference)
        expected_logits = [answer_logits(self.model, inputs, [4, 5, 6], remote="local") for inputs in batches]
        actual_logits = answer_logits_grouped(self.model, batches, [4, 5, 6], remote="local")
        self.assertEqual(len(actual_logits), len(expected_logits))
        for result, reference in zip(actual_logits, expected_logits):
            torch.testing.assert_close(result, reference)

    def test_grouped_vector_and_keyword_collection_match_separate_jobs(self):
        questions = [([1, 2], [3, 2], [4, 5], [6, 7]), ([4, 2], [5, 2], [6, 7], [8, 9])]
        expected = [collect_ab_vectors(self.model, *q, [0, 1], remote="local", include_target=True)
                    for q in questions]
        actual = collect_ab_vectors_grouped(self.model, questions, [0, 1], remote="local")
        self.assertEqual(len(actual), len(expected))
        for result, reference in zip(actual, expected):
            for value, reference_value in zip(result, reference):
                torch.testing.assert_close(value, reference_value)
        baseline = {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2, dtype=torch.long)}
        batches = [{"input_ids": torch.tensor([[n, 2]]), "attention_mask": torch.ones(1, 2, dtype=torch.long)}
                   for n in (3, 4)]
        expected = [collect_prompt_contrast(self.model, batch, baseline, [0, 1], remote="local")
                    for batch in batches]
        actual = collect_prompt_contrasts_grouped(self.model, batches, baseline, [0, 1], remote="local")
        self.assertEqual(len(actual), len(expected))
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result, reference)

    def test_experiment_generation_and_answer_scoring(self):
        import steer

        class Tokenizer:
            pad_token_id = 0

            def encode(self, text, add_special_tokens=False):
                if len(text) == 2 and text[0] == " " and text[1] in steer.LETTERS:
                    return [10 + steer.LETTERS.index(text[1])]
                return [1, 2]

        def prompts(tok, q, mode):
            return q["ids"], {"correct_answer": "A", "options": ["first", "second"], "question": "q"}

        def local_generate(*args, **kwargs):
            return generate_ids(*args, **kwargs, remote="local")

        def local_logits(*args, **kwargs):
            return answer_logits(*args, **kwargs, remote="local")

        qs = [{"qid": "a", "ids": [1, 2, 3]}, {"qid": "b", "ids": [4, 5]}]
        cond = {"name": "test", "mode": "baseline", "vec": "none", "cap": 4}
        with patch.object(steer, "prompt_ids", prompts), \
             patch.object(steer, "convert_answer_to_letter", return_value="A"), \
             patch.object(steer, "generate_ids", local_generate), \
             patch.object(steer, "answer_logits", local_logits):
            records = steer.generate(Tokenizer(), self.model, qs, cond, {}, batch=2)
        self.assertEqual([r["qid"] for r in records], ["a", "b"])
        self.assertTrue(all(r["truncated"] and len(r["think_ids"]) == 4 for r in records))
        self.assertTrue(all(r["pred_letter"] in "AB" and r["correct"] is None and
                            isinstance(r["forced_correct"], bool) for r in records))


if __name__ == "__main__":
    unittest.main()
