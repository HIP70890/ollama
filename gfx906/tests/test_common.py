"""Tests for common.py, no server needed.

    python3 -m unittest discover -s gfx906/tests -v
"""

import unittest

import common
import soak


class Rates(unittest.TestCase):
    def test_rates(self):
        r = common.rates({
            "prompt_eval_count": 2000, "prompt_eval_duration": 4e9,
            "eval_count": 300, "eval_duration": 6e9,
            "load_duration": 1.26e9, "ttft_s": 4.123,
        })
        self.assertEqual(r["prompt_tps"], 500.0)
        self.assertEqual(r["gen_tps"], 50.0)
        self.assertEqual(r["load_s"], 1.3)
        self.assertEqual(r["ttft_s"], 4.12)

    def test_rates_without_counters(self):
        r = common.rates({})
        self.assertIsNone(r["prompt_tps"])
        self.assertIsNone(r["gen_tps"])
        self.assertIsNone(r["ttft_s"])


class Cache(unittest.TestCase):
    def test_from_cache(self):
        fresh = 3.6e9 / 1712  # a fresh evaluation: 1712 tokens in 3.6 s

        def r(seconds):
            return {"prompt_eval_count": 1712, "prompt_eval_duration": seconds * 1e9}

        self.assertFalse(soak.from_cache(r(3.6), fresh))
        self.assertFalse(soak.from_cache(r(2.9), fresh))
        self.assertTrue(soak.from_cache(r(0.6), fresh))    # restored from a checkpoint
        self.assertTrue(soak.from_cache(r(0.013), fresh))  # restored entirely
        self.assertFalse(soak.from_cache({}, fresh))


class Filler(unittest.TestCase):
    def test_length_and_repeatable(self):
        text = common.filler_prompt(1000)
        self.assertTrue(3800 <= len(text) <= 4200, len(text))
        self.assertEqual(text, common.filler_prompt(1000))


class FullGpu(unittest.TestCase):
    @staticmethod
    def ps(size, vram, name="m:1"):
        return lambda url, path: {"models": [{"name": name, "size": size, "size_vram": vram}]}

    def test_fully_loaded(self):
        info = common.require_full_gpu("u", "m:1", fetch=self.ps(8 * common.GIB, 8 * common.GIB))
        self.assertEqual(info, {"size_gib": 8.0, "vram_gib": 8.0})

    def test_partly_on_cpu(self):
        with self.assertRaisesRegex(RuntimeError, "not fully on the GPU"):
            common.require_full_gpu("u", "m:1", fetch=self.ps(10, 8))

    def test_not_loaded(self):
        with self.assertRaisesRegex(RuntimeError, "not loaded"):
            common.require_full_gpu("u", "m:1", fetch=self.ps(10, 10, name="other"))


if __name__ == "__main__":
    unittest.main()
