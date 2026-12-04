"""Verify Item #11 (exact 642-step gradient accumulation & epoch traversal math) and Item #12 (resume determinism without repetition or skipping)."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]


def simulate_traversal(n_examples: int, epochs: int, accum: int, stop_at_step: int | None = None) -> tuple[list[tuple[int, int, int]], dict | None]:
    """Exact replica of train_akm_v4_lora.py loop & resume state indexing."""
    rng = random.Random(42)
    visited: list[tuple[int, int, int]] = []
    opt_step = 0
    micro = 0
    saved_state = None
    for ep in range(epochs):
        order = list(range(n_examples))
        rng.shuffle(order)
        for pos, idx in enumerate(order):
            visited.append((ep, pos, idx))
            micro += 1
            if micro == accum or (ep == epochs - 1 and pos == len(order) - 1):
                opt_step += 1
                micro = 0
                if stop_at_step is not None and opt_step == stop_at_step:
                    saved_state = {"epoch": ep, "pos": pos, "opt_step": opt_step}
                    return visited, saved_state
    return visited, saved_state


def resume_traversal(n_examples: int, epochs: int, accum: int, st: dict) -> list[tuple[int, int, int]]:
    rng = random.Random(42)
    visited: list[tuple[int, int, int]] = []
    start_ep = int(st["epoch"])
    start_pos = int(st["pos"]) + 1
    opt_step = int(st["opt_step"])
    micro = 0
    for ep in range(epochs):
        order = list(range(n_examples))
        rng.shuffle(order)
        if ep < start_ep:
            continue
        for pos, idx in enumerate(order):
            if ep == start_ep and pos < start_pos:
                continue
            visited.append((ep, pos, idx))
            micro += 1
            if micro == accum or (ep == epochs - 1 and pos == len(order) - 1):
                opt_step += 1
                micro = 0
    return visited


class TestStepMathAndResume(unittest.TestCase):
    def test_642_optimizer_steps_exact_math(self) -> None:
        rows = [json.loads(l) for l in (ROOT / "data/v4_prepared/expanded_train_v2.jsonl").open("r", encoding="utf-8") if l.strip()]
        n = len(rows)
        self.assertEqual(n, 5132)
        epochs, accum = 2, 16
        planned = (n * epochs + accum - 1) // accum
        self.assertEqual(planned, 642)  # 641 * 16 + 8 = 10264 micro-examples
        visited, _ = simulate_traversal(n, epochs, accum)
        self.assertEqual(len(visited), n * epochs)

    def test_resume_no_skip_no_duplicate_and_optimizer_scheduler_restore(self) -> None:
        n, epochs, accum = 5132, 2, 16
        full_seq, _ = simulate_traversal(n, epochs, accum)
        part1, st = simulate_traversal(n, epochs, accum, stop_at_step=25)
        self.assertIsNotNone(st)
        part2 = resume_traversal(n, epochs, accum, st)
        self.assertEqual(part1 + part2, full_seq)
        self.assertEqual(len(part1), 25 * 16)

        # Verify AdamW + LambdaLR state round-trip exactness
        p = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
        opt = torch.optim.AdamW([p], lr=5e-5, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / 10.0)
        for _ in range(5):
            opt.zero_grad()
            (p ** 2).sum().backward()
            opt.step()
            sched.step()
        lr_before = sched.get_last_lr()[0]
        p_before = p.detach().clone()

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "state.pt"
            torch.save({"opt": opt.state_dict(), "sched": sched.state_dict()}, ckpt)
            p2 = torch.nn.Parameter(p_before.clone())
            opt2 = torch.optim.AdamW([p2], lr=5e-5, weight_decay=0.01)
            sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda s: (s + 1) / 10.0)
            loaded = torch.load(ckpt, map_location="cpu", weights_only=False)
            opt2.load_state_dict(loaded["opt"])
            sched2.load_state_dict(loaded["sched"])
            self.assertAlmostEqual(sched2.get_last_lr()[0], lr_before, places=10)
            for _ in range(3):
                opt.zero_grad(); (p ** 2).sum().backward(); opt.step(); sched.step()
                opt2.zero_grad(); (p2 ** 2).sum().backward(); opt2.step(); sched2.step()
            self.assertTrue(torch.allclose(p, p2, atol=1e-7))
            self.assertAlmostEqual(sched.get_last_lr()[0], sched2.get_last_lr()[0], places=10)


if __name__ == "__main__":
    unittest.main()
