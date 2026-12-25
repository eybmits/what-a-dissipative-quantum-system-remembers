#!/usr/bin/env python3
"""Exact-moment linear memory capacity of the channels whose recall reaches past 300 delays (equal phases, two groups)
at a fixed amplitude, over the loss rate; the order recursion and the mixing law are those of run_five_spin_orders.py.

Run with:  python experiments/run_equal_phase_exact.py [--workers 3] [--threads 3]   (resumes)
The stored records cover equal phases up to gamma = 256.
"""
import argparse, json, sys
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_five_spin_orders as rfo   # sets the BLAS threads from --threads
import common

OUT = HERE.parent / "results" / "equal_phase_exact"
GAMMAS = (1.0, 4.0, 16.0, 64.0, 128.0, 256.0, 1024.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--seeds", type=int, default=8)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "orders.jsonl"
    done = {(r["seed"], r["design"], r["gamma"]) for r in map(json.loads, path.open())} if path.exists() else set()
    tasks = [(s, n, g, 1.0, n == "shared") for n in ("shared", "groups") for g in GAMMAS
             for s in common.deterministic_seeds(8)[:a.seeds] if (s, n, g) not in done]
    with get_context("spawn").Pool(a.workers) as pool, path.open("a") as fh:
        for r in pool.imap_unordered(rfo.case, tasks):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            print(r["design"], r["gamma"], r["seed"], "M300 %.2f M %.2f D %.2f single %.3f" % (
                r["memory300"], r["memory"], r["mean_order"], r["single"]),
                "tmem %.1f s %.2e" % (r["t_mem"], r["s"]) if "s" in r else "", r["seconds"], flush=True)


if __name__ == "__main__":
    main()
