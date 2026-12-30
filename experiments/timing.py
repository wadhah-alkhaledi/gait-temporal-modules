"""Size, speed and memory of the seven encoders (Table 4; Section 3.6).

Encoder only (model.encode), untrained weights, input (batch, 6, L) with L = 128, 512 and 2,048.
  gpu_lat_*_ms   batch 1, mamba-ssm CUDA kernels; 20 warm-up and 300 timed passes (median, mean,
                 95th percentile), GPU synchronized before and after each pass
  gpu_thr_wps    batch 64, samples per second over 50 timed passes after 10 warm-up passes
  gpu_mem_mb     batch 64, peak allocated GPU memory during one pass minus the memory allocated before it
  cpu_lat_ms     batch 1, one CPU thread, median of 30 timed passes after 3 warm-up passes; the Mamba
                 encoders use the pure-PyTorch backend on the CPU (mamba-ssm has no CPU kernel)
The Transformer's positional table is extended to the longer inputs with the same formula. Each repeat
runs the encoders in a new random order (seeded by the repeat number). Requires a CUDA GPU and mamba-ssm.

Example (three repeats were run for the article):
  python experiments/timing.py --repeat 0 --out runs/timing_repeat0.csv
"""
from __future__ import annotations

import argparse
import csv
import time

import numpy as np
import torch

import common as C
from encoders import ARCHS, build_encoder, encoder_params, extend_positional_encoding

LENGTHS = [128, 512, 2048]


def make(arch, backend, device, length):
    torch.manual_seed(0)
    m = build_encoder(arch, backend)
    extend_positional_encoding(m, length // 4 + 8)
    return m.to(device).eval()


@torch.no_grad()
def gpu_measures(arch, length):
    dev = "cuda"
    m = make(arch, "fast", dev, length)
    x1 = torch.randn(1, 6, length, device=dev)
    for _ in range(20):
        m.encode(x1)
    torch.cuda.synchronize()
    lat = []
    for _ in range(300):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        m.encode(x1)
        torch.cuda.synchronize(); lat.append((time.perf_counter() - t0) * 1000)
    lat = np.array(lat)
    x64 = torch.randn(64, 6, length, device=dev)
    for _ in range(10):
        m.encode(x64)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(50):
        m.encode(x64)
    torch.cuda.synchronize(); thr = 64 * 50 / (time.perf_counter() - t0)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    m.encode(x64); torch.cuda.synchronize()
    mem = (torch.cuda.max_memory_allocated() - base) / 2**20
    del m, x1, x64
    torch.cuda.empty_cache()
    return float(np.median(lat)), float(lat.mean()), float(np.percentile(lat, 95)), thr, mem


@torch.no_grad()
def cpu_latency(arch, length):
    backend = "minimal" if "mamba" in arch else "fast"
    m = make(arch, backend, "cpu", length)
    x = torch.randn(1, 6, length)
    for _ in range(3):
        m.encode(x)
    lat = []
    for _ in range(30):
        t0 = time.perf_counter(); m.encode(x); lat.append((time.perf_counter() - t0) * 1000)
    return float(np.median(lat))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeat", type=int, required=True)
    ap.add_argument("--out", required=True, help="output CSV file")
    a = ap.parse_args()
    torch.set_num_threads(1)
    order = list(ARCHS)
    np.random.default_rng(a.repeat).shuffle(order)
    gpu = torch.cuda.get_device_name(0)
    rows = []
    for arch in order:
        mm = build_encoder(arch, "fast")
        enc, tot = encoder_params(mm), sum(p.numel() for p in mm.parameters())
        for L in LENGTHS:
            med, mean, p95, thr, mem = gpu_measures(arch, L)
            cpu = cpu_latency(arch, L)
            rows.append(dict(repeat=a.repeat, arch=arch, length=L, encoder_params=enc, total_params=tot, gpu=gpu,
                             gpu_lat_median_ms=round(med, 4), gpu_lat_mean_ms=round(mean, 4), gpu_lat_p95_ms=round(p95, 4),
                             gpu_thr_wps=round(thr, 1), gpu_mem_mb=round(mem, 2), cpu_lat_median_ms=round(cpu, 3)))
            print(f"repeat {a.repeat} {arch:17s} L{L:<5d} gpu {med:7.3f} ms  thr {thr:9.0f} w/s  "
                  f"mem {mem:7.1f} MB  cpu {cpu:9.2f} ms", flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("saved", a.out)


if __name__ == "__main__":
    main()
