"""
test_gpu.py - Verifikasi GPU Processor
Cara jalankan:
    python tests/test_gpu.py
"""

import sys, os, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'server'))
from gpu_processor import GPUMessageProcessor


def label(ok, test, detail=""):
    tag    = "[ PASS ]" if ok else "[ FAIL ]"
    suffix = f" — {detail}" if detail else ""
    print(f"  {tag}  {test}{suffix}")
    return ok


def test_correctness():
    print("\n[TEST 1] Correctness — Output Dalam Range yang Benar")
    proc = GPUMessageProcessor()
    msgs = ["halo dunia", "pesan normal", "spam content",
            "ini test", "contoh teks biasa"]

    scores = proc.batch_sentiment_score(msgs)
    ok1 = label(all(0.0 <= float(s) <= 1.0 for s in scores),
                "Sentiment scores dalam range [0, 1]",
                f"scores={[round(float(s),3) for s in scores]}")

    hashes = proc.batch_hash(msgs)
    ok2 = label(all(len(h) == 12 for h in hashes),
                "Hash output valid (panjang = 12 karakter)",
                f"contoh: '{hashes[0]}'")

    flags = proc.batch_keyword_filter(msgs, banned=["spam"])
    ok3 = label(flags[2] == False and flags[0] == True,
                "Keyword filter benar (spam terdeteksi, normal aman)",
                f"flags={list(flags)}")

    return ok1 and ok2 and ok3


def test_speedup_increases_with_batch():
    """
    Verifikasi: speedup meningkat seiring besarnya batch.
    Sesuai laporan BAB V Tabel 5.3 — GPU makin efektif untuk batch besar.
    """
    print("\n[TEST 2] Speedup Meningkat Seiring Batch Size (Tabel 5.3)")
    proc = GPUMessageProcessor()

    print(f"\n  {'Batch':>8}  {'CPU (ms)':>10}  {'GPU (ms)':>10}  {'Speedup':>9}")
    print(f"  {'-'*44}")

    results = []
    for size in [100, 1_000, 10_000, 100_000]:
        r = proc.benchmark(size)
        results.append(r)
        print(f"  {r['batch_size']:>8,}  "
              f"{r['cpu_ms']:>9.1f}ms  "
              f"{r['gpu_ms']:>9.1f}ms  "
              f"{r['speedup']:>8.1f}x")

    # Speedup batch 100.000 harus lebih besar dari batch 100
    speedups = [r["speedup"] for r in results]
    increasing = speedups[-1] > speedups[0]

    ok1 = label(increasing,
                "Speedup batch 100.000 > batch 100 (GPU makin efektif)",
                f"{speedups[0]}x → {speedups[-1]}x")

    ok2 = label(max(speedups) > 30,
                "Max speedup > 30x pada batch besar (NumPy simulasi; GPU nyata >400x)",
                f"max={max(speedups):.1f}x")

    ok3 = label(results[-1]["throughput"] > 10_000,
                "Throughput GPU > 10.000 pesan/detik pada batch besar",
                f"{results[-1]['throughput']:,} msg/s")

    return ok1 and ok2 and ok3


def test_batch_consistency():
    """
    Verifikasi konsistensi: batch kecil dan besar menghasilkan
    distribusi score yang serupa (tidak ada bug pada skala berbeda).
    """
    print("\n[TEST 3] Konsistensi Batch Kecil vs Besar")
    proc = GPUMessageProcessor()

    small_scores = proc.batch_sentiment_score(["test"] * 10)
    large_scores = proc.batch_sentiment_score(["test"] * 10_000)

    small_mean = float(np.mean(small_scores))
    large_mean = float(np.mean(large_scores))

    ok1 = label(0.3 < small_mean < 0.7,
                "Distribusi score batch kecil (10) wajar",
                f"mean={small_mean:.3f}")

    ok2 = label(0.3 < large_mean < 0.7,
                "Distribusi score batch besar (10.000) wajar",
                f"mean={large_mean:.3f}")

    # Throughput batch besar harus jauh lebih tinggi per-pesan
    t0 = time.perf_counter()
    proc.batch_sentiment_score(["test"] * 1_000)
    throughput = 1_000 / (time.perf_counter() - t0)

    ok3 = label(throughput > 5_000,
                "Throughput batch > 5.000 pesan/detik",
                f"{throughput:,.0f} pesan/detik")

    return ok1 and ok2 and ok3


def main():
    print("\n" + "=" * 58)
    print("  GPU TEST SUITE  (Week 13)")
    print("  Memverifikasi klaim laporan BAB V Tabel 5.3")
    print("=" * 58)

    tests = [
        ("Correctness",                  test_correctness),
        ("Speedup Scaling (Tabel 5.3)",  test_speedup_increases_with_batch),
        ("Konsistensi Batch",            test_batch_consistency),
    ]

    passed = 0
    for name, fn in tests:
        try:
            ok = fn()
            if ok:
                passed += 1
        except Exception as e:
            print(f"  [ERROR] {name}: {e}")

    print("\n" + "=" * 58)
    print(f"  HASIL AKHIR: {passed}/{len(tests)} test passed")
    if passed == len(tests):
        print("  STATUS: SEMUA TEST GPU LULUS")
    print("=" * 58 + "\n")


if __name__ == "__main__":
    main()
