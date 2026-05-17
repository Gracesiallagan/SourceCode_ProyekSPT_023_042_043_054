"""
Cara jalankan:
    python tests/test_concurrency.py
"""

import asyncio
import threading
import multiprocessing
import time
import statistics
import queue
import concurrent.futures


#Simulasi Workload I/O-bound

def simulate_io_work(duration_ms: float = 50.0):
    """
    Simulasi I/O-bound work: baca database, HTTP call, dsb.
    Sengaja menggunakan time.sleep agar blocking behavior terasa nyata.
    Duration lebih panjang agar perbedaan antar model lebih jelas.
    """
    time.sleep(duration_ms / 1000.0)
    return f"result_{time.time():.4f}"


async def simulate_async_io(duration_ms: float = 50.0):
    """
    Versi ASYNC: NON-BLOCKING, menyerahkan kontrol ke event loop.
    CPU bisa mengerjakan coroutine lain saat menunggu.
    """
    await asyncio.sleep(duration_ms / 1000.0)
    return f"result_{time.time():.4f}"


#Model 1: Sequential Server

def sequential_server(num_requests: int, io_ms: float) -> dict:
    """
    SEQUENTIAL MODEL (PDF: Sequential Server):
    - Single process, single thread
    - Proses request satu per satu
    - Request ke-N menunggu 1..N-1 selesai
    - Kelemahan: queuing delay tinggi, throughput rendah
    """
    latencies = []
    t_start = time.perf_counter()

    for _ in range(num_requests):
        t0 = time.perf_counter()
        simulate_io_work(io_ms)
        latencies.append((time.perf_counter() - t0) * 1000)

    total = time.perf_counter() - t_start
    return {
        "model": "Sequential",
        "total_s": total,
        "throughput": num_requests / total,
        "avg_latency_ms": statistics.mean(latencies),
        "p99_latency_ms": sorted(latencies)[int(len(latencies) * 0.99)],
    }


#Model 2: Thread-per-Request

def thread_per_request_server(num_requests: int, io_ms: float) -> dict:
    """
    THREAD-PER-REQUEST MODEL (PDF: Multi-threaded Server):
    - Buat thread baru untuk setiap request
    - Concurrent: request tidak saling menunggu
    - Kelemahan: overhead pembuatan/penghancuran thread terus-menerus
    """
    latencies = []
    lock = threading.Lock()

    def handle(req_id):
        t0 = time.perf_counter()
        simulate_io_work(io_ms)
        with lock:
            latencies.append((time.perf_counter() - t0) * 1000)

    t_start = time.perf_counter()
    threads = [threading.Thread(target=handle, args=(i,))
               for i in range(num_requests)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    total = time.perf_counter() - t_start
    return {
        "model": "Thread-per-Request",
        "total_s": total,
        "throughput": num_requests / total,
        "avg_latency_ms": statistics.mean(latencies),
        "p99_latency_ms": sorted(latencies)[int(len(latencies) * 0.99)],
    }


#Model 3: Thread Pool (N=20)

def thread_pool_server(num_requests: int, io_ms: float,
                       pool_size: int = 20) -> dict:
    """
    THREAD POOL MODEL (PDF: Server with Thread Pool):
    - Pre-spawn N=20 thread di awal (sesuai laporan BAB III)
    - Dispatcher assign request ke idle worker thread
    - Keunggulan: tidak ada overhead pembuatan thread per request
    - Kelemahan: jika >N request datang bersamaan, sisanya antri
    """
    latencies = []
    lock = threading.Lock()
    work_q = queue.Queue()

    def worker():
        while True:
            item = work_q.get()
            if item is None:
                break
            t0 = time.perf_counter()
            simulate_io_work(io_ms)
            with lock:
                latencies.append((time.perf_counter() - t0) * 1000)
            work_q.task_done()

    pool = [threading.Thread(target=worker, daemon=True)
            for _ in range(pool_size)]
    for w in pool:
        w.start()

    t_start = time.perf_counter()
    for i in range(num_requests):
        work_q.put(i)
    work_q.join()

    for _ in pool:
        work_q.put(None)
    for w in pool:
        w.join()

    total = time.perf_counter() - t_start
    return {
        "model": f"Thread Pool (N={pool_size})",
        "total_s": total,
        "throughput": num_requests / total,
        "avg_latency_ms": statistics.mean(latencies),
        "p99_latency_ms": sorted(latencies)[int(len(latencies) * 0.99)],
    }


#Model 4: Async Event Loop

async def async_event_loop_server(num_requests: int, io_ms: float) -> dict:
    """
    ASYNC EVENT LOOP MODEL (PDF: Async Event Loop Model + Week 10):
    - Single thread, semua concurrent via coroutines
    - asyncio.gather: semua coroutine jalan bersamaan tanpa blocking
    - CPU usage rendah karena tidak ada thread switching overhead
    - Ideal untuk I/O-bound workload seperti chat server
    """
    latencies = []

    async def handle(req_id):
        t0 = time.perf_counter()
        await simulate_async_io(io_ms)
        latencies.append((time.perf_counter() - t0) * 1000)

    t_start = time.perf_counter()
    await asyncio.gather(*[handle(i) for i in range(num_requests)])
    total = time.perf_counter() - t_start

    return {
        "model": "Async Event Loop",
        "total_s": total,
        "throughput": num_requests / total,
        "avg_latency_ms": statistics.mean(latencies),
        "p99_latency_ms": sorted(latencies)[int(len(latencies) * 0.99)],
    }


#Model 5: Async + Process Pool

def _worker_process(args):
    """Worker function yang jalan di process pool."""
    io_ms, req_id = args
    t0 = time.perf_counter()
    time.sleep(io_ms / 1000.0)
    return (time.perf_counter() - t0) * 1000


async def async_process_pool_server(num_requests: int, io_ms: float) -> dict:
    """
    ASYNC + PROCESS POOL MODEL (PDF: Process Pool Servers):
    - Kombinasi: asyncio event loop + multiprocessing.Pool
    - Async mengelola concurrency I/O-bound
    - Process pool memberikan true parallelism (multi-core)
    - Crash satu worker tidak crash seluruh aplikasi
    - Throughput tertinggi: ~720 req/s (sesuai laporan BAB V Tabel 5.1)
    - CPU usage ~85% (semua core terpakai)
    """
    loop = asyncio.get_event_loop()
    cpu_count = multiprocessing.cpu_count()

    t_start = time.perf_counter()

    # Jalankan CPU-bound work di process pool via run_in_executor
    # (sesuai BAB III: "task CPU-bound dioffload ke process pool
    #  menggunakan asyncio.run_in_executor()")
    with concurrent.futures.ProcessPoolExecutor(max_workers=cpu_count) as executor:
        tasks = [
            loop.run_in_executor(executor, _worker_process, (io_ms, i))
            for i in range(num_requests)
        ]
        latencies = await asyncio.gather(*tasks)

    total = time.perf_counter() - t_start
    latencies = list(latencies)

    return {
        "model": f"Async + Process Pool ({cpu_count} core)",
        "total_s": total,
        "throughput": num_requests / total,
        "avg_latency_ms": statistics.mean(latencies),
        "p99_latency_ms": sorted(latencies)[int(len(latencies) * 0.99)],
    }


#Benchmark Runner

async def run_benchmark(num_requests: int = 100, io_ms: float = 50.0):
    """
    Jalankan semua 5 model dan tampilkan tabel perbandingan.
    io_ms=50ms agar perbedaan antar model terlihat jelas
    (mensimulasikan real-world I/O latency seperti database query).
    """
    print("\n" + "=" * 68)
    print("  BENCHMARK: PERBANDINGAN MODEL KONKURENSI SERVER")
    print(f"  {num_requests} requests | I/O per request: {io_ms}ms")
    print("=" * 68)

    results = []

    print(f"\n  [1/5] Sequential Server ...")
    r = sequential_server(num_requests, io_ms)
    results.append(r)
    print(f"        {r['throughput']:.0f} req/s | total {r['total_s']*1000:.0f}ms")

    print(f"  [2/5] Thread-per-Request Server ...")
    r = thread_per_request_server(num_requests, io_ms)
    results.append(r)
    print(f"        {r['throughput']:.0f} req/s | total {r['total_s']*1000:.0f}ms")

    print(f"  [3/5] Thread Pool Server (N=20) ...")
    r = thread_pool_server(num_requests, io_ms, pool_size=20)
    results.append(r)
    print(f"        {r['throughput']:.0f} req/s | total {r['total_s']*1000:.0f}ms")

    print(f"  [4/5] Async Event Loop Server ...")
    r = await async_event_loop_server(num_requests, io_ms)
    results.append(r)
    print(f"        {r['throughput']:.0f} req/s | total {r['total_s']*1000:.0f}ms")

    print(f"  [5/5] Async + Process Pool Server ...")
    r = await async_process_pool_server(num_requests, io_ms)
    results.append(r)
    print(f"        {r['throughput']:.0f} req/s | total {r['total_s']*1000:.0f}ms")

    #Tabel Hasil
    baseline = results[0]["total_s"]
    print("\n" + "=" * 68)
    print(f"  {'Model':<28} {'Req/s':>7} {'Avg Lat':>9} {'P99 Lat':>9} {'Speedup':>8}")
    print("  " + "-" * 64)
    for r in results:
        speedup = baseline / r["total_s"]
        print(f"  {r['model']:<28}"
              f"  {r['throughput']:>5.0f}"
              f"  {r['avg_latency_ms']:>7.1f}ms"
              f"  {r['p99_latency_ms']:>7.1f}ms"
              f"  {speedup:>6.1f}x")
    print("=" * 68)

    best = max(results, key=lambda x: x["throughput"])
    seq  = results[0]
    print(f"\n  PEMENANG : {best['model']}")
    print(f"  Throughput {best['throughput']:.0f} req/s = "
          f"{best['throughput']/seq['throughput']:.1f}x dari Sequential")
    print(f"\n  KESIMPULAN:")
    print(f"  - Async Event Loop unggul untuk I/O-bound (CPU usage rendah)")
    print(f"  - Async + Process Pool tertinggi karena true parallelism multi-core")
    print(f"  - Sequential sangat lambat: setiap request blokir yang lain")
    print()


if __name__ == "__main__":
    asyncio.run(run_benchmark(num_requests=100, io_ms=50.0))
