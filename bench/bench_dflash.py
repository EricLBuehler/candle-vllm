"""Compare warm, single-request candle-vllm decode with and without DFlash2.

Run from the repo root. Uses sequential loopback servers and the Python standard library.
"""
import argparse
import json
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import tempfile
import time
from urllib.request import ProxyHandler, Request, build_opener

urlopen = build_opener(ProxyHandler({})).open

PROMPTS = {
    "python": "Write a complete Python implementation of a thread-safe LRU cache with get, put and delete using collections.OrderedDict and threading.RLock, type hints and unit tests. Return only code.",
    "rust": "Implement a generic binary search in Rust for a sorted slice, including unit tests covering empty input, duplicates, and absent keys. Return only the code.",
    "prose": "Write a 600-word practical tutorial explaining how to diagnose a slow SQL query using indexes and query plans. Use a specific example.",
}
WARMUP = "Write a Python program to sort a linked list and test it."


def complete(base, model, prompt, limit):
    body = dict(model=model, messages=[dict(role="user", content=prompt)],
                temperature=0, thinking=False, stream=True, max_tokens=limit,
                stream_options={"include_usage": True})
    request = Request(base + "chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    start = time.monotonic()
    first_text = None
    parts = []
    usage = None
    with urlopen(request, timeout=1200) as response:
        for line in response:
            if line.startswith(b"data:") and b"[DONE]" not in line:
                event = json.loads(line[5:])
                usage = event.get("usage") or usage
                for choice in event["choices"]:
                    parts.append(choice["delta"].get("content") or "")
                    if first_text is None and parts[-1]:
                        first_text = time.monotonic() - start
    if first_text is None:
        raise RuntimeError("Server returned no text")
    if not usage or not usage["completion_time_costs"]:
        raise RuntimeError("Missing streamed token timings")
    return "".join(parts), time.monotonic() - start, first_text, usage


def measure(args, draft, log, graph=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address = "127.0.0.1:" + str(sock.getsockname()[1])
    base = f"http://{address}/v1/"
    cmd = [args.binary, "--h", address, "--m", args.model, "--max-num-seqs", "1",
           "--holding-time", "0", "--disable-prefix-cache", "--kv-fraction", str(args.kv_fraction)]
    if args.disable_cuda_graph:
        cmd.append("--disable-cuda-graph")
    if args.prefill_chunk_size is not None:
        cmd.extend(["--prefill-chunk-size", str(args.prefill_chunk_size)])
    if draft:
        cmd.extend(["--draft-model", args.draft_model, "--num-speculative-tokens", str(args.width)])
    env = os.environ.copy()
    env.pop("CANDLE_VLLM_DFLASH_PROFILE", None)
    if graph is not None:
        env["CANDLE_VLLM_METAL_GRAPH"] = str(int(graph))
        # Keep the verification schedule identical across the two runs.
        env["CANDLE_VLLM_DFLASH_ADAPTIVE"] = "0"
    results = {key: [] for key in args.tasks}
    with log.open("wb") as out:
        started = time.monotonic()
        proc = subprocess.Popen(cmd, env=env, stdout=out, stderr=subprocess.STDOUT)
        try:
            for _ in range(1800):
                if proc.poll() is not None:
                    raise RuntimeError(log.read_text()[-1200:])
                try:
                    with urlopen(base + "models", timeout=2) as response:
                        model = json.load(response)["data"][0]["id"]
                    break
                except OSError:
                    time.sleep(.2)
            else:
                raise TimeoutError("Server startup timed out")
            ready = time.monotonic() - started
            startup = log.read_text(errors="replace")
            if "DFlash2 Stats" in startup:
                raise RuntimeError("Startup warmup counted as a request")
            _, _, first, _ = complete(base, model, WARMUP, 48)
            if graph is not None:
                captured = bool(re.search(r"Captured Metal SwiGLU graphs: [1-9]", log.read_text(errors="replace")))
                if captured != graph:
                    raise RuntimeError("Use --features metal-graph and a model with a supported MLP")
            mode = "DFlash2" if draft else "Baseline"
            if graph is not None:
                mode += " graph on" if graph else " graph off"
            print(f"{mode} ready in {ready:.2f}s, first streamed text in {first:.3f}s", flush=True)
            for _ in range(args.repeats):
                for key in args.tasks:
                    offset = log.stat().st_size
                    text, elapsed, first, usage = complete(base, model, args.tasks[key], args.tokens)
                    lines = log.read_bytes()[offset:].decode(errors="replace")
                    stats = re.search(r"DFlash2 Stats: .*accepted=(\d+)/(\d+)", lines)
                    decoded = usage["completion_tokens"]
                    if not text or not 0 < decoded <= args.tokens or (draft and not stats):
                        raise RuntimeError(f"Unexpected decode length or speculation for {key}: {lines[-600:]}")
                    counts = tuple(map(int, stats.groups())) if stats else (0, 0)
                    rate = decoded * 1000 / usage["completion_time_costs"]
                    print(f"{mode} {key} input={usage['prompt_tokens']} first_text={first:.3f}s "
                          f"output={decoded} decode={rate:.2f} tok/s", flush=True)
                    results[key].append((text, rate, elapsed, *counts))
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    return results


def graph_report(tasks, eager, replay):
    print("task     mode       eager_t/s graph_t/s speedup identical")
    for key in tasks:
        for mode, off, on in zip(("Baseline", "DFlash2"), eager, replay):
            before, after = off[key], on[key]
            x, y = (statistics.harmonic_mean(row[1] for row in rows) for rows in (before, after))
            same = sum(a[0] == b[0] and a[3:] == b[3:] for a, b in zip(before, after))
            print(f"{key:<8} {mode:<10} {x:9.2f} {y:9.2f} {y/x:6.3f}x {same}/{len(before)}")
            if same != len(before):
                raise SystemExit(f"Graph replay changed text or acceptance for {key} {mode}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="target/release/candle-vllm")
    parser.add_argument("--model", required=True)
    parser.add_argument("--draft-model", required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tasks", nargs="+", choices=PROMPTS, default=list(PROMPTS))
    group.add_argument("--prompt-file", type=Path, help="Use one local UTF-8 prompt instead of the built-in tasks")
    parser.add_argument("--kv-fraction", type=float, default=0.25)
    parser.add_argument("--disable-cuda-graph", action="store_true")
    parser.add_argument("--prefill-chunk-size", type=int, help="Pass this value directly to the server")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=192)
    parser.add_argument("--width", type=int, default=7, help="Number of draft proposals")
    parser.add_argument("--min-tps", type=float, help="Require speedup and this minimum decode rate per task")
    parser.add_argument("--compare-metal-graph", action="store_true",
                        help="Compare graph off/on for baseline and DFlash2, checking outputs and acceptance")
    args = parser.parse_args()
    if args.prompt_file:
        args.tasks = {"file": args.prompt_file.read_text(encoding="utf-8")}
    else:
        args.tasks = {key: PROMPTS[key] for key in args.tasks}
    if (args.prefill_chunk_size is not None and args.prefill_chunk_size < 1):
        parser.error("Use a positive prefill chunk size")
    if args.repeats < 1 or not 1 <= args.tokens <= 512 or args.width < 1:
        parser.error("Use positive repeats and width and 1 to 512 output tokens")
    with tempfile.TemporaryDirectory() as tmp:
        graph = True if args.compare_metal_graph else None
        baseline = measure(args, False, Path(tmp) / "baseline.log", graph)
        draft = measure(args, True, Path(tmp) / "draft.log", graph)
        if args.compare_metal_graph:
            eager_draft = measure(args, True, Path(tmp) / "draft-off.log", False)
            eager_base = measure(args, False, Path(tmp) / "baseline-off.log", False)
            graph_report(args.tasks, (eager_base, eager_draft), (baseline, draft))
    failed = False
    print("task     base_t/s draft_t/s speedup acceptance base_sec draft_sec identical")
    for key in args.tasks:
        a, rates, times, _, _ = zip(*baseline[key])
        b, fast, elapsed, accepted, proposed = zip(*draft[key])
        x, y = map(statistics.harmonic_mean, (rates, fast))
        same = sum(i == j for i, j in zip(a, b))
        print(f"{key:<8} {x:8.2f} {y:9.2f} {y/x:6.2f}x {sum(accepted)/sum(proposed):9.1%} "
              f"{statistics.mean(times):8.3f} {statistics.mean(elapsed):9.3f} {same}/{len(a)}")
        if args.min_tps is not None and (y <= x or y < args.min_tps):
            failed = True
    if failed:
        raise SystemExit("Decode speed goal missed")


if __name__ == "__main__":
    main()
