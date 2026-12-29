"""Measure streamed batch latency and throughput on a warm candle-vllm server.

Run with Python 3 and requests. Start the server with --max-num-seqs 32
--h 127.0.0.1:9906 --disable-prefix-cache. The decode estimate assumes
requests start decoding together. Use end-to-end throughput if staggered.
"""

import argparse
import concurrent.futures
import json
import statistics
import threading
import time

import requests


def run_batch(url, model, batch, limit, temperature, repeats=0, *, single=False):
    barrier = threading.Barrier(batch)

    def request(index):
        prompt = (
            ("" if single else f"Topic {index}: ")
            + "The quick brown fox jumps over the lazy dog. " * repeats
            + "Write a long and detailed essay about the history of computers and mathematics."
        )
        data = dict(
            model=model,
            messages=[dict(role="user", content=prompt)],
            max_tokens=limit,
            temperature=temperature,
            stream=True,
            thinking=False,
            ignore_eos=True,  # Keep the timed workloads at a fixed token count.
            stream_options=dict(include_usage=True),
        )
        if not single:
            data.update(top_k=20, top_p=0.95)
        first = usage = None
        barrier.wait(timeout=30)
        start = time.perf_counter()
        with requests.post(f"{url}/chat/completions", json=data, stream=True, timeout=180) as r:
            r.raise_for_status()
            for line in r.iter_lines(chunk_size=1):
                if not line.startswith(b"data: {"):
                    continue
                chunk = json.loads(line[6:])
                if chunk.get("usage"):
                    usage = chunk["usage"]
                if chunk.get("choices"):
                    delta = chunk["choices"][0]["delta"]
                    if first is None and (delta.get("content") or delta.get("reasoning_content")):
                        first = time.perf_counter()
        end = time.perf_counter()
        if first is None or not usage or usage["completion_tokens"] != limit:
            raise RuntimeError(f"Request {index} did not return {limit} tokens, usage={usage}")
        return start, first, end, usage["prompt_tokens"]

    with concurrent.futures.ThreadPoolExecutor(batch) as pool:
        rows = list(pool.map(request, range(batch)))
    start = min(row[0] for row in rows)
    first = max(row[1] for row in rows)
    end = max(row[2] for row in rows)
    prompt = sum(row[3] for row in rows)
    return dict(
        prompt_tokens=prompt,
        last_first_token_ms=1000 * (first - start),
        prompt_tokens_per_s=prompt / (first - start),
        decode_tokens_per_s=batch * (limit - 1) / (end - first) if limit > 2 else None,
        output_tokens_per_s=batch * limit / (end - start),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:9906/v1")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--single", action="store_true",
        help="Measure one request at a time with a roughly 1K prompt and 512 greedy output tokens",
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    url = args.url.rstrip("/")
    response = requests.get(f"{url}/models", timeout=10)
    response.raise_for_status()
    model = response.json()["data"][0]["id"]
    if args.single:
        cases = [(1, 512, 0, 100)]
        warmups = cases
    else:
        warmups = [(1, 8, 0), (8, 8, 0.8), (1, 2, 0, 200)]
        cases = [(b, 96, t, 0) for b in (1, 8, 32) for t in (0, 0.8)]
        cases += [(1, 2, 0, 200), (8, 2, 0, 48)]
    for case in warmups:
        run_batch(url, model, *case, single=args.single)
    samples = {case: [] for case in cases}
    for _ in range(args.runs):
        for case in cases:
            samples[case].append(run_batch(url, model, *case, single=args.single))
    for (batch, limit, temp, _), runs in samples.items():
        medians = {
            key: round(statistics.median(row[key] for row in runs), 2)
            for key, value in runs[0].items() if value is not None
        }
        print(json.dumps(dict(model=model, batch=batch, max_tokens=limit,
                              temperature=temp, medians=medians, runs=runs)))


if __name__ == "__main__":
    main()
