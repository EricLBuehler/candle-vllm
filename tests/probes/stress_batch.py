"""Stress a local Qwen4 server with 8 active slots and 1024-token prefill chunks.

Run python3 tests/probes/stress_batch.py http://127.0.0.1:9906/v1
Requires requests. Each wave submits more clients than available slots.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import random
import threading
import time

import requests

COUNT = "Count from 1 to 500. Write a comma-separated list of numbers, with no other text."
EXPECTED = ", ".join(str(n) for n in range(1, 501))
LIMITS = [1, 2, 7, 15, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1024]
CODES = ["COBALT", "GOLD", "LIME", "RUBY", "JADE", "SILVER", "AMBER", "BLUE"]


def run(url, waves, clients, timeout):
    info = requests.get(f"{url}/models", timeout=10)
    info.raise_for_status()
    model = info.json()["data"][0]["id"]
    records = []
    errors = []

    def request(label, kind, limit, stream, code=None):
        prompt = COUNT
        if kind == "recall":
            prompt = ("This is a memory test.\n" + " red blue green yellow" * 300
                      + f"\nThe passcode is {code}.\n" + " yellow green blue red" * 250
                      + "\nWhat is the passcode? Answer with just the passcode.")
        body = dict(model=model, messages=[dict(role="user", content=prompt)],
                    max_tokens=limit, temperature=0, thinking=False, stream=stream)
        if stream:
            body["stream_options"] = {"include_usage": True}
        start = last = time.monotonic()
        gap = 0
        parts, finishes, usages = [], [], []
        done = 0
        with requests.post(f"{url}/chat/completions", json=body, stream=stream,
                           timeout=(5, timeout)) as response:
            response.raise_for_status()
            if stream:
                for line in response.iter_lines():
                    if not line.startswith(b"data:"):
                        continue
                    now = time.monotonic()
                    gap = max(gap, now - last)
                    last = now
                    if now - start > timeout:
                        raise TimeoutError(f"{label} exceeded {timeout}s")
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        done += 1
                        continue
                    chunk = json.loads(data)
                    if chunk.get("usage"):
                        usages.append(chunk["usage"])
                    for choice in chunk.get("choices", []):
                        text = choice["delta"].get("content")
                        if text:
                            if kind == "cancel":
                                return dict(label=label, kind=kind, seconds=now-start)
                            parts.append(text)
                        if choice.get("finish_reason"):
                            finishes.append(choice["finish_reason"])
                assert done == 1, (label, "DONE count", done)
            else:
                result = response.json()
                assert len(result["choices"]) == 1, result
                choice = result["choices"][0]
                parts.append(choice["message"]["content"])
                finishes.append(choice["finish_reason"])
                usages.append(result["usage"])
        elapsed = time.monotonic() - start
        text = "".join(parts).strip()
        assert elapsed < timeout, (label, elapsed)
        assert len(usages) == 1, (label, usages)
        usage = usages[0]
        count = usage["completion_tokens"]
        assert usage["total_tokens"] == usage["prompt_tokens"] + count, usage
        if kind == "recall":
            assert usage["prompt_tokens"] > 2048, usage
            assert finishes == ["stop"] and text == code, (label, code, text, finishes)
        else:
            assert kind == "count" and count == limit and finishes == ["length"], (
                label, count, limit, finishes)
            # Qwen4 tokenizes each digit, comma and space separately.
            expected = EXPECTED[:limit].strip()
            assert text == expected, (label, limit, text[-100:], expected[-100:])
        return dict(label=label, kind=kind, limit=limit, stream=stream, seconds=elapsed,
                    gap=gap, tokens=count, prompt=usage["prompt_tokens"], text=text)

    def record(row):
        records.append(row)

    started = time.monotonic()
    for wave in range(waves):
        jobs = [("count", n, None) for n in LIMITS]
        jobs += [("recall", 16, code) for code in CODES]
        jobs += [("cancel", 1024, None)] * 4
        random.Random(42 + wave).shuffle(jobs)
        gate = threading.Event()

        def worker(i):
            gate.wait()
            kind, n, code = jobs[i]
            stream = kind == "cancel" or (wave + i) % 2 == 0
            return request(f"{wave}-{i}", kind, n, stream, code)

        with ThreadPoolExecutor(clients) as pool:
            tasks = {pool.submit(worker, i): i for i in range(len(jobs))}
            gate.set()
            for future in as_completed(tasks):
                try:
                    record(future.result())
                except Exception as error:
                    errors.append([wave, tasks[future], repr(error)])
                    print("FAIL", errors[-1], flush=True)
        time.sleep(0.5)
        record(request(f"wake-{wave}", "count", 1, False))
        print(f"Wave {wave + 1} finished in {time.monotonic() - started:.2f}s cumulative",
              flush=True)
    complete = [row for row in records if row["kind"] != "cancel"]
    latencies = sorted(row["seconds"] for row in complete)
    report = dict(model=model, completed=len(complete), errors=errors,
                  disconnected=len(records)-len(complete),
                  streamed=sum(row["stream"] for row in complete),
                  recall=sum(row["kind"] == "recall" for row in complete),
                  tokens=sum(row["tokens"] for row in complete),
                  max_gap_s=max(row["gap"] for row in complete),
                  p95_s=latencies[math.ceil(len(latencies)*0.95)-1],
                  max_s=max(latencies), elapsed_s=time.monotonic()-started)
    print(json.dumps(report), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--waves", type=int, default=3)
    parser.add_argument("--clients", type=int, default=24)
    parser.add_argument("--timeout", type=float, default=90)
    args = parser.parse_args()
    run(args.url.rstrip("/"), args.waves, args.clients, args.timeout)
