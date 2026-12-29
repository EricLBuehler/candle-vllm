"""Check a running Qwen4 server with --prefill-chunk-size 1024 --max-num-seqs 8.

Run with Python 3 and requests. Pass the server URL including /v1 as the first argument.
"""

import concurrent.futures
import json
import sys
import threading
import time

import requests


def check_batch(url, model):
    prompt = "Count from 1 to 500. Write a comma-separated list of numbers, with no other text."
    long_prompt = "The passcode is COBALT.\n" + " red blue green yellow" * 550
    long_prompt += "\nWhat is the passcode? Answer with just the passcode."
    rows = [(1, 0), (19, 0.7), (16, 0), (9, 0), (37, 0.8), (65, 0)]
    barrier = threading.Barrier(len(rows))

    def request(index):
        limit, temperature = rows[index]
        body = dict(
            model=model, max_tokens=limit, temperature=temperature, thinking=False,
            messages=[dict(role="user", content=long_prompt if index == 2 else prompt)],
            stream=True, stream_options=dict(include_usage=True),
        )
        if temperature:
            body.update(top_k=20, top_p=0.95, frequency_penalty=0.25)
        barrier.wait(timeout=10)
        finishes, usages, text = [], [], []
        done = 0
        with requests.post(f"{url}/chat/completions", json=body, stream=True, timeout=120) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done += 1
                    continue
                chunk = json.loads(data)
                if chunk.get("usage"):
                    usages.append(chunk["usage"]["completion_tokens"])
                for choice in chunk.get("choices", []):
                    if choice.get("finish_reason"):
                        finishes.append(choice["finish_reason"])
                    text.append(choice["delta"].get("content") or "")
        content = "".join(text).strip()
        assert done == 1 and len(usages) == 1, (index, done, usages)
        if index == 2:
            assert "COBALT" in content and finishes == ["stop"], (content, finishes)
        else:
            assert usages == [limit] and finishes == ["length"], (index, usages, finishes)
            if temperature == 0:
                assert content.startswith("1"), content
        return content

    with concurrent.futures.ThreadPoolExecutor(len(rows)) as pool:
        list(pool.map(request, range(len(rows))))

    # Disconnect a streaming client and check a synchronous request after idle.
    body = dict(model=model, messages=[dict(role="user", content=prompt)],
                temperature=0, thinking=False, max_tokens=512, stream=True)
    with requests.post(f"{url}/chat/completions", json=body, stream=True, timeout=60) as r:
        r.raise_for_status()
        next(r.iter_lines(chunk_size=1))
    time.sleep(0.3)
    body.update(max_tokens=1, stream=False)
    r = requests.post(f"{url}/chat/completions", json=body, timeout=60)
    r.raise_for_status()
    assert r.json()["usage"]["completion_tokens"] == 1, r.text


if __name__ == "__main__":
    url = sys.argv[1].rstrip("/")
    model = requests.get(f"{url}/models", timeout=10).json()["data"][0]["id"]
    check_batch(url, model)
    print("Mixed requests and idle wakeup passed")
