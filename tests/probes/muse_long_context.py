"""Check Muse GGUF retrieval before and after a prefix hit on a running candle-vllm server.

Run against each KV cache setting with prefix caching enabled, for example
python3 tests/probes/muse_long_context.py http://127.0.0.1:8000/v1
"""
import argparse
import json
import random
from urllib.request import ProxyHandler, Request, build_opener

# Keep local inference traffic off any proxy inherited from the shell.
urlopen = build_opener(ProxyHandler({})).open

WORDS = (
    "fox bird short table iron cabin pond plate earth stream pear grape metal house "
    "train snow book mountains white winter lemon banks sign forest pearl shell "
    "orange berry timber map glass wire oak gold coin"
).split()
ANSWER = "MAPLE-6249"


def inventory(size, repetitive):
    rng = random.Random(size)
    rows = [
        f"Storage bin {i}: standard components, status inspected and approved."
        if repetitive else f"{i} " + " ".join(rng.sample(WORDS, 12))
        for i in range(size)
    ]
    rows[2] = f"The unique verification code for Project Lantern is {ANSWER}."
    return (
        "Read the inventory carefully and answer the question at the end.\n"
        + "\n".join(rows)
        + "\nWhat is the verification code for Project Lantern? Reply with only the exact verification code."
    )


def check(base, model, prompt, repeat, args):
    body = dict(model=model, messages=[dict(role="user", content=prompt)],
                temperature=0, max_tokens=2048, reasoning_effort=args.effort, stream=True,
                stream_options={"include_usage": True})
    request = Request(base + "/chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    usage = {}
    finish = None
    reasoning_chars = 0
    content = []
    with urlopen(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:") or b"[DONE]" in line:
                continue
            event = json.loads(line[5:])
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                reasoning_chars += len(delta.get("reasoning_content") or "")
                content.append(delta.get("content") or "")
                finish = choice.get("finish_reason") or finish
    answer = "".join(content).strip()
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    tokens = usage["prompt_tokens"]
    ok = finish == "stop" and answer == ANSWER and (not repeat or cached >= tokens - 128)
    if args.require_reasoning:
        ok &= reasoning_chars > 0
    print(json.dumps(dict(ok=ok, repeat=repeat, prompt=tokens, cached=cached,
                          decoded=usage["completion_tokens"], finish=finish,
                          reasoning_chars=reasoning_chars, answer_chars=len(answer))), flush=True)
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="Server URL including /v1")
    parser.add_argument("--effort", default="none")
    parser.add_argument("--require-reasoning", action="store_true",
                        help="Fail if the stream contains no reasoning text")
    parser.add_argument("--extended", action="store_true",
                        help="Include a 53k-token prompt and replay")
    args = parser.parse_args()
    base = args.base.rstrip("/")
    with urlopen(base + "/models", timeout=15) as response:
        model = json.load(response)["data"][0]["id"]
    if "muse" not in model.lower():
        parser.error(f"Expected Muse, got {model}")
    passed = True
    sizes = [(880, False), (1000, True), (1900, False)]
    if args.extended:
        sizes.append((3600, False))
    for size, repetitive in sizes:
        prompt = inventory(size, repetitive)
        for repeat in [False, True]:
            passed &= check(base, model, prompt, repeat, args)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
