"""Check 25 local yes/no responses against the debiased 32-D checkpoint."""
import argparse
import json
import os
import random
import re
from urllib.error import URLError
from urllib.request import Request, urlopen

import torch

if __package__:
    from . import audit, model as box
else:
    import audit
    import model as box

ENDPOINT = "http://localhost:1234/v1/chat/completions"


def generate_queries(rules):
    """Keep labels for scoring only. All benchmark classes are nonempty."""
    rng = random.Random(42)
    queries = []
    for key, count, truth in (("subclass_of", 5, True),
                              ("held_out_transitive", 8, True),
                              ("disjoint_with", 12, False)):
        for a, b in rng.sample(rules[key], count):
            queries.append((a, b, truth))
    rng.shuffle(queries)
    return queries


def context(rules):
    # Give every question the same premises, without the transitive answers.
    inclusions = "\n".join(f"{a} < {b}" for a, b in rules["subclass_of"])
    exclusions = "\n".join(f"{a} ! {b}" for a, b in rules["disjoint_with"])
    return (
        "Answer only Yes or No using these rules. Each class is nonempty. "
        "A < B means every A is a B, and this relation is transitive. "
        "A ! B means no A is a B.\n" + inclusions + "\n" + exclusions
    )


def ask_local(system, question, model):
    body = {"model": model, "temperature": 0, "max_tokens": 8, "stream": False,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": question}]}
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("LM_API_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(ENDPOINT, data=json.dumps(body).encode(), headers=headers)
    try:
        with urlopen(request, timeout=120) as response:
            return json.load(response)["choices"][0]["message"]["content"]
    except (URLError, TimeoutError, KeyError, IndexError, TypeError, ValueError) as exc:
        raise SystemExit(f"LM Studio request failed at {ENDPOINT}: {exc}. "
                         "Check server, model ID and authentication or use --mock.") from exc


def parse_answer(text):
    match = re.fullmatch(r"\s*(yes|no)[.!]?\s*", text or "", re.IGNORECASE)
    return match.group(1).lower() == "yes" if match else None


def guard_answer(raw, lo, hi, a, b):
    inside = audit.is_contained(lo, hi, a, b)
    separate = audit.is_disjoint(lo, hi, a, b)
    if raw is None:
        return None, "INVALID_RESPONSE"
    if not inside and not separate:
        return raw, "BOX_ABSTAINS"
    verdict = bool(inside)
    if verdict != raw:
        return verdict, "CAUGHT_BY_SYMBOLIC_BOX"
    return raw, "AGREES"


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true", help="Use offline seeded coin flips")
    parser.add_argument("--model", default="mistral-7b-instruct")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rules = box.load_rules()
    ids = box.vocabulary(rules)
    lo, hi = box.load_boxes(32, "debiased", rules)
    queries = generate_queries(rules)
    system = context(rules)
    rng = random.Random(123)
    print("MOCK | synthetic coin flips, no LLM" if args.mock else f"LM Studio | {args.model}")
    labels = {True: "Yes", False: "No", None: "Invalid"}
    raw_hits = guarded_hits = 0
    for i, (a, b, truth) in enumerate(queries, 1):
        question = f"Is every instance of {a} also an instance of {b}?"
        reply = rng.choice(("Yes", "No")) if args.mock else ask_local(system, question, args.model)
        raw = parse_answer(reply)
        guarded, status = guard_answer(raw, lo, hi, ids[a], ids[b])
        raw_hits += raw == truth
        guarded_hits += guarded == truth
        print(f"{i:02} {question} {labels[raw]} -> {labels[guarded]} | {status}")
    n = len(queries)
    print(f"Raw LLM Accuracy (%)     = {100 * raw_hits / n:.2f} ({raw_hits}/{n})")
    print(f"Box-Guarded Accuracy (%) = {100 * guarded_hits / n:.2f} ({guarded_hits}/{n})")


if __name__ == "__main__":
    main()
