"""Build a controlled input/output-length matrix from one tokenized source."""
import json


def make_lengths(token_file, tokenizer, inputs, outputs, target):
    source = json.loads(token_file.read_text(encoding="utf-8"))
    ids = source.get("tokens") if isinstance(source, dict) else source
    if not isinstance(ids, list) or not ids or any(type(t) is not int or t < 0 for t in ids):
        raise ValueError("expected a nonempty token array or an object with a tokens array")
    if not tokenizer.strip():
        raise ValueError("--tokenizer must identify the tokenizer used for the source IDs")
    if min(*inputs, *outputs) < 1 or max(inputs) > len(ids):
        raise ValueError("lengths must be positive and source must cover the longest input")
    if len(set(inputs)) != len(inputs) or len(set(outputs)) != len(outputs):
        raise ValueError("duplicate length")
    with target.open("x", encoding="utf-8") as out:
        for n in inputs:
            for m in outputs:
                case = dict(id=f"in{n}-out{m}", task="fixed_tokens", tokenizer=tokenizer,
                            prompt_token_ids=ids[:n], output_tokens=m)
                out.write(json.dumps(case) + "\n")
