#!/usr/bin/env python3
"""Functional checks of one model: fully on the GPU, structured output,
tool call and, with --image, image input.

    python3 check.py MODEL [--url URL] [--num-ctx 16384] [--image assets/chart.png]

Prints one JSON document with "ok" per check; exit code 1 if one fails.
The image check expects assets/chart.png (four bars, the green one tallest).
"""

import argparse
import base64
import json
import sys

import common

SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "population": {"type": "integer"}},
    "required": ["city", "population"],
}
TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]


def chat(url, model, num_ctx, content, **extra):
    message = {"role": "user", "content": content} | extra.pop("message", {})
    return common.call(url, "/api/chat", {
        "model": model, "stream": False, "think": False,
        "options": common.SAMPLING | {"num_ctx": num_ctx},
        "messages": [message],
    } | extra)


def check_gpu(args):
    common.load_model(args.url, args.model, args.num_ctx)
    return common.require_full_gpu(args.url, args.model)


def check_schema(args):
    r = chat(args.url, args.model, args.num_ctx,
             "Name the capital of France and its population.", format=SCHEMA)
    answer = json.loads(r["message"]["content"])
    if not isinstance(answer.get("city"), str) or type(answer.get("population")) is not int:
        raise RuntimeError(f"does not match the schema: {answer}")
    return {"answer": answer}


def check_tool(args):
    r = chat(args.url, args.model, args.num_ctx,
             "What is the weather in Lisbon right now?", tools=TOOLS)
    calls = r["message"].get("tool_calls") or []
    names = [c["function"]["name"] for c in calls]
    if names[:1] != ["get_weather"]:
        raise RuntimeError(f"expected a get_weather call, got {names or r['message']}")
    return {"arguments": calls[0]["function"].get("arguments")}


def check_image(args):
    with open(args.image, "rb") as f:
        image = base64.b64encode(f.read()).decode()
    r = chat(args.url, args.model, args.num_ctx,
             "The picture shows a bar chart. How many bars are there, and what "
             "colour is the tallest bar?",
             message={"images": [image]})
    text = r["message"]["content"]
    low = text.lower()
    if "green" not in low or not ("4" in low or "four" in low):
        raise RuntimeError(f"expected four bars and green, got: {text}")
    return {"answer": text}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("--url", default=common.DEFAULT_URL)
    p.add_argument("--num-ctx", type=int, default=16384)
    p.add_argument("--image")
    args = p.parse_args(argv)

    checks = [("gpu", check_gpu), ("schema", check_schema), ("tool", check_tool)]
    if args.image:
        checks.append(("image", check_image))
    out, failed = {"model": args.model}, False
    for name, check in checks:
        try:
            out[name] = {"ok": True} | check(args)
        except Exception as exc:
            failed = True
            out[name] = {"ok": False, "error": str(exc) or repr(exc)}
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
