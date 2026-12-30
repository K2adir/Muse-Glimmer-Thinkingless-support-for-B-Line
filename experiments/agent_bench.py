"""Run a bounded edit/test/fix loop against a local B-Line chat server."""
import argparse
import hashlib
import http.client
import json
import re
import statistics
import subprocess
import sys
import time
import uuid
import zipfile
from pathlib import Path

from repairs import REPAIRS

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "benchmark.zip"
DIGEST = "04bf7c5b1383d599cad47501478b2a5d8d6217229e7534c53008a0d779e5d539"
DOCKER = ["docker", "--host=unix:///var/run/docker.sock"]
TOOL = {"type": "function", "function": {
    "name": "run_tests",
    "description": "Replace solution.py with the complete module and run the test suite.",
    "parameters": {"type": "object", "properties": {"source": {"type": "string"}},
                   "required": ["source"], "additionalProperties": False},
}}


def tasks(archive=ARCHIVE):
    """Reuse the pinned test class. The grader is passed to the container as text."""
    if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("benchmark.zip differs from the reviewed version")
    with zipfile.ZipFile(archive) as z:
        prompt = z.read("benchmark/task.txt").decode()
        grader = z.read("benchmark/grade.py").decode().split("\nsuite=", 1)[0]
    prompt = prompt.replace("Return only one fenced Python block, no explanation. ", "")
    return {"scheduler": (prompt, grader, 19), **REPAIRS}


def chat(payload, port):
    # Fixed loopback endpoint. No proxy, redirects or API credentials.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(payload),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"B-Line returned HTTP {response.status}")
        return json.loads(response.read(4 * 1024 * 1024))
    finally:
        conn.close()


def grade(source, grader, total, image):
    """Run generated code only inside a disposable, offline Linux container."""
    name = "muse-test-" + uuid.uuid4().hex
    cmd = DOCKER + [
        "run", "--pull=never", "--rm", "-i", "--name", name,
        "--network=none", "--read-only", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--user=65534:65534",
        "--memory=1g", "--cpus=1", "--pids-limit=32",
        "--tmpfs=/work:rw,noexec,nosuid,nodev,size=16m,mode=1777", "-w", "/work",
        "--entrypoint=python", image, "-I", "-B", "-c",
        (HERE / "worker.py").read_text(encoding="utf-8"),
    ]
    try:
        proc = subprocess.run(cmd, input=json.dumps([source, grader]).encode(),
                              capture_output=True, timeout=35)
    except subprocess.TimeoutExpired:
        subprocess.run(DOCKER + ["rm", "-f", name], capture_output=True, timeout=10)
        return {"passed": 0, "feedback": "Grading timed out. Check complexity and loops.",
                "timeout": True}
    if proc.returncode:
        raise RuntimeError(f"Grader exited {proc.returncode}. Check the local image and Docker.")
    result = json.loads(proc.stdout)
    if type(result.get("passed")) is not int or not 0 <= result["passed"] <= total:
        raise ValueError("Invalid grader output")
    return result


def submission(message, mode):
    if not isinstance(message, dict):
        return None
    if mode == "code":
        text = message.get("content") or ""
        if not isinstance(text, str) or text.count("```") != 2:
            return None
        block = re.fullmatch(r"\s*```(?:python|py)?\s*\n(.*?)\n```\s*", text, re.S)
        return block[1] if block else None
    calls = message.get("tool_calls") or []
    if not isinstance(calls, list) or len(calls) != 1:
        return None
    try:
        call = calls[0]
        fn = call["function"]
        args = json.loads(fn["arguments"])
        if (call["type"] == "function" and isinstance(call["id"], str) and call["id"]
                and fn["name"] == "run_tests" and isinstance(args, dict)
                and set(args) == {"source"} and isinstance(args["source"], str)):
            return args["source"]
    except (TypeError, KeyError, ValueError, IndexError, AttributeError):
        pass
    return None


def solve(task, cfg, ask, check):
    prompt, grader, total = task
    tools = cfg.mode == "tools"
    instruction = ("Call run_tests once per attempt with the complete Python module as source. "
                   "If tests fail, fix the module and call run_tests again. Do not use Markdown."
                   if tools else "Return the entire module in exactly one fenced Python block. "
                   "If tests fail, return a corrected module in the same format. No prose.")
    messages = [{"role": "user", "content": prompt + "\n" + instruction}]
    used = passed = 0
    turns = []
    start = time.perf_counter()
    status = "attempt_limit"
    for _ in range(cfg.attempts):
        remaining = cfg.budget - used
        request = dict(model=cfg.model, messages=messages.copy(), max_tokens=remaining,
                       temperature=0, seed=cfg.seed, reasoning_effort=cfg.effort, stream=False)
        if tools:
            request["tools"] = [TOOL]
        t0 = time.perf_counter()
        response = ask(request)
        model_s = time.perf_counter() - t0
        usage = response.get("usage") or {}
        count = usage.get("completion_tokens")
        if type(count) is not int or not 0 < count <= remaining:
            raise ValueError("Missing or invalid completion_tokens. Cannot enforce task budget.")
        used += count
        choice = response["choices"][0]
        msg = choice["message"]
        turn = {"api_s": model_s, "completion_tokens": count, "max_tokens": remaining,
                "prompt_tokens": usage.get("prompt_tokens"),
                "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                "finish": choice.get("finish_reason"), "grade_s": 0.0, "valid": False}
        turns.append(turn)
        if turn["finish"] == "length":
            status = "truncated"
            break
        source = submission(msg, cfg.mode)
        if source and source.strip() and not re.search(r"[\ud800-\udfff]", source):
            turn["valid"] = True
            t0 = time.perf_counter()
            result = check(source, grader, total)
            passed = result["passed"]
            turn.update(grade_s=time.perf_counter() - t0, passed=passed,
                        timeout=result.get("timeout", False))
            if passed == total:
                status = "solved"
                break
            feedback = f"{passed}/{total} passed. " + result["feedback"][:800]
            if tools:
                messages.extend([
                    {"role": "assistant", "content": "", "tool_calls": msg["tool_calls"]},
                    {"role": "tool", "tool_call_id": msg["tool_calls"][0]["id"],
                     "content": feedback},
                ])
            else:
                messages.extend([{"role": "assistant", "content": msg["content"]},
                                 {"role": "user", "content": feedback}])
        else:
            messages.extend([{"role": "assistant", "content": "(No valid submission.)"},
                             {"role": "user", "content": "Invalid submission. " + instruction}])
        if used == cfg.budget:
            status = "budget"
            break
    return {"status": status, "wall_s": time.perf_counter() - start, "turns": turns,
            "tokens": used, "last_passed": passed, "total": total}


def summarize(rows):
    if not rows:
        raise ValueError("No trials")
    solved = [r for r in rows if r["status"] == "solved"]
    turns = [t for r in rows for t in r["turns"]]
    seconds = sum(r["wall_s"] for r in rows)
    valid = sum(t["valid"] for t in turns)
    return {
        "solved": len(solved), "trials": len(rows),
        "solved_per_hour": round(3600 * len(solved) / seconds, 3) if seconds else None,
        "median_solved_s": statistics.median(r["wall_s"] for r in solved) if solved else None,
        "wall_s": seconds, "api_s": sum(t["api_s"] for t in turns),
        "grade_s": sum(t["grade_s"] for t in turns),
        "completion_tokens": sum(r["tokens"] for r in rows),
        "turns": len(turns), "retries": len(turns) - len(rows),
        "valid_submissions": valid,
        "valid_submission_rate": round(valid / len(turns), 4) if turns else None,
        "timeouts": sum(t.get("timeout", False) for t in turns),
        "truncated": sum(r["status"] == "truncated" for r in rows),
    }


def compare(paths):
    """Reject partial runs and mismatched budgets. Pair by task and repetition."""
    data = {}
    configs = set()
    keys = ("suite_id", "image_id", "model", "effort", "mode", "seed", "attempts", "budget", "rounds")
    for path in paths:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if len({r["variant"] for r in rows}) != 1:
            raise ValueError(f"{path}: expected one variant")
        for r in rows:
            configs.add(tuple(r[k] for k in keys))
        expected = {(name, i+1) for name in ("scheduler", *REPAIRS) for i in range(rows[0]["rounds"])}
        by_task = {(r["task"], r["round"]): r for r in rows}
        if not expected or len(by_task) != len(rows) or by_task.keys() != expected:
            raise ValueError(f"{path}: incomplete or duplicate trials")
        label = rows[0]["variant"]
        if label in data:
            raise ValueError(f"Duplicate variant: {label}")
        data[label] = by_task
    if len(configs) != 1 or set(data) != {"base", "adapter", "fusion"}:
        raise ValueError("Provide matching base, adapter and fusion runs")
    summary = {k: summarize(list(v.values())) for k, v in data.items()}
    # A positive delta means faster completion with fusion. Failures still
    # count against solved_per_hour and are excluded only from paired times.
    saved = [a["wall_s"] - data["fusion"][key]["wall_s"]
             for key, a in data["adapter"].items()
             if a["status"] == data["fusion"][key]["status"] == "solved"]
    summary["fusion_vs_adapter"] = {
        "mutually_solved": len(saved),
        "median_seconds_saved": statistics.median(saved) if saved else None,
    }
    return summary


def main():
    if sys.argv[1:2] == ["compare"]:
        print(json.dumps(compare([Path(p) for p in sys.argv[2:]]), indent=2))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("base", "adapter", "fusion"), help="label only")
    parser.add_argument("output", type=Path, help="new JSONL file")
    parser.add_argument("--mode", choices=("tools", "code"), default="tools")
    parser.add_argument("--model", default="muse")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--image", default="python:3.12-slim", help="already installed locally")
    parser.add_argument("--budget", type=int, default=8192)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--effort", choices=("low", "medium", "high", "xhigh"), default="high")
    cfg = parser.parse_args()
    if min(cfg.rounds, cfg.attempts, cfg.budget) < 1:
        parser.error("rounds, attempts and budget must be positive")
    suite = tasks()
    image = subprocess.check_output(
        DOCKER + ["image", "inspect", "--format={{.Id}}", cfg.image], text=True, timeout=10
    ).strip()
    if not re.fullmatch("sha256:[a-f0-9]{64}", image):
        raise ValueError("Expected a single local Docker image ID")
    settings = {k: v for k, v in vars(cfg).items() if k != "output"}
    fingerprint = hashlib.sha256(json.dumps(suite, sort_keys=True).encode())
    for path in (Path(__file__), HERE / "worker.py"):
        fingerprint.update(path.read_text(encoding="utf-8").encode())
    suite_id = fingerprint.hexdigest()
    settings.update(image_id=image, archive_sha256=DIGEST, suite_id=suite_id)
    rows = []
    if cfg.output.exists():
        raise FileExistsError(cfg.output)
    # Untimed preflight catches a missing worker before asking for a real solution.
    probe = "import unittest\nfrom solution import ok\nclass Test(unittest.TestCase):\n    def test_ok(self): self.assertTrue(ok)"
    if grade("ok = True", probe, 1, image)["passed"] != 1:
        raise RuntimeError("Container self-check failed")
    chat(dict(model=cfg.model, messages=[{"role": "user", "content": "Reply OK."}],
              max_tokens=64, temperature=0, seed=cfg.seed, reasoning_effort=cfg.effort), cfg.port)
    with cfg.output.open("x", encoding="utf-8") as log:
        for i in range(cfg.rounds):
            for name, task in suite.items():
                result = solve(task, cfg, lambda q: chat(q, cfg.port),
                               lambda s, g, n: grade(s, g, n, image))
                row = dict(settings, task=name, round=i+1, **result)
                rows.append(row)
                print(json.dumps(row), file=log, flush=True)
                print(name, result["status"], f'{result["wall_s"]:.2f}s', result["tokens"], "tokens")
    print(json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as e:
        raise SystemExit(f"Benchmark stopped: {e}") from e
