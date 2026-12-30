"""Container-only grader, supplied to the image with python -I -B -c."""
import io
import json
import os
from pathlib import Path
import sys
import unittest


def run(grader):
    namespace = {"__name__": "benchmark_tests"}
    try:
        exec(compile(grader, "grade.py", "exec"), namespace)
    except (Exception, SystemExit) as exc:
        return {"passed": 0, "feedback": f"Import failed: {type(exc).__name__}: {exc}"[:400]}
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(namespace["Test"])
    result = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0).run(suite)
    problems = result.failures + result.errors + result.skipped
    feedback = []
    for test, detail in problems[:4]:
        reason = detail.strip().splitlines() or ["skipped"]
        feedback.append(f"{test.id().split('.')[-1]}: {reason[-1][:160]}")
    return {"passed": result.testsRun - len(problems), "feedback": "\n".join(feedback)}


def main():
    if os.getcwd() != "/work" or not Path("/.dockerenv").is_file() or os.getuid() != 65534:
        raise SystemExit("Use the disposable Docker worker via agent_bench.py")
    source, grader = json.load(sys.stdin)
    # Keep application output out of the parent process and test report.
    report_fd = os.dup(1)
    with open(os.devnull, "w") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
    Path("solution.py").write_text(source, encoding="utf-8")
    sys.path.append("/work")
    os.write(report_fd, json.dumps(run(grader)).encode())


if __name__ == "__main__":
    main()
