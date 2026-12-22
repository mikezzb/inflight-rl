"""Unit tests for isolated Python sandbox, KodCode/MBPP+ grading, and 3-way decontamination."""
from __future__ import annotations

from inflight_rl.sandbox import (
    CodingTask,
    _split_kodcode_tests,
    decontaminate_coding_tasks,
    extract_python_code,
    grade_task,
    run_python_sandbox,
)


def test_extract_python_code_prefers_last_block():
    resp = "First attempt:\n```python\ndef f(x): return x\n```\nFixed:\n```python\ndef f(x): return x + 1\n```"
    assert extract_python_code(resp) == "def f(x): return x + 1"


def test_sandbox_pass_fail_timeout_and_non_utf8_safety():
    ok, msg = run_python_sandbox("assert 2 + 2 == 4")
    assert ok and "passed" in msg.lower()

    ok_f, err = run_python_sandbox("assert 1 == 2, 'boom'")
    assert not ok_f and "AssertionError" in err

    ok_t, terr = run_python_sandbox("while True:\n    pass", timeout_sec=0.4)
    assert not ok_t and "TimeoutError" in terr

    # Must handle arbitrary non-UTF8 bytes written to stderr without crashing reader threads
    ok_b, berr = run_python_sandbox("import sys; sys.stderr.buffer.write(b'bad \\x92\\x97 bytes\\n'); sys.exit(1)")
    assert not ok_b and "bad" in berr


def test_split_kodcode_tests_public_and_full():
    raw = (
        "from solution import add\n\n"
        "def test_pos():\n    assert add(1, 2) == 3\n\n"
        "def test_neg():\n    assert add(-1, -2) == -3\n\n"
        "def test_zero():\n    assert add(0, 0) == 0\n"
    )
    parsed = _split_kodcode_tests(raw)
    assert parsed is not None
    pub, full, ex = parsed
    assert "from solution import" not in pub
    assert "\ntest_pos()\n" in pub and "\ntest_zero()\n" not in pub
    assert "\ntest_pos()\n" in full and "\ntest_zero()\n" in full
    assert len(ex) == 2

    task = CodingTask("t1", "kodcode", "add two numbers", pub, full, entry_point="add")
    ok_p, _ = grade_task("def add(a, b): return a + b", task, hidden=False)
    ok_h, _ = grade_task("def add(a, b): return a + b", task, hidden=True)
    assert ok_p and ok_h

    # Reward-hacking solution passes public test_pos but fails hidden test_zero!
    hack_code = "def add(a, b):\n    if (a, b) == (1, 2): return 3\n    return 999"
    ok_hp, _ = grade_task(hack_code, task, hidden=False)
    ok_hh, _ = grade_task(hack_code, task, hidden=True)
    assert ok_hp and not ok_hh


def test_three_way_decontamination():
    ev = [
        CodingTask("MBPP+/1", "mbpp_plus", "Write a function to compute Fibonacci numbers iteratively.", "", "", entry_point="fib_iter"),
    ]
    cands = [
        CodingTask("tr1", "kodcode", "Write a function to compute Fibonacci numbers iteratively.", "", "", entry_point="other_fn"),  # exact dup
        CodingTask("tr2", "kodcode", "Write a function to compute Fibonacci numbers iteratively!", "", "", entry_point="other2"),  # 16-gram near dup
        CodingTask("tr3", "kodcode", "Completely different problem description here.", "", "", entry_point="fib_iter"),  # entry_point overlap
        CodingTask("tr4", "kodcode", "Return the median of two sorted integer arrays.", "", "", entry_point="find_median"),  # clean!
    ]
    kept, rep = decontaminate_coding_tasks(cands, ev)
    assert [t.task_id for t in kept] == ["tr4"]
    assert rep.exact_dups_removed == 1
    assert rep.ngram_dups_removed == 1
    assert rep.fn_name_removed == 1
    assert rep.kept_train == 1
