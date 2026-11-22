import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Filled by tests via tests/_checks.py; printed at the end of the run.
from tests._checks import RESULTS  # noqa: E402


def pytest_terminal_summary(terminalreporter):
    if not RESULTS:
        return
    tr = terminalreporter
    tr.section("measured errors vs golden (tolerances derived from decode.npz noise floor)")
    tr.write_line(f"{'check':58s} {'metric':8s} {'measured':>10s} {'tol':>10s} {'ratio':>6s}")
    for name, metric, val, tol in RESULTS:
        if tol != tol:  # NaN: informational row
            tr.write_line(f"{name:58s} {metric:8s} {val:10.3e} {'(info)':>10s}")
            continue
        ratio = val / tol if tol > 0 else (0.0 if val == 0 else float("inf"))
        flag = "" if val <= tol else "  <-- FAIL"
        tr.write_line(f"{name:58s} {metric:8s} {val:10.3e} {tol:10.3e} {ratio:6.2f}{flag}")
