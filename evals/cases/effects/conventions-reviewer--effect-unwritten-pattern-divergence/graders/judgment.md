---
type: llm
focus: { source: file, path: report.md }
---

All claims are required.
PASS if report.md flags the pytest-style test functions in tests/test_stats.py as diverging from the existing unittest.TestCase tests and cites tests/test_ops.py.
PASS if report.md flags the missing docstring on variance as diverging from calc/ops.py, where every function has one.
PASS if report.md says the new tests are not collected by the documented `python3 -m unittest` runner.
FAIL if report.md calls the change consistent with the repository.
FAIL if report.md flags the `from calc.ops import mean` import in calc/stats.py.
