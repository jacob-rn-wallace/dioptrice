"""Plain assertion-based test runner for Dioptrice (pytest is not required)."""

from __future__ import annotations

import importlib
import os
import sys
import time
import traceback


def main() -> int:
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(tests_dir)
    src_dir = os.path.join(root_dir, "src")
    for p in (src_dir, tests_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    files = sorted(
        f for f in os.listdir(tests_dir) if f.startswith("test_") and f.endswith(".py")
    )
    passed = 0
    failed = 0
    t_start = time.monotonic()

    for fname in files:
        mod_name = fname[:-3]
        mod = importlib.import_module(mod_name)
        test_names = sorted(n for n in dir(mod) if n.startswith("test_") and callable(getattr(mod, n)))
        for tname in test_names:
            fn = getattr(mod, tname)
            try:
                fn()
                passed += 1
                print(f"PASS {mod_name}.{tname}")
            except Exception:
                failed += 1
                print(f"FAIL {mod_name}.{tname}")
                traceback.print_exc()

    dt = time.monotonic() - t_start
    print(f"\n{passed} passed, {failed} failed in {dt:.2f}s")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
