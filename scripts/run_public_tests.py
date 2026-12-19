"""Run publicly materializable unit tests (no private dataset/weights)."""
import argparse
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def walk(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from walk(test)
        else:
            yield test

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-preprocessing-tests", action="store_true",
                        help="also run the v2 tests; requires the nuScenes devkit")
    args = parser.parse_args()
    suites = [
        unittest.TestLoader().discover(str(ROOT / "RAP/tests"), pattern="test_*.py"),
        unittest.TestLoader().discover(str(ROOT / "tests"), pattern="test_*.py"),
    ]
    if args.with_preprocessing_tests:
        from Trajectory.v2.tests import test_upgrade
        suite = unittest.TestLoader().loadTestsFromModule(test_upgrade)
        excluded = "test_actual_mini_offline_online_parity_and_label_isolation"
        tests = [t for t in walk(suite) if not t.id().endswith(excluded)]
        print("Not run: " + excluded + " (requires local processed nuScenes mini).", flush=True)
        suites.append(unittest.TestSuite(tests))
    result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(suites))
    raise SystemExit(not result.wasSuccessful())

if __name__ == "__main__":
    main()
