"""Run every unit test (API, model, logger) with one command:  python run_tests.py"""
import sys
import unittest

if __name__ == '__main__':
    suite = unittest.defaultTestLoader.discover('unittests', pattern='test_*.py', top_level_dir='.')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
