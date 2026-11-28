def test_package_imports():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    import dioptrice
    assert dioptrice.__version__
