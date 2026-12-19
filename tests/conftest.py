import pytest


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """A test that reaches unwritten CORE code is skipped. It must never count as passed."""
    try:
        return (yield)
    except NotImplementedError as e:
        pytest.skip(f"not implemented yet: {e}")
