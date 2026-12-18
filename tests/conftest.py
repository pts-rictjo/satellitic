"""Shared pytest fixtures for optional integration test groups."""
import pytest


@pytest.fixture(autouse=True)
def _require_pyitu_for_marked_tests(request):
    """Keep pyitu tests selectable but harmless when the extra is absent."""
    if request.node.get_closest_marker("pyitu") is not None:
        pytest.importorskip("pyitu", reason="install satellitic[propagation] to run pyitu tests")
