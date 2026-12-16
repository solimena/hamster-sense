import socket

import pytest

from hamstersense.pose.synthetic import SyntheticSpec, write_synthetic_video


@pytest.fixture(autouse=True)
def _no_package_installs(monkeypatch):
    """No test may install the analysis engine (DeepLabCut) or anything else: the installer refuses unless a test replaces it explicitly."""
    monkeypatch.setenv("HAMSTERSENSE_DISABLE_ENGINE_INSTALL", "1")


@pytest.fixture(autouse=True)
def _no_network(monkeypatch, request):
    """CI tests must never touch the network (except the opt-in real-inference smoke test)."""
    if request.node.get_closest_marker("real_inference"):
        return

    def blocked(*a, **k):
        raise RuntimeError("network access is forbidden in tests")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)


@pytest.fixture(scope="session")
def synth_clip(tmp_path_factory):
    """Synthetic clip generated at runtime (no committed media)."""
    d = tmp_path_factory.mktemp("synth")
    return write_synthetic_video(d / "clip.mp4", SyntheticSpec(seed=0))
