"""
Guards for the Docker setup (Phase 6). These don't need Docker; they check the files.

    <venv python> -m pytest -q
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCKER = ROOT / "04_docker"


def pins(path: Path) -> dict:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+)==(\S+)", line.strip())
        if m:
            out[m.group(1).lower()] = m.group(2)
    return out


def test_image_packages_match_the_training_environment_exactly():
    """A model saved by one scikit-learn version must be loaded by the same version."""
    image, training = pins(DOCKER / "requirements-api.lock"), pins(ROOT / "setup" / "requirements-lock.txt")
    different = {p: (v, training.get(p)) for p, v in image.items() if training.get(p) != v}
    assert not different, f"image vs training versions differ: {different}"


def test_every_needed_package_is_in_the_lock():
    needed, lock = pins(DOCKER / "requirements-api.txt"), pins(DOCKER / "requirements-api.lock")
    assert set(needed) <= set(lock)
    assert all(lock[p] == v for p, v in needed.items())


def test_dockerfile_runs_as_non_root_with_a_healthcheck():
    text = (DOCKER / "Dockerfile.api").read_text(encoding="utf-8")
    assert "USER appuser" in text and "HEALTHCHECK" in text and "/health/ready" in text


def test_build_context_allows_only_what_the_image_needs():
    rules = [r.strip() for r in (DOCKER / "Dockerfile.api.dockerignore").read_text(encoding="utf-8").splitlines()
             if r.strip() and not r.startswith("#")]
    assert rules[0] == "*"                                        # everything excluded first
    allowed = {r[1:] for r in rules if r.startswith("!")}
    assert "models/flight_price/" in allowed and not any("data" in a for a in allowed)
