"""
Guards for the CI/CD setup (Phase 9). They read the files; no Jenkins needed.

    <venv python> -m pytest -q
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JENKINSFILE = (ROOT / "Jenkinsfile").read_text(encoding="utf-8")


def stages():
    return re.findall(r"stage\('([^']+)'\)", JENKINSFILE)


def test_stages_run_in_the_safe_order():
    """Nothing is built before the tests pass, nothing deployed before the image passes its smoke test."""
    assert stages() == ["Checkout", "Unit tests", "Build image", "Smoke test image",
                        "Deploy to Kubernetes", "Verify deployment"]


def test_failed_deployment_rolls_back():
    deploy = JENKINSFILE.split("stage('Deploy to Kubernetes')")[1].split("stage('Verify deployment')")[0]
    verify = JENKINSFILE.split("stage('Verify deployment')")[1]
    assert "rollout undo" in deploy and "rollout undo" in verify
    assert "rollout status" in deploy


def test_images_are_tagged_with_the_commit():
    assert 'API_IMAGE = "voyage-api:git-${env.GIT_SHORT}"' in JENKINSFILE


def test_jenkins_secrets_are_never_committed():
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "07_jenkins/.env" in ignored and "07_jenkins/secrets/" in ignored
    casc = (ROOT / "07_jenkins" / "casc.yaml").read_text(encoding="utf-8")
    assert "${JENKINS_ADMIN_PASSWORD}" in casc                     # placeholder, not a password
    assert "allowAnonymousRead: false" in casc


def test_jenkins_uses_buildkit():
    """Without buildx Docker falls back to the legacy builder (no per-Dockerfile .dockerignore, lost cache)."""
    assert "docker-buildx-plugin" in (ROOT / "07_jenkins" / "Dockerfile").read_text(encoding="utf-8")
