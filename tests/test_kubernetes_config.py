"""
Guards for the Kubernetes manifests (Phase 7). They read the YAML files; no cluster needed,
so Jenkins can run them on every change.

    <venv python> -m pytest -q
"""
from pathlib import Path

import yaml

K8S = Path(__file__).resolve().parent.parent / "05_kubernetes"


def load(name):
    return yaml.safe_load((K8S / name).read_text(encoding="utf-8"))


def container():
    return load("deployment.yml")["spec"]["template"]["spec"]["containers"][0]


def test_at_least_two_replicas_and_updates_without_downtime():
    spec = load("deployment.yml")["spec"]
    assert spec["replicas"] >= 2
    assert spec["strategy"]["rollingUpdate"]["maxUnavailable"] == 0


def test_probes_use_the_api_health_endpoints():
    c = container()
    assert c["readinessProbe"]["httpGet"]["path"] == "/health/ready"
    assert c["livenessProbe"]["httpGet"]["path"] == "/health/live"
    assert c["startupProbe"]["periodSeconds"] * c["startupProbe"]["failureThreshold"] >= 30   # time to load the model


def test_every_pod_has_resource_requests_and_limits():
    r = container()["resources"]
    assert {"cpu", "memory"} <= set(r["requests"]) and {"cpu", "memory"} <= set(r["limits"])


def test_pods_run_locked_down():
    pod = load("deployment.yml")["spec"]["template"]["spec"]
    assert pod["securityContext"]["runAsNonRoot"] is True
    sc = container()["securityContext"]
    assert sc["allowPrivilegeEscalation"] is False and sc["readOnlyRootFilesystem"] is True


def test_service_targets_the_api_pods_and_port():
    svc, dep = load("service.yml"), load("deployment.yml")
    assert svc["spec"]["selector"] == dep["spec"]["selector"]["matchLabels"]
    assert svc["spec"]["ports"][0]["targetPort"] == container()["ports"][0]["containerPort"]


def test_autoscaler_points_at_the_deployment_and_never_goes_below_two():
    hpa = load("hpa.yml")["spec"]
    assert hpa["scaleTargetRef"]["name"] == load("deployment.yml")["metadata"]["name"]
    assert hpa["minReplicas"] >= 2 and hpa["maxReplicas"] > hpa["minReplicas"]
