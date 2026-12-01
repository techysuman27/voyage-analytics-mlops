"""
Runs real commands against the running system (API on Kubernetes, Docker, kubectl) and saves each command with
its exact output as a terminal-style PNG for the submission document (Phase 13).

    <venv python> -I docs/submission/terminal_shots.py            # all panels
    <venv python> -I docs/submission/terminal_shots.py k8s        # one group

Nothing is typed by hand: the text in each image is what the command printed at capture time. JSON answers are
pretty-printed (indented) for readability, and the panel says so.
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "screenshots"
API = "http://localhost:8080"
FONT = ImageFont.truetype(r"C:\Windows\Fonts\consola.ttf", 16)
FONT_B = ImageFont.truetype(r"C:\Windows\Fonts\consolab.ttf", 16)
BG, FG, BAR, PROMPT, DIM = "#0c1220", "#d8dee9", "#1b2333", "#7fb4ff", "#8a93a6"
MAX_COLS, MAX_LINES = 150, 48


def post(path: str, body) -> list[str]:
    return ["curl.exe", "-s", "-w", r"\nHTTP %{http_code}", "-X", "POST", API + path,
            "-H", "Content-Type: application/json", "-d", json.dumps(body)]


# name: (title, [(command shown, argv, pretty_json)])
PANELS: dict[str, dict[str, tuple[str, list]]] = {
    "api": {
        "10_api_health": ("Flask API on Kubernetes: readiness check", [
            ("curl.exe -s http://localhost:8080/health/ready", ["curl.exe", "-s", API + "/health/ready"], True)]),
        "11_api_flight_price": ("Flight price prediction (objective 2)", [
            ("curl.exe -s -X POST http://localhost:8080/api/v1/flights/predict -H \"Content-Type: application/json\" "
             "-d '{\"from\": \"Recife (PE)\", \"to\": \"Florianopolis (SC)\", \"flightType\": \"firstClass\", "
             "\"agency\": \"FlyingDrops\"}'",
             post("/api/v1/flights/predict", {"from": "Recife (PE)", "to": "Florianopolis (SC)",
                                              "flightType": "firstClass", "agency": "FlyingDrops"}), True)]),
        "12_api_refusals": ("The API refuses what it cannot price (HTTP 422 with the reason)", [
            ("curl.exe ... /api/v1/flights/predict -d '{\"from\": \"Rio de Janeiro (RJ)\", \"to\": \"Salvador (BH)\", "
             "\"flightType\": \"economic\", \"agency\": \"Rainbow\"}'",
             post("/api/v1/flights/predict", {"from": "Rio de Janeiro (RJ)", "to": "Salvador (BH)",
                                              "flightType": "economic", "agency": "Rainbow"}), True),
            ("curl.exe ... /api/v1/flights/predict -d '{\"from\": \"Recife (PE)\", \"to\": \"Natal (RN)\", "
             "\"flightType\": \"economic\", \"agency\": \"FlyingDrops\"}'",
             post("/api/v1/flights/predict", {"from": "Recife (PE)", "to": "Natal (RN)",
                                              "flightType": "economic", "agency": "FlyingDrops"}), True)]),
        "13_api_gender": ("Gender-label classifier deployed in the same API (objective 8)", [
            ("curl.exe -s -X POST http://localhost:8080/api/v1/users/gender/predict -H \"Content-Type: application/json\" "
             "-d '{\"name\": \"Maria Silva\"}'",
             post("/api/v1/users/gender/predict", {"name": "Maria Silva"}), True)]),
        "14_api_hotels": ("Hotel suggestions (objective 9): traveller 0 flying from Recife, 3 nights", [
            ("curl.exe -s -X POST http://localhost:8080/api/v1/hotels/recommend -H \"Content-Type: application/json\" "
             "-d '{\"origin\": \"Recife (PE)\", \"user_code\": 0, \"k\": 3, \"nights\": 3}'",
             post("/api/v1/hotels/recommend", {"origin": "Recife (PE)", "user_code": 0, "k": 3, "nights": 3}), True)]),
    },
    "docker": {
        "15_docker_images": ("Docker images built for the project (objective 3)", [
            ("docker images --filter \"reference=voyage*\"",
             ["docker", "images", "--filter", "reference=voyage*", "--format",
              "table {{.Repository}}\t{{.Tag}}\t{{.ID}}\t{{.CreatedSince}}\t{{.Size}}"], False),
            ("docker ps --format \"table {{.Names}}\\t{{.Image}}\\t{{.Status}}\"",
             ["docker", "ps", "--format", "table {{.Names}}\t{{.Image}}\t{{.Status}}"], False)]),
    },
    "k8s": {
        "16_k8s_resources": ("Kubernetes: deployment, pods, service and autoscaler (objective 4)", [
            ("kubectl get deploy,pods,svc,hpa -n voyage -o wide",
             ["kubectl", "get", "deploy,pods,svc,hpa", "-n", "voyage", "-o", "wide"], False),
            ("kubectl top pods -n voyage", ["kubectl", "top", "pods", "-n", "voyage"], False)]),
        "18_k8s_logs": ("Monitoring: the API's structured JSON request logs (one line per request)", [
            ("kubectl logs -l app=voyage-api -n voyage --tail=400 | Select-String '\"POST\"' | Select-Object -Last 10 | ForEach-Object Line",
             ["powershell", "-NoProfile", "-Command",
              "kubectl logs -l app=voyage-api -n voyage --tail=400 | Select-String '\"POST\"' | Select-Object -Last 10 | ForEach-Object Line"],
             False)]),
        "17_k8s_rollouts": ("Kubernetes: every Jenkins deployment is a recorded revision (rollback-ready)", [
            ("kubectl rollout history deployment/voyage-api -n voyage",
             ["kubectl", "rollout", "history", "deployment/voyage-api", "-n", "voyage"], False),
            ("kubectl get deployment voyage-api -n voyage -o jsonpath=\"{.spec.template.spec.containers[0].image}\"",
             ["kubectl", "get", "deployment", "voyage-api", "-n", "voyage", "-o",
              "jsonpath={.spec.template.spec.containers[0].image}"], False)]),
    },
}


def run(argv: list[str], pretty: bool) -> str:
    r = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    text = (r.stdout + r.stderr).rstrip()
    if pretty:
        body, _, status = text.rpartition("\nHTTP ")
        body = body if status.isdigit() else text
        try:
            body = json.dumps(json.loads(body), indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            pass
        text = body + (f"\n\nHTTP status: {status}" if status.isdigit() else "")
    return text


def wrap(line: str) -> list[str]:
    out = []
    while len(line) > MAX_COLS:
        out.append(line[:MAX_COLS])
        line = "    " + line[MAX_COLS:]
    return out + [line]


def render(title: str, blocks: list[tuple[str, str, bool]], out: Path) -> None:
    lines: list[tuple[str, str]] = []                       # (kind, text)
    for shown, output, pretty in blocks:
        for i, l in enumerate(wrap(shown)):
            lines.append(("cmd" if i == 0 else "cmd2", l))
        for l in output.splitlines():
            lines += [("out", x) for x in wrap(l)]
        if pretty:
            lines.append(("dim", "(JSON answer indented for readability)"))
        lines.append(("out", ""))
    if len(lines) > MAX_LINES:
        lines = lines[:MAX_LINES - 1] + [("dim", f"... {len(lines) - MAX_LINES + 1} more lines")]
    cw, lh, pad, bar = 9, 21, 18, 40
    header = f"Windows PowerShell  ·  {title}  ·  captured {datetime.now():%d %b %Y %H:%M}"
    width = max(1000, pad * 2 + cw * (max(len(t) for _, t in lines) + 4), 110 + cw * len(header))
    height = bar + pad + lh * len(lines) + pad
    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, width, bar], fill=BAR)
    for i, c in enumerate(["#ff5f57", "#febc2e", "#28c840"]):
        d.ellipse([14 + i * 22, 13, 28 + i * 22, 27], fill=c)
    d.text((90, 11), header, font=FONT_B, fill=DIM)
    y = bar + pad
    for kind, t in lines:
        if kind == "cmd":
            d.text((pad, y), "PS>", font=FONT_B, fill=PROMPT)
            d.text((pad + cw * 4, y), t, font=FONT_B, fill="#ffffff")
        elif kind == "cmd2":
            d.text((pad + cw * 4, y), t, font=FONT_B, fill="#ffffff")
        else:
            d.text((pad, y), t, font=FONT, fill=DIM if kind == "dim" else FG)
        y += lh
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    print("saved", out.relative_to(ROOT))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    groups = sys.argv[1:] or list(PANELS)
    for g in groups:
        for name, (title, cmds) in PANELS[g].items():
            blocks = [(shown, run(argv, pretty), pretty) for shown, argv, pretty in cmds]
            render(title, blocks, OUT / f"{name}.png")


if __name__ == "__main__":
    main()
