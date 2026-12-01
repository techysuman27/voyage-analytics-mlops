# Phase 6: Containerisation with Docker

> **One-line summary for the video:** "I packaged the API, the shared feature code and the champion model into
> one Docker image, with every package pinned to the exact versions that trained the model, running as a
> non-root user with a built-in health check. The proof that packaging changed nothing: the container predicts
> all 490 price combinations exactly as my PC does, ready in about 6 seconds, using about 130 MB of memory."

---

## 1. Where this sits in the pipeline

```
 4 model → 5 Flask API → [6 Docker image voyage-api:0.1.0] → 7 Kubernetes runs copies of it
                                     ▲                       → 9 Jenkins builds, tests and deploys it
```
Up to Phase 5 the API ran inside my Windows venv: it worked on *this* PC. A Docker image carries its own
operating system, Python, packages, code and model, so it runs the same anywhere Docker runs: a colleague's
laptop, a server, Kubernetes. Brief objective covered: **3 (containerisation)**.

## 2. Files

| File | What it does |
|---|---|
| `04_docker/Dockerfile.api` | The recipe for the image (8 commented steps) |
| `04_docker/Dockerfile.api.dockerignore` | Allow-list of what may enter the build: 6 items, no data |
| `04_docker/requirements-api.txt` | The 10 packages the API needs (readable "shopping list") |
| `04_docker/requirements-api.lock` | All 23 packages at the exact training versions (what is actually installed) |
| `04_docker/compose.yaml` | One-command start/stop, with a memory limit (Phase 11 adds the Streamlit app here) |
| `04_docker/smoke_test.py` | Checks a running API: ready, right version, 3 known prices, 4 refusals; `--parity` = all 490 combinations |
| `04_docker/results/` | `smoke_test.txt`, `benchmark_container.json`, `broken_model_check.txt` |
| `tests/test_docker_config.py` | 4 tests: image versions = training versions; non-root; health check; allow-list |

## 3. Concepts, explained simply

### Image and container
- **Image** = a frozen, read-only package: a small Linux system + Python + our packages + code + model.
  **Container** = a running instance of an image (you can start many from one image).
- **Analogy:** the image is a recipe card with sealed ingredients; a container is a dish cooked from it. Every dish
  tastes the same, whoever cooks it.
- **Why it matters here:** "it works on my machine" disappears. Kubernetes (Phase 7) and Jenkins (Phase 9) only
  ever deal with this image.

### Dockerfile, layers and the build cache
- The **Dockerfile** is the recipe, one step per line. Each step makes a **layer**; Docker remembers (caches) each
  layer and reuses it if that step and everything before it are unchanged.
- **So the order matters:** packages (slow, rarely change) are installed *before* the code (fast, changes
  often). In our measurements a full build took **107–112 s**, a rebuild with nothing changed **6.4 s**.
- `docker history` shows the layers: 376 MB of packages, then a few KB of code and 168 KB of model.

### Base image: `python:3.13-slim`
- Debian Linux with Python 3.13 and nothing extra ("slim": no compilers, no docs). Same Python version as training.

### Build context and `.dockerignore`
- `docker build … .` sends a folder (the **context**) to Docker. Our ignore file starts with `*` (exclude
  everything) and lets back in only 6 items, so the context is **180 KB** instead of the whole repo with 24 MB of
  CSVs: faster, smaller, and no data or secrets copied by accident.

### Pinning versions (the "same model" guarantee)
- A model saved with scikit-learn 1.9.1 should be loaded with 1.9.1; other versions can refuse to load it or,
  worse, give slightly different answers. So the image installs **all 23 packages at the training versions**
  (`--no-deps`, then `pip check` must say "No broken requirements found"), and a test fails if the two lists
  ever drift apart.

### Non-root user, ports, environment variables
- `USER appuser`: the app doesn't run as the all-powerful root user inside the container. If it were ever
  compromised, the attacker couldn't change the system.
- `-p 8000:8000` = this PC's port 8000 forwards to the container's port 8000. Inside, the app listens on `0.0.0.0`
  (all addresses), otherwise nothing outside the container could reach it.
- Settings (`PORT`, `THREADS`, `MODEL_DIR`) come from **environment variables**, so the same image can be
  configured differently without rebuilding.

### HEALTHCHECK
- Docker calls `/health/ready` every 15 s (after a 20 s grace period for the model to load). Three failures in a row
  → status **unhealthy**. Kubernetes uses the same idea with its own probes (Phase 7).

### Docker Compose
- A YAML file describing containers (image, ports, limits). `up -d --build` builds if needed and starts in the
  background; `ps` shows health; `down` stops and removes. With several services (API + Streamlit in Phase 11),
  they get a private network and find each other by name (`http://api:8000`).

## 4. Results

| Measure | Value |
|---|---|
| Image | `voyage-api:0.1.0`, **661 MB** on disk (376 MB of it numpy/pandas/scipy/scikit-learn); the October build's image was 862 MB |
| Packages in the image | 23 + the `voyage` package; **no pyarrow** (pandas 3 doesn't require it) |
| Build time | first **112 s**, full rebuild with a new package list **107 s**, rebuild with nothing changed **6.4 s** |
| Build context | **180 KB** |
| Start-up | model loaded in 4.3 s, **ready after 6.1 s**, Docker "healthy" after 15 s |
| Memory | **127–128 MB** (limit 512 MB), steady after the benchmark |
| Smoke test | **10/10 passed**, including **all 490 combinations identical to the local model** (max difference 0.0) |
| Speed in the container | one flight: median **8.9 ms**; 8 parallel clients: **99.5 req/s**, 0 errors (native Windows: 9.7 ms, 97 req/s) |
| Broken model test | alive 200, ready **503** with the exact reason, logged, Docker **unhealthy after 53 s** |
| Compose | `up -d --build` → healthy, 512 MB limit and `appuser` confirmed |
| Tests | **49 passed** |

**Reading the numbers:** Docker adds no measurable speed cost here; the container and Windows are within noise.
The image is big because of the scientific libraries, not our code (a few hundred KB).

## 5. Problems hit (symptom → cause → how found → fix → lesson)

| # | Symptom | Cause | How we found it | Fix | Lesson |
|---|---|---|---|---|---|
| 1 | The image had **python-dateutil 4.0.0**; training used 2.9.0.post0 | Only the 10 main packages were pinned; pip picked the newest version of each helper | Listed every package inside the image and compared with the training lock | `requirements-api.lock` pins all 23 at training versions, installed with `--no-deps` + `pip check`; a test now fails on any drift | "Pinned" must mean *every* package, and a test must keep it that way |
| 2 | Port 8000 and RAM were taken | The local API (Phase 5) and MLflow server were still running; only 0.8 GB RAM free | Listed listening ports and free memory before building | Stopped both servers (MLflow restarts in Phase 8) | Check what's running before starting something that needs the same port |
| 3 | The first "broken model" probe got "connection closed" | I asked after 5 s, before the server was even listening | The second try waited for `/health/live` first: 200 after ~5 s | Wait for the process before judging readiness | Probe timing matters, the same reason Kubernetes has start-up delays |
| 4 | Red "NativeCommandError" text around `docker logs` | PowerShell treats text on the error stream as an error; the app logs to stderr | Exit code and content were fine | None needed | Read the exit code |

## 6. How to run it

From the repo folder (Docker Desktop running):

```powershell
docker build -f 04_docker/Dockerfile.api -t voyage-api:0.1.0 .
```
```powershell
docker compose -f 04_docker/compose.yaml up -d
```
```powershell
& "$HOME\venvs\voyage\Scripts\python.exe" -I 04_docker/smoke_test.py --base http://127.0.0.1:8000 --parity
```
```powershell
docker compose -f 04_docker/compose.yaml ps
```
```powershell
docker compose -f 04_docker/compose.yaml down
```

## 7. What to show in the video (section 5, *MLOps Pipeline & Deployment*)
1. The Dockerfile, top to bottom (about 40 s): base image, packages before code (cache), shared package, model,
   non-root user, health check, start command.
2. `docker compose up -d` then `docker compose ps` showing **(healthy)**.
3. Run the smoke test with `--parity`: "the container gives exactly the same 490 prices as my PC".
4. One sentence: "every package is pinned to the training version, and a test fails if they drift."

## 8. Check yourself (likely interview questions)
1. **Why did you use Docker?** So the API, its exact packages, the shared code and the model travel as one unit that
   runs the same on any machine; Kubernetes and Jenkins work with images, not with my PC's setup.
2. **Image vs container?** An image is the frozen package; a container is a running copy of it. One image, many
   containers (Kubernetes runs several).
3. **Why install packages before copying the code?** Docker caches layers; packages change rarely and take ~100 s,
   code changes often and takes seconds. Rebuild with nothing changed: 6.4 s instead of 107 s.
4. **Why pin every package version?** A model must be loaded by the library version that saved it. We pin all 23
   and a test compares them with the training environment; pip had silently picked a newer helper before.
5. **How do you know the container behaves like your PC?** The smoke test compares the container's predictions on
   all 490 combinations with the local model: maximum difference 0.0.
6. **Why run as a non-root user?** Least privilege: a compromised app can't modify the system inside the container.
7. **What does the HEALTHCHECK do, and does it work?** It calls `/health/ready` every 15 s; with no model the
   container was marked unhealthy after 53 s, while a good one is healthy after 15 s.
8. **Why is the image 661 MB?** The scientific libraries (numpy, pandas, scipy, scikit-learn) are 376 MB; our code
   and model are a few hundred KB. Could shrink further with a multi-stage build or a lighter model library, at
   the cost of complexity.
9. **What does `0.0.0.0` mean, and why not `127.0.0.1`?** Listen on every network interface. Inside a container,
   127.0.0.1 is the container itself, so nothing outside could connect.
