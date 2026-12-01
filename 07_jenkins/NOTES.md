# Phase 9: CI/CD pipeline with Jenkins

> **One-line summary for the video:** "Every commit to main starts a Jenkins pipeline on its own: it runs the 60
> tests in a clean container, builds the API image tagged with the commit, smoke-tests that image, rolls it out
> on Kubernetes and checks it through the Service, rolling back automatically if anything fails. I proved the
> safety net: a commit that loosened the model quality gate was stopped by a unit test, and production kept
> serving the previous version. With a warm cache, commit to verified deployment takes 73 seconds."

---

## 1. Where this sits in the pipeline

```
 git commit ──▶ Jenkins (polls every 2 min) ──▶ Unit tests ──▶ Build image voyage-api:git-<sha> ──▶ Smoke test image
                                                     │ fail = stop                                     │ fail = stop
                                                     ▼                                                  ▼
                                            nothing deployed                          Deploy to Kubernetes (rolling)
                                                                                                │ fail = rollout undo
                                                                                       Verify deployment (via Service)
```
Phases 4–8 built a model, an API, an image, a cluster and a retraining pipeline. **CI/CD** connects them: from now
on a change reaches production only through this pipeline, the same way every time. It also closes the loop with
Airflow (Phase 8): the champion v3 that Airflow exported was committed, and Jenkins built and deployed it.
Brief objective covered: **6 (CI/CD pipeline with Jenkins)**.

## 2. Files

| File | What it does |
|---|---|
| `Jenkinsfile` (repo root) | **The pipeline**: 6 stages, parameters, automatic rollback |
| `07_jenkins/Dockerfile` | Jenkins LTS (Java 21) + docker CLI + **buildx** + kubectl + plugins |
| `07_jenkins/casc.yaml` | Jenkins **configuration as code**: admin login, 1 executor, the job itself (Job DSL), poll every 2 min |
| `07_jenkins/compose.yml` | Runs Jenkins on `localhost:8082`; mounts the Docker socket, the repo (read-only) and the kubeconfig |
| `07_jenkins/prepare_secrets.ps1` | Creates the two local secrets: admin password (`.env`) and a container-ready kubeconfig |
| `07_jenkins/Dockerfile.ci` + `requirements-ci.lock` | The clean test image: the API's exact packages + pytest |
| `07_jenkins/watch_build.py` | Waits for a build, prints stage times, saves the log |
| `07_jenkins/results/build_2…7.txt` | Stage table + full console log of every build |
| `tests/test_jenkins_config.py` | 5 tests: stage order, rollback present, commit tags, secrets never committed, BuildKit |

## 3. Concepts, explained simply

### CI and CD
- **Continuous Integration (CI):** every change is automatically tested (and built) as soon as it is committed, so
  problems show up minutes after they are made, not weeks later.
- **Continuous Delivery/Deployment (CD):** a change that passes is automatically packaged and released.
- **Analogy:** an airport security line. Every bag (commit) goes through the same scanner (tests), then boarding
  (build), then a final check at the gate (smoke test). A bag that fails never reaches the plane (production).

### Jenkins, the Jenkinsfile and "pipeline as code"
- **Jenkins** = an automation server that runs jobs. **Jenkinsfile** = the pipeline written as code *in the repo*:
  reviewed, versioned and changed like any other code (build #1 failed with "Jenkinsfile not found" until it was
  committed: the pipeline is part of the project).
- **Configuration as code (JCasC + Job DSL):** Jenkins itself (login, executors, the job) is defined in
  `casc.yaml`. A fresh Jenkins comes up fully configured; nothing depends on clicks someone made once.

### Triggers: polling the repository
- Jenkins checks the git repository every 2 minutes (`H/2 * * * *`); a new commit on `main` starts a build
  ("Started by an SCM change"). With GitHub you'd use a webhook instead (instant).

### The stages, and why this order
| Stage | Why it's there |
|---|---|
| Checkout | the exact commit; its short id names the image (`git-c741667`), so every deployment traces back to a commit |
| Unit tests | 60 tests in a **clean** Python 3.13 container: no "works on Jenkins' machine" accidents |
| Build image | the same Dockerfile as Phase 6 |
| Smoke test image | start the *new* image and run the 10-check smoke test **before** it can reach users |
| Deploy to Kubernetes | rolling update (Phase 7), wait for it to finish; **if it fails: `kubectl rollout undo`** |
| Verify deployment | smoke test through the Service; if it fails: roll back |

### How Jenkins (a container) builds images and deploys
- **Docker socket:** Jenkins' container is given the PC's Docker engine (`/var/run/docker.sock`). Its `docker build`
  and `docker run` create *sibling* containers on the PC. **Powerful:** whoever controls Jenkins controls Docker
  on this machine, so Jenkins is only reachable from this PC and needs a login. In a company, builds run on
  separate, disposable agents.
- **kubeconfig:** a copy of this PC's Kubernetes credentials, rewritten to reach the cluster from inside a container
  (`host.docker.internal:6443`) while still checking the certificate's real name. Git-ignored.

### Secrets
- The admin password and the kubeconfig are generated locally (`prepare_secrets.ps1`), live only in git-ignored
  files, and reach Jenkins as environment variables / a read-only mount. `casc.yaml` holds a **placeholder**
  (`${JENKINS_ADMIN_PASSWORD}`), never the value. Anonymous access is refused (HTTP 403).

### BuildKit vs the legacy builder (a lesson from this phase)
- Docker has two image builders. **BuildKit** (modern, via the `buildx` plugin) caches efficiently and honours
  per-Dockerfile ignore files. Without `buildx`, Docker silently falls back to the **legacy builder**. Jenkins' first
  builds did, and lost their cache every time (see problems 4–5).

## 4. Results

### The builds
| Build | Trigger | Commit | Result | What it shows |
|---|---|---|---|---|
| #1 | poll | 1ea661a (Phase 8) | ❌ in 12 s | "Jenkinsfile not found": the pipeline must be in git |
| #2 | poll | c741667 (Jenkinsfile) | ✅ 427 s | first full run: **deployed champion v3** (`git-c741667`) |
| #3 | poll | db9a85a ("loosen the quality gate") | ❌ at Unit tests | `test_quality_gate_rules` failed; build, smoke, deploy **skipped**; production kept `git-c741667` |
| #4 | poll | da8f45d (revert) | ✅ | deployed `git-da8f45d` (stage time inflated: the PC slept 1 h 52 min mid-build) |
| #5 | by hand | da8f45d | ✅ 223 s | API image cached (3 s) but the test image wasn't (problem 4) |
| #6 | poll | 6c53053 (buildx fix) | ✅ 429 s | first BuildKit build: fills the cache |
| #7 | by hand | 6c53053 | ✅ **73 s** | **warm cache: commit → verified deployment in 73 s** |

### Warm-cache stage times (build #7)
| Checkout | Unit tests (incl. building the test image) | Build image | Smoke test | Deploy | Verify |
|---|---|---|---|---|---|
| 1.5 s | 28.6 s (pytest itself: ~7 s) | 3.6 s | 21.9 s | 4.7 s | 6.4 s |

### The safety net, in numbers
- Build #3: **60 tests, 1 failed** (the gate rule "≤ 5% worse than the champion"), **4 later stages skipped**,
  Kubernetes still on `git-c741667`, model v3, serving normally.
- Every deploy ends with the 10-check smoke test through the Service (incl. 3 known prices within 3–5%).

### Other facts
- Jenkins up in 48 s, ~500–700 MB RAM (limit 1.2 GB); image 1.03 GB (Jenkins + Java + tools).
- Test suite in CI: 60 tests, 0 failed, 4 skipped (the 4 need the raw CSVs, which are not in git, by design).
- Locally: **65 tests pass** (5 new CI/CD tests).
- Kubernetes rollout history: revisions labelled "Jenkins build 2 / 5 / 7".

## 5. Problems hit (symptom → cause → how found → fix → lesson)

| # | Symptom | Cause | How we found it | Fix | Lesson |
|---|---|---|---|---|---|
| 1 | `Conflict: container name "/voyage-jenkins" already in use` | A stopped container from the October build had that name | Docker's error | Named ours `voyage-ci-jenkins` (old build left untouched, as agreed) | Check for leftovers before naming things |
| 2 | Build #1: "Jenkinsfile not found" | Jenkins polled the repo before the Jenkinsfile was committed | Console log | Commit the pipeline: build #2 started by itself | CI only knows what is in git |
| 3 | My `git revert` didn't run (`-q` isn't a revert option), so the next commit sat on top of the risky change | Typo-level mistake | Checked the file after committing: still `0.50` | `git revert --no-edit db9a85a`; confirmed `0.05` | Verify the state, not the command |
| 4 | Test stage ~3 min although pytest takes ~7 s; "0 CACHED" | Jenkins had no `buildx`, so Docker used the **legacy builder**, which keeps its cache as intermediate images; they carried our `voyage.ci` label, and the clean-up step (`prune` by label) deleted them | Compared stage time with pytest's own time; rebuilt the image by hand from Jenkins' workspace: `unknown flag: --progress` revealed the legacy builder | Installed `docker-buildx-plugin`; one moving tag `voyage-ci:latest` | Measure the parts of a slow step; check which tool actually runs |
| 5 | (Same root cause) Jenkins' API-image builds ignored `Dockerfile.api.dockerignore` | The legacy builder only reads a root `.dockerignore` | Same investigation | Fixed by BuildKit | Same tool, different behaviour: pin it down |
| 6 | Build #4 "Unit tests: 7,063 s" | The PC went to **sleep** from 07:23 to 09:15 (Windows power log events 42/107) | Largest gap between log timestamps (6,882 s at 01:52:57 UTC) matched the sleep | None needed; pytest itself took 130 s | Explain an outlier before believing it |
| 7 | Jenkins' API timed out, pods restarted, probes failed | Memory pressure (0.43 GB free in Windows) plus the sleep/wake | `docker stats`, pod restart counts, `kubectl get events` | Longer client timeouts; close other apps when running CI + Kubernetes on 7.7 GB | Probes and timeouts are tuned for a healthy host |
| 8 | Logged-in API call printed nothing | The password read from `.env` ended with a Windows line break | Printed the password *length* (not the value) | Strip `\r\n` | Never print secrets to debug them |

## 6. How to run it

Kubernetes on, our API deployed (Phase 7). From the repo folder:

```powershell
powershell -ExecutionPolicy Bypass -File 07_jenkins\prepare_secrets.ps1
```
```powershell
docker compose -f 07_jenkins/compose.yml up -d --build
```
Open http://localhost:8082, user `admin`, password in `07_jenkins\.env`. Then just commit:

```powershell
git commit -am "your change"
```
Within 2 minutes Jenkins starts a build. To follow one from the terminal:

```powershell
& "$HOME\venvs\voyage\Scripts\python.exe" -I 07_jenkins\watch_build.py
```
Stop Jenkins: `docker compose -f 07_jenkins/compose.yml down` (jobs and history are kept in a volume).

## 7. What to show in the video (section 5, *MLOps Pipeline & Deployment*)
1. The Jenkinsfile's six stages (scroll once), then Jenkins' stage view for build #2 (all green).
2. Build #3, red at "Unit tests", with the later stages greyed out; then `kubectl get deploy` showing the old
   image still serving: "a bad change can't reach production."
3. Build #7: "73 seconds from commit to a verified deployment."
4. One sentence on how it connects: "Airflow retrains and exports the champion; a commit hands it to Jenkins,
   which tests, builds and deploys it to Kubernetes."

## 8. Check yourself (likely interview questions)
1. **What is CI/CD and why use it?** Every change is automatically tested, built, checked and released the same
   way. Problems surface in minutes, releases are repeatable, and a failing change can't reach production.
2. **What does your pipeline do, stage by stage?** Checkout → unit tests in a clean container → build the image
   tagged with the commit → smoke-test that image → rolling deploy on Kubernetes → smoke test via the Service;
   rollback on failure.
3. **How do you know it protects production?** Build #3 changed the quality-gate tolerance; a unit test failed,
   build/deploy stages were skipped, and Kubernetes kept serving the previous image.
4. **Why tag images with the git commit and not `latest`?** You always know exactly which code is running, and
   rollback means returning to a known tag. `latest` changes meaning over time.
5. **Why smoke-test the image before deploying, if you already ran unit tests?** Unit tests check the code; the smoke
   test checks the *packaged* service: dependencies, start-up, model loading, real HTTP.
6. **How does Jenkins run Docker and kubectl from inside a container?** The PC's Docker socket is mounted (sibling
   containers) and a kubeconfig gives cluster access. The socket is root-level power, hence local-only access
   with a login; in companies, builds run on separate disposable agents.
7. **How are secrets handled?** Generated locally, git-ignored, passed in as environment variables / read-only
   mounts; config files hold placeholders only.
8. **What made builds slow at first, and how did you fix it?** Without `buildx` Docker used the legacy builder, whose
   cache our clean-up step deleted. With BuildKit a commit-to-deploy run dropped from ~7 min to 73 s.
9. **How would this look with GitHub?** A webhook instead of polling, the image pushed to a registry (Docker Hub, GHCR)
   instead of the local image store, credentials in Jenkins' credential store, and the Kubernetes cluster
   pulling from the registry.
