# Phase 13: Documentation and the screenshots document

> **One-line summary for the video:** "The repository explains itself: a README with the architecture diagram, a
> table that maps each of the nine brief objectives to its folder and its evidence, the results, the problems I hit
> and how to run everything. For the submission I captured every MLOps stage while it was running (MLflow,
> the API, Docker, Kubernetes, Airflow, Jenkins and the app) and put them in one document, stage by stage."

---

## 1. Where this sits

```
 running system ──capture.py (Edge headless)──────▶ docs/screenshots/*.png ──build_doc.js──▶ Voyage_Analytics_MLOps_Screenshots.docx
                ──terminal_shots.py (real commands)─┘                                          (→ Google Doc, Phase 14)
 all parts' NOTES.md + results ───────────────────▶ README.md · docs/reflective_summary.md · docs/images/architecture.svg
```
The brief asks for "a Google Doc with screenshots of each MLOps stage, without installation steps". The Word file
converts to a Google Doc when uploaded to Drive (Phase 14).

## 2. Files

| File | What it is |
|---|---|
| `README.md` | Project front page: problem, architecture, objectives → evidence, stack, structure, results, challenges, how to run, learnings, data credit |
| `docs/images/architecture.svg` | The system diagram (hand-written SVG, three bands: data and experiments, automation, serving) |
| `docs/reflective_summary.md` | What I built, challenges and solutions, learning outcomes, how to extend it |
| `docs/submission/capture.py` | Screenshots of web pages: drives Edge headless over the DevTools protocol (window size, wait, click, capture) |
| `docs/submission/terminal_shots.py` | Runs real commands (curl, docker, kubectl) and renders command + exact output as a terminal image |
| `docs/submission/build_doc.js` | Builds the landscape Word document (docx library): cover, 10 stages, captions |
| `docs/submission/Voyage_Analytics_MLOps_Screenshots.docx` | The document: 24 pages, 24 images |
| `docs/screenshots/` | 22 screenshots + the diagram as PNG |

## 3. Concepts, explained simply

### Headless browser and the DevTools protocol
- **Headless** = a real browser (Edge) running without a window. Its **DevTools protocol** is the same channel
  the F12 developer tools use: a program can tell it "make the window 1600 × 900", "open this page", "run this
  JavaScript" (e.g. click a button), "give me a screenshot".
- Why not take screenshots by hand? Same size every time, repeatable (re-run after a change), and it can wait for
  JavaScript-heavy pages (MLflow, Airflow, Streamlit) to finish drawing.
- **In our project:** `capture.py` talks to Edge through a websocket (tornado, already installed with Jupyter).
  For Jenkins, which shows nothing to anonymous visitors, it sends the local admin login as an HTTP header, read from
  the git-ignored `07_jenkins/.env` (the same way `watch_build.py` reads build results) and only to 127.0.0.1.

### "Screenshots" of command-line tools
- Docker, kubectl and API calls have no web page. `terminal_shots.py` runs the real command and draws the command
  and its exact output as an image. JSON answers are indented for readability, and the panel says so.

### Why the document is landscape
- The screenshots are wide (1,600–2,000 px). On a landscape page they appear about 40% larger than on a portrait one,
  so the text inside them stays readable.

## 4. Results

| Item | Result |
|---|---|
| README | Objectives table (9 rows), 4 charts, 10-row challenges table, run commands checked against the setup notes |
| Diagram | Rendered and checked; one fix (endpoint descriptions given their own column) |
| Screenshots | 22 + diagram: MLflow 4, API 5, Docker 1, Kubernetes 2 (+ the autoscaling chart), Airflow 3, Jenkins 3, app 3, logs 1 |
| Document | 24 landscape pages, 24 images, 1.8 MB; every page rendered and looked at (contact sheets) |
| Live state shown | API 1.3.0 (price v3, gender v2, recommender v2) deployed by **Jenkins build #13** = the Phase 12 commit `102cf13`; Kubernetes revisions 8–13 named after Jenkins builds |

What the screenshots prove, stage by stage:
- **MLflow:** 8 candidates compared (log-linear route best, RMSE 41.1); champion v3 run with its test metrics and tags;
  registry with three champions; v4 rejected by the gate.
- **API:** readiness with all model versions; a price; two 422 refusals; gender label with confidence; hotel suggestions.
- **Kubernetes:** 2/2 pods, LoadBalancer :8080, HPA 2–5 at 60% CPU, ~130 MB per pod, rollout history.
- **Airflow:** grid of runs (skip path, retrain paths), the promoted run and the rejected run as graphs.
- **Jenkins:** stage view #5–#13 all green; build list with commits and images; build #3 stopped by the gate test.
- **App:** trip plan with three hotels and totals; models tab; insights with the honest 39.6% vs 37.5%.

## 5. Problems hit (symptom → cause → how found → fix → lesson)

| # | Symptom | Cause | How we found it | Fix | Lesson |
|---|---|---|---|---|---|
| 1 | MLflow screenshot showed an "Assistant" panel and an empty page | MLflow 3.18 opens its GenAI view and assistant on a fresh browser; the page needed more time | Looked at the PNG, then inspected the page in the browser pane | A prep step closes the panel and selects "Model training"; longer waits | New tool versions change their default screens |
| 2 | Registered Models page covered by a pop-up | "New registry UI" announcement | Looked at the PNG | A step clicks the dialog's close button (after fixing a JavaScript string broken across lines) | Check that every scripted step reports success |
| 3 | The runs list hid all metrics | Parent runs only; 57 metric columns hidden | Looked at the PNG | Used MLflow's compare page for the 8 candidates, sections collapsed | Choose the page that shows the evidence |
| 4 | Jenkins job page captured while "loading" | Its build list loads by JavaScript after the page | Looked at the PNG | 20–25 s wait; the stage view is on "Full Stage View" | Wait for the content, not for the page |
| 5 | One capture crashed ("JSON object must be str… not NoneType") | Edge's DevTools connection dropped: only ~0.5 GB RAM free | The traceback + free-memory check | Retried; stopped Jenkins before starting Airflow | Memory is the limit on this PC |
| 6 | Airflow graph captured before the page loaded, then the minimap hid a task badge | Airflow had just started; ReactFlow's minimap sits over the graph | Looked at the PNGs | Waited for the scheduler and DAG processor to be healthy (+30 s); hid the minimap | Re-check after every change |
| 7 | API logs panel: lines wrapped, and only slow requests shown | PowerShell wraps `Select-String` output; the only POSTs were the app's first requests under memory pressure | Looked at the PNG | Raw lines (`ForEach-Object Line`), a realistic mix of requests from the smoke test; the slow ones are kept and explained in the caption | Show the truth, explained, not a cleaner picture |
| 8 | Headings alone on a page; the compare screenshot unreadable | First images too tall to fit under the heading; a tall image shrinks in width too | Rendered the .docx to PDF (Word) and looked at every page | The first image of each section capped; compare page recaptured shorter and moved off the heading page | Look at the document as the reader will |

## 6. How to run it

Services running (MLflow, Kubernetes API; Jenkins, Airflow or the app for their groups), from the repository folder:

```powershell
& "$HOME\venvs\voyage\Scripts\python.exe" -I docs\submission\capture.py mlflow
```
```powershell
& "$HOME\venvs\voyage\Scripts\python.exe" -I docs\submission\terminal_shots.py
```
```powershell
Set-Location docs\submission; npm install docx@9; node build_doc.js
```
Groups for `capture.py`: `mlflow`, `airflow`, `jenkins`, `streamlit`. Single page: `--url … --out name.png --size 1600x900 --wait 10`.

## 7. What to show in the video
- The README's objectives table and the architecture diagram (section 2 of the video: the system in one picture).
- If a service can't be shown live, the matching page of the screenshots document is the backup.

## 8. Check yourself
1. **How did you capture the screenshots?** A script drives a headless Edge over the DevTools protocol for web UIs, and
   another runs real commands and renders their exact output; nothing is edited afterwards.
2. **Why automate screenshots?** Same size, repeatable after changes, waits for JavaScript pages; and the scripts are
   evidence of how each image was made.
3. **How do you know the screenshots show the current system?** They were taken from the live services: the API says
   price v3 / gender v2 / recommender v2, and Kubernetes shows Jenkins build #13 of commit 102cf13 deployed.
4. **Why is the Jenkins password not in the repository?** It lives in a git-ignored `.env` generated locally; the capture
   script reads it and sends it only to 127.0.0.1.
