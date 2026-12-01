# Phase 2: Setup and data check

> **One-line summary for the video:** "Before building anything I made the project reproducible: one script
> builds the Python environment, one downloads and fingerprints the data, one smoke-tests every tool including
> Docker, and one checks the raw data. That check showed the flight price is a fixed lookup of route, class and
> agency, so a near-perfect R² proves little on its own, and it shaped how I test every model."

---

## 1. Where this sits in the pipeline

```
 [Phase 2: setup + data check] → 3 data understanding → 4 regression + MLflow → 5 Flask API → 6 Docker
   → 7 Kubernetes → 8 Airflow → 9 Jenkins → 10 classification → 11 recommender + Streamlit → 12 notebooks
```
Everything later depends on two things being true: **the tools work** and **the data is what we think it is**.
Phase 2 proves both.

## 2. Files

| File | What it does |
|---|---|
| `requirements.txt` | The shopping list: which packages the Windows environment needs (and why, in comments) |
| `setup/00_create_env.py` | Creates the virtual environment, installs the packages, registers the Jupyter kernel, writes the lock file |
| `setup/requirements-lock.txt` | The receipt: the exact version of all 176 installed packages |
| `setup/01_get_data.py` | Downloads `travel_capstone.zip` from AlmaBetter's Drive link, extracts only the 3 expected CSVs, checks and fingerprints them |
| `setup/01b_warm_up_binaries.py` | Loads all 400 compiled files in the venv once, so Smart App Control's first-time checks happen here, not mid-training (see problem 1) |
| `data/raw/MANIFEST.json` | Where the data came from, sizes and SHA-256 fingerprints of the zip and each CSV |
| `setup/02_verify_env.py` | Smoke test: imports every package, then runs a tiny real job with each tool, Docker included |
| `setup/03_check_data.py` | Data check: basics, joins, dates, what decides a price, hotels, the gender label |
| `setup/results/` | `smoke_test.txt`, `warm_up.json`, `data_check.txt` (full report), `data_facts.json` (key numbers for later phases) |

## 3. Concepts, explained simply

### Why Windows (and Docker), and not WSL
- **In simple words:** we use the simplest place each tool can run. Python work (pandas, scikit-learn, Flask,
  MLflow, Streamlit) runs natively on Windows. Tools that are Linux server software (Airflow, Jenkins,
  Kubernetes) run **inside Docker containers**, which the brief requires anyway.
- **In our project:** Docker Desktop runs a small Linux virtual machine in the background (it uses WSL2 for
  that), but we never work inside Linux ourselves, unlike Mod 2's Hadoop.
- **Remember:** we checked with a real test that MLflow and Streamlit work on Windows (their helper library
  pyarrow loads), so they don't need Docker.

### Virtual environment (venv)
- **In simple words:** a private copy of Python with its own set of packages, used only by this project.
- **Analogy:** a separate toolbox per job. Mod 3's toolbox has LightGBM; Mod 1's has MLflow and Flask.
  Neither job can break the other's tools.
- **In our project:** `C:\Users\dataw\venvs\voyage`, built from Windows' **Python 3.13.12**.
- **Common trap:** putting the venv inside OneDrive. A venv has thousands of small files, and OneDrive would try
  to upload all of them. That's why it lives outside the project folder.
- **Why 3.13 and not the PC's default 3.15:** 3.15 is so new that several packages don't publish ready-made
  Windows builds ("wheels") for it yet.

### requirements.txt vs requirements-lock.txt
- `requirements.txt` is the **shopping list** ("we need mlflow"): short and readable.
- `requirements-lock.txt` is the **receipt** ("we got mlflow 3.18.0 and 175 other packages"). With it, anyone can
  rebuild the identical environment. Later, each Docker image gets its own smaller list.

### Jupyter kernel
- **In simple words:** the engine that runs a notebook's code cells.
- **In our project:** the venv is registered as the kernel `voyage-mod1`, stored **inside the venv** so every
  notebook we execute uses exactly these packages.

### Downloading by script, and file fingerprints (SHA-256)
- The data is downloaded by `01_get_data.py` with `gdown` (the same tool works in Colab), not by hand.
- **SHA-256** turns a file's bytes into a 64-character fingerprint. Change one byte and it changes completely.
  **Analogy:** the tamper seal on a parcel. The manifest stores the fingerprints and later scripts re-check them.
- **Safe unzipping:** the script extracts only the three expected file names and drops any folder path inside
  the zip, so a strange name in a downloaded archive can never write outside `data/raw/`.

### Smoke test
- **In simple words:** switch every machine on once and check it does its basic job, before real work.
- Importing a package only proves it is installed. So each tool does a tiny real job on fake data: train a
  model, log it to MLflow and load it back, answer an HTTP request with Flask, render a Streamlit page, run a
  notebook, run a Docker container.

### Docker engine and `hello-world`
- **Docker Desktop** = the app; the **engine** = the background service that actually runs containers.
- `docker run --rm hello-world` downloads Docker's tiny official test image, runs it, prints a greeting and
  deletes the container (`--rm`). If that works, building and running our own images will work.

### Smart App Control (the Windows security feature we ran into)
- **In simple words:** a Windows 11 guard that only lets a program or DLL run if it is signed by a known
  publisher, or if Microsoft's cloud says the file is known and safe ("reputation").
- **Analogy:** a bouncer who phones head office to check each new face. If the phone line is bad, the guest is
  turned away, even a regular.
- **In our project:** it is ON. Python's compiled add-ons (`.pyd` / `.dll` files) are new faces to it.
- **Remember:** we did **not** switch it off. It protects the whole PC and can't easily be switched back on.
  We made our scripts expect it (warm-up + one retry) instead.

### MLflow's safe model format (skops)
- **In simple words:** saving a model with Python's classic "pickle" format means loading it later can run any
  code hidden inside the file. MLflow 3 now saves scikit-learn models with **skops**, which only rebuilds object
  types it knows are safe, and stops on anything else.
- **In our project:** tree models (random forest, gradient boosting) contain one such type,
  `sklearn.tree._tree.Tree`. MLflow refused to save until we named it as trusted. We trust **exactly that one
  type**, because we build these models ourselves.

## 4. Results

### Environment
- venv `C:\Users\dataw\venvs\voyage`, **Python 3.13.12**, **176 packages**. Main versions: pandas 3.1.1,
  numpy 2.5.5, scikit-learn 1.9.1, MLflow 3.18.0, Flask 3.1.3, Streamlit 1.67.0, pyarrow 26.0.1, pytest 9.2.0.
- Docker Desktop: engine **29.8.2**; its Linux VM has **3.7 GB RAM and 4 CPUs**.
- Smoke test: **10/10 checks pass**, all 19 packages import; one full run takes about **100 s**
  (the MLflow check alone takes about 38 s):

```
✅ scikit-learn: train a price model (pipeline)    test RMSE = 11.8 on fake prices (noise std was 10)
✅ joblib: save + reload the model                 reloaded model gives identical predictions
✅ mlflow: log a run + model, load it back         run logged, model reloaded with identical predictions
✅ flask: answer a JSON prediction request         POST /predict → 200 {'price': 399.79}
✅ streamlit: render a page (AppTest)              title 'Voyage', metric '123'
✅ matplotlib + seaborn: save a chart              PNG written (4,452 bytes)
✅ Jupyter kernel 'voyage-mod1' inside the venv    share\jupyter\kernels\voyage-mod1 → runs this venv's python
✅ notebook: run a tiny notebook on the kernel     cell ran in the venv, pandas 3.1.1
✅ data: 3 CSVs present and match MANIFEST.json    users.csv 0.1 MB, flights.csv 24.6 MB, hotels.csv 2.5 MB
✅ docker: engine running + hello-world container  engine 29.8.2, container ran and printed its greeting
```

### The data (full report: `setup/results/data_check.txt`)

| Fact | Value |
|---|---|
| Download | `travel_capstone.zip`, 3.1 MB → users.csv 51.7 KB, flights.csv 24.6 MB, hotels.csv 2.5 MB |
| users | **1,340** users, 5 companies, ages 21–65; gender male 452 / female 448 / none 440 |
| flights | **271,888** rows = **135,944 round trips** × 2 legs; 9 cities, 70 routes, 3 classes, 3 agencies; 26 Sep 2019 → 24 Jul 2023 |
| hotels | **40,552** bookings (29.8% of trips have one); 9 hotels; stays of 1–4 days |
| Quality | 0 missing values, 0 duplicate rows, every key joins perfectly (all ✅ in sections A–B) |
| How they join | users ─`userCode`→ flights ─`travelCode`→ hotels. Hotel city = trip destination (100%), check-in = outbound date (100%) |
| Cross-check | flights.csv fingerprint `d223ef92841d…` equals the one recorded by the October build: same data |

### Findings that change the plan

| # | Finding (with evidence) | What we'll do, and when |
|---|---|---|
| 1 | **Flight price is a fixed lookup.** All 490 (from, to, class, agency) combinations have exactly one price; only 490 distinct prices in 271,888 rows. Time and distance are fixed per route (70 routes). No dependence on date | A random split will give R² ≈ 1 and prove little. In Phase 4 we compare against simple baselines and also test on route/agency combinations the model has never seen, and we say this plainly in the video |
| 2 | **Direction matters.** A→B and B→A never have the same price (0% of 490 pairs). Price per km rises with class: economic 1.37, premium 1.90, first 2.43 | Keep both `from` and `to` as features; class is the strongest single driver (Phase 4) |
| 3 | **Agencies sell different classes.** FlyingDrops sells only first class; CloudFy and Rainbow sell all three | The API must reject impossible combinations, e.g. FlyingDrops + economic (Phase 5) |
| 4 | **The data is synthetic.** Every outbound flight and hotel check-in is on a **Thursday**; volume falls from 112,571 flight rows in 2020 to 6,367 in 2023 (only 129 in Jul 2023) | Don't claim seasonal or date effects; a time-based split leaves a thin test period, so choose splits carefully (Phase 4) |
| 5 | **Hotels = destinations.** 9 hotels, exactly one per city, one fixed nightly price each, `total = price × days` in 100% of rows | The recommender is really a destination recommender, and must beat "most popular" (Phase 11) |
| 6 | **Gender: only the first name carries signal.** Company (chi-square p = 0.37) and age (ANOVA p = 0.62) say nothing about it. Among male/female users, the first name points to one gender 99.3% of the time, but "none" is spread across all names (best possible 3-class match 80.0%); 384 of 616 first names appear only once | Phase 10: learn from the letters of the first name (to handle unseen names), report honestly that "none" is unpredictable, and discuss the ethics of using names |
| 7 | **Names aren't IDs.** Two full names belong to two different users each, with different genders | Always identify users by `code`, never by name |

## 5. Problems hit (symptom → cause → how found → fix → lesson)

| # | Symptom | Cause | How we found it | Fix | Lesson |
|---|---|---|---|---|---|
| 1 | First smoke test: `sklearn` import "FAILED: DLL load failed … An Application Control policy has blocked this file". Next run: MLflow and the notebook check failed the same way, on **different** files | Smart App Control checks each new compiled file's reputation online. Some of those checks end in a block, at random-looking moments | Windows log *CodeIntegrity → Operational* (event 3077) named each blocked file. Retrying the same import 3 times a minute later: all OK. Over the session **13 different files of 400** were blocked, each exactly once (SciPy, scikit-learn, SQLAlchemy, pyarrow, Pillow, websockets, pywin32), then allowed | `01b_warm_up_binaries.py` loads all 400 files once and retries any that are blocked; the smoke test retries once on this exact error and **says so** in its output | When failures move around between runs, suspect the environment, not the code. Read the system log for the real cause |
| 2 | After a while, a file that had loaded fine was **blocked again** (`_immutabledict_cy`, SQLAlchemy) | The blocks lined up with an internet drop: both happened (13:44:06, 13:44:44) while the network was reconnecting (13:42–13:45). Without a working connection the online check can't finish | Compared block times in the CodeIntegrity log with network events in the NetworkProfile log | Same retry logic. The next warm-up redid the online checks (127 s instead of 1 s) and the smoke test passed 10/10 | "It worked once" doesn't mean "it will always work". Build retries for flaky outside services and record when they were needed |
| 3 | The warm-up script crashed with "PyThreadState_Get … GIL is released", then returned empty output | Loading pywin32's DLLs directly (not via import) breaks Python's normal shutdown; debugpy's helper DLL prints its own message into the output | Logged each file to a file as it loaded: all 400 finished, the crash came after | The child process prints a tagged `RESULT` line and exits immediately (`os._exit`) | Separate the job (loading files) from its noise (shutdown, stray prints) |
| 4 | MLflow test: "The saved sklearn model references untrusted types … `sklearn.tree._tree.Tree`" | MLflow 3.18 saves scikit-learn models with skops, which refuses types it can't verify. Tree data could crash Python if a file were tampered with | Read MLflow's full message, which explains the risk and the option | Pass `skops_trusted_types=["sklearn.tree._tree.Tree"]`: trust exactly one type, for models we build ourselves | Don't switch a safety check off; trust the minimum you need, and know why |
| 5 | Exploring the data: `TypeError: Cannot perform reduction 'mean' with string dtype` | pandas 3 stores text in its own `string` type, not `object`, so the old `dtype == object` test misses it | The traceback pointed at the type test | Use `pd.api.types.is_numeric_dtype(...)` | Library upgrades change defaults; test types with the library's own helpers |

## 6. How to run it

From the repo folder in PowerShell:

```powershell
py -3.13 setup/00_create_env.py
```
```powershell
& "$HOME\venvs\voyage\Scripts\python.exe" -I setup/01_get_data.py
```
```powershell
& "$HOME\venvs\voyage\Scripts\python.exe" -I setup/01b_warm_up_binaries.py
```
```powershell
& "$HOME\venvs\voyage\Scripts\python.exe" -I setup/02_verify_env.py
```
```powershell
& "$HOME\venvs\voyage\Scripts\python.exe" -I setup/03_check_data.py
```
Docker Desktop must be running for the last smoke-test check. Always run tools as `python -m <tool>`
(e.g. `python -m jupyterlab`): Smart App Control blocks the small launcher `.exe` files pip creates (Mod 3 lesson).

## 7. What to show in the video
AlmaBetter's documentation guidance says to skip installation steps, so keep setup to one sentence. The **data
check** is worth about 40 seconds in the *Data understanding* section:
1. How the tables join: "One trip is two flight rows, out and back, plus at most one hotel row, and the hotel is
   always in the destination city."
2. The price trap: "Every route, class and agency combination has exactly one price. So a near-perfect score is
   expected, and I tested the model on combinations it had never seen."
3. The gender label: "Company and age carry no signal; only the first name does, and the 'none' group can't be
   predicted from anything."

## 8. Check yourself (likely interview questions)
1. **Why a virtual environment?** To give this project its own packages and versions, so it can't break (or be
   broken by) another project, and so the setup can be rebuilt exactly from the lock file.
2. **Why Windows plus Docker, and not WSL?** The Python tools all run natively on Windows. Airflow, Jenkins and
   Kubernetes are Linux server software, and the brief already requires Docker, so they run in containers.
   Adding WSL as a separate layer would only add something else to break.
3. **What is a SHA-256 fingerprint and why store it?** A short code computed from a file's bytes; one changed
   byte changes it completely. It proves later that we're working on exactly the file we downloaded.
4. **What does a smoke test prove that an import doesn't?** That each tool actually does its job: a model trains
   and reloads identically, MLflow logs and returns a model, Flask answers a request, a container runs.
5. **Why is a high R² on this flight data not impressive by itself?** Every route/class/agency combination has
   one fixed price, so any flexible model can memorise them. The real tests are beating simple baselines and
   predicting combinations it hasn't seen.
6. **Why didn't you turn off Smart App Control?** It protects the whole computer and can't easily be turned back
   on. The blocks were temporary, so a warm-up and one retry, both reported openly, were the safer fix.
7. **What is skops, and why did you trust one type?** A safer model format than pickle that only rebuilds known
   types. Tree models need `sklearn.tree._tree.Tree`; we build the models ourselves, so we trust exactly that
   one type and nothing more.
8. **Why can't you predict the 'none' gender label?** Its users have the same companies, ages and first names as
   everyone else (chi-square p = 0.37, ANOVA p = 0.62), so there is no signal to learn from.
