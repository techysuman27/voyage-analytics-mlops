# Phase 3: Data understanding (users, flights, hotels)

> **One-line summary for the video:** "Before modelling I mapped how the three datasets connect: one trip is two
> flight rows plus at most one hotel, joined on travelCode and userCode. I wrote the loading and validation rules
> once, in a shared package that the API, Airflow and the tests all use. The data showed that flight price is a
> fixed lookup of route, class and agency, and that only the first name says anything about the gender label."

---

## 1. Where this sits in the pipeline

```
 2 setup → [3 data understanding] → 4 regression + MLflow → 5 Flask API → 6 Docker → 7 Kubernetes
   → 8 Airflow → 9 Jenkins → 10 classification → 11 recommender + Streamlit → 12 notebooks
```
This phase builds the **foundation code** every later phase imports (`src/voyage/data.py`), and the **facts** that
decide how each model is built and tested. It also gives the material for the video's *Data Understanding & Use
Case Mapping* section.

## 2. Files

| File | What it does |
|---|---|
| `src/voyage/data.py` | The shared data module: `load_all()` (typed loading, explicit date format), `validate()` (the data contract), `build_trips()` (one row per trip) |
| `src/voyage/__init__.py` | Makes `voyage` a Python package |
| `pyproject.toml` | Declares the package (so it can be installed) and tells pytest where the code and tests are |
| `tests/test_data.py` | 14 tests: the contract accepts good data and **catches** each kind of broken data; trips join correctly; dates parse month-first; the real data passes |
| `build/nbtools.py` | Notebook helpers (same pattern as Mod 3): Colab-aware setup cell, chart style, build + execute |
| `01_data_understanding/build_notebook.py` | Generates the notebook (template sections 1–4) |
| `01_data_understanding/01_data_understanding.ipynb` | The executed notebook: 81 cells, 14 charts, 0 errors |
| `01_data_understanding/results/phase3_summary.json` | The key numbers, for docs and later phases |
| `docs/images/p3_c01…c14_*.png` | The 14 charts |

## 3. Concepts, explained simply

### A shared package (`src/voyage`)
- **In simple words:** code written once and imported everywhere, instead of copied into each notebook and script.
- **Analogy:** a company's single price list. If every shop kept its own copy, prices would drift apart.
- **In our project:** the notebook, the training script (Phase 4), the Flask API (Phase 5), the Airflow DAG
  (Phase 8) and the Jenkins tests (Phase 9) all call `voyage.data`. Change a rule once, and it changes everywhere.
- **Why the `src/` folder:** it keeps the package separate from scripts and notebooks; `pyproject.toml` tells
  Python and pytest where to find it.

### A data contract (`validate()`)
- **In simple words:** a written list of what the data must look like: column names and types, allowed values,
  positive prices, keys that join. The function returns every broken rule (empty list = all good).
- **Analogy:** the delivery checklist at a warehouse door: wrong items are refused before they reach the shelves.
- **In our project:** in Phase 8, Airflow runs `validate()` as the first step of every retraining. A broken or
  changed file stops the pipeline instead of quietly producing a bad model.
- **Remember:** a test that never fails proves nothing. So `tests/test_data.py` deliberately breaks the data in
  9 different ways and checks that `validate()` reports each one.

### Automated tests (pytest)
- **In simple words:** small programs that check the code still does what it should. `pytest` finds every
  `test_*` function and runs it.
- **In our project:** 14 tests in 2 s. Jenkins (Phase 9) runs them on every code change. The real-data tests
  are skipped automatically where the data isn't downloaded.

### The trip table (`build_trips()`)
- **In simple words:** one row per trip: outbound leg, return leg and hotel (if any), side by side.
- **Why it matters:** every trip has two flight rows, so joining hotels to flights row by row would count every
  hotel twice. Building trips first avoids that trap.

### Data leakage by memorisation, and leave-one-out
- **In simple words:** if you score a method on the same people it learned from, it can "predict" by remembering
  them. That looks accurate but tells you nothing about new people.
- **Analogy:** a student who memorised last year's answer sheet. Perfect on last year's paper, lost on a new one.
- **In our project (Chart 13):** guessing gender from the full name looks 99.9% right on known users, but it's pure
  memory: on users it hasn't seen, it scores 33.7%, the same as always guessing the most common label.
  **Leave-one-out** = predict each user from everyone *except* that user. That is the honest number.

### U-B-M charts (AlmaBetter template rule)
Univariate (one variable), then Bivariate (two), then Multivariate (several). Each chart answers: why this chart,
what insight, what business impact.

## 4. Results

### How the data connects
```
 users.code ──userCode──▶ flights (2 rows per trip: out + back) ──travelCode──▶ hotels (0 or 1 per trip)
```

| Fact | Value |
|---|---|
| Data contract | **0 problems** (types, values, keys, `total = price × days`) |
| Trips | **135,944**, of which **40,552 (29.8%)** include a hotel |
| Hotel vs trip | hotel city = destination, check-in = outbound date, nights = nights away: **100%** each |
| Cities | 9 destinations but only **7 origins**: Rio de Janeiro and Salvador never start a trip, so the route Rio ↔ Salvador doesn't exist (70 of 72 directed routes) |
| Tests | **14 passed** in about 2 s |
| Notebook | 81 cells, 14 charts, 0 errors, runs top to bottom in about 27 s |

### Use-case mapping (video section 3)
| Use case | Main table | Target | Inputs that matter |
|---|---|---|---|
| Flight price (regression) | flights | `price` | from, to, flightType, agency, distance |
| Gender (classification) | users | `gender` | first name only |
| Hotel recommendation | trips + hotels + users | where the user goes next | past trips, home city |

### Findings that shape the next phases

| # | Finding (with evidence) | What we'll do |
|---|---|---|
| 1 | **Price is a fixed lookup.** 490 (from, to, class, agency) combinations, each with exactly **one** price | Phase 4: compare with baselines and test on **unseen combinations**; never present R² ≈ 1 as an achievement by itself |
| 2 | **Class sets price per km** (1.37 / 1.90 / 2.43), agency barely matters (1.36 vs 1.37) | Class is the main driver; agency stays as a feature but adds little |
| 3 | **Direction matters**: A→B and B→A differ by a median **16.6%** (max 84.7%); 0 of 490 pairs are equal | `from` and `to` are separate features |
| 4 | **Distance and time are the same information** (correlation 1.00) | Keep one of them (distance) |
| 5 | **Impossible requests exist**: FlyingDrops sells only first class; no Rio ↔ Salvador route | Phase 5: the API validates input and refuses these with a clear error |
| 6 | **The data is synthetic**: every outbound flight on a Thursday; stays evenly 1–4 nights; volume falls from 11,762 legs (Oct 2019) to 129 (Jul 2023) | No seasonality claims; prices don't depend on date |
| 7 | **Hotel price doesn't drive bookings**: booking rate 29.4–30.3% in every city, nightly price 60–313 | The recommender predicts destinations; it must beat popularity |
| 8 | **Only the first name relates to the gender label**: honest leave-one-out 47.4% vs 33.7% baseline; company 36.3% (chi-square p = 0.37), age 33.9% (ANOVA p = 0.62) | Phase 10: learn from the letters of first names (384 of 616 appear only once); expect modest accuracy; "none" is unpredictable; discuss ethics |

## 5. Problems hit (symptom → cause → how found → fix → lesson)

| # | Symptom | Cause | How we found it | Fix | Lesson |
|---|---|---|---|---|---|
| 1 | `validate()` reported "flights.date: type datetime64[us] != expected datetime64[ns]" on perfectly good data | pandas 3 stores dates at microsecond precision by default (pandas 2 used nanoseconds) | Printed the loaded types | The contract checks "is it a date?" (`is_datetime64_any_dtype`), not the exact precision | Check the meaning (a date), not an implementation detail that changes between versions |
| 2 | The first gender analysis said "first name matches 80%, company + age 52.7%" | It counted each user in their own group: memorisation, not prediction | Full name scored 99.9% although names are almost all unique: a red flag | Leave-one-out: first name 47.4%, company + age 32.7% | Treat a too-good number as a bug until explained |
| 3 | Chart 1 (three overlaid price outlines) was unreadable | Only 490 distinct prices, so the histogram is spiky and the outlines tangle | Looked at the saved PNG | Three small panels on a shared axis | Look at every chart before calling it done |
| 4 | Labels overlapped in Charts 2, 6, 9, 11 and 13 | Default legend and label positions | Looked at each PNG | Legends outside the plot; hand-placed labels in Chart 9 | Same lesson |
| 5 | My first explanation of the 2 missing routes was vague | Hadn't checked which routes they were | Listed all 72 city pairs against the data | They are Rio de Janeiro ↔ Salvador (neither city is ever an origin) | Verify the specifics before writing the sentence |

## 6. How to run it

From the repo folder in PowerShell:

```powershell
& "$HOME\venvs\voyage\Scripts\python.exe" 01_data_understanding/build_notebook.py
```
```powershell
& "$HOME\venvs\voyage\Scripts\python.exe" -m pytest -q
```
To open the notebook interactively: `& "$HOME\venvs\voyage\Scripts\python.exe" -m jupyterlab` (kernel
"Python 3.13 (voyage Mod 1)").

## 7. What to show in the video (section 3, *Data Understanding & Use Case Mapping*, about 2 min)
1. The join diagram (section 3.2 of the notebook): "users connect to flights by userCode, flights to hotels by
   travelCode; one trip is two flight rows plus at most one hotel."
2. The use-case table (section 3.4): which table feeds which model.
3. Chart 2 or 3, then the lookup fact: "490 combinations, each with exactly one price. So I judge the model on
   combinations it hasn't seen, not on R²."
4. Chart 13: "Memorising looks 99.9% accurate; on unseen users only the first name beats guessing."
5. One sentence on `validate()`: "the same check runs in Airflow before every retraining."

## 8. Check yourself (likely interview questions)
1. **How do the three datasets connect?** users.code = flights.userCode = hotels.userCode; flights and hotels share
   travelCode. A trip is two flight rows (out and back) and zero or one hotel row.
2. **Why build a trip table before joining hotels?** Each trip has two flight rows, so a row-by-row join would
   count every hotel twice.
3. **Why put loading and validation in a package instead of the notebook?** So the notebook, training, API, Airflow
   and tests use exactly the same rules; nothing can drift.
4. **What does the data contract check, and who uses it?** Columns and types, allowed values, positive prices,
   `total = price × days`, and every key join. Airflow runs it before each retraining; Jenkins runs its tests on
   every change.
5. **How do you know `validate()` works?** The tests break the data on purpose (unknown class, negative price,
   unknown user, wrong total, duplicate id, three-leg trip, missing column) and check each problem is reported.
6. **Why is a near-perfect R² not impressive on this data?** Each of the 490 route/class/agency combinations has
   one fixed price; any flexible model can memorise them. Unseen combinations are the real test.
7. **Why can't company or age predict the gender label?** Their distributions are the same for every label
   (chi-square p = 0.37, ANOVA p = 0.62), and on unseen users they score at the guessing level.
8. **What is leave-one-out, and why did you use it?** Predict each user from all the other users. It stops a method
   from "predicting" someone by remembering them, which had inflated the first estimates (80% → 47.4%).
9. **Is the data real?** No: every trip starts on a Thursday, stays are evenly 1–4 nights, volume falls smoothly.
   So we describe this dataset honestly and don't claim real-world pricing or seasonality.
