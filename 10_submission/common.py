"""
Shared pieces of the three submission notebooks (Phase 12), written once.

Each notebook follows AlmaBetter's ML Submission Template (10_submission/AlmaBetter_ML_Submission_Template.ipynb)
heading by heading. The builders (build_01_regression.py, build_02_classification.py,
build_03_recommendation.py) call these helpers, then execute the notebook top to bottom.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "build"))
from nbtools import REPO_URL, Notebook  # noqa: E402

GUIDELINES = r"""
1.   Well-structured, formatted, and commented code is required.
2.   Exception Handling, Production Grade Code & Deployment Ready Code will be a plus. Those students will be awarded some additional credits.

     The additional credits will have advantages over other students during Star Student selection.

             [ Note: - Deployment Ready Code is defined as, the whole .ipynb notebook should be executable in one go
                       without a single error logged. ]

3.   Each and every logic should have proper comments.
4. You may add as many number of charts you want. Make Sure for each and every chart the following format should be answered.

```
# Chart visualization code
```

*   Why did you pick the specific chart?
*   What is/are the insight(s) found from the chart?
* Will the gained insights help creating a positive business impact?
Are there any insights that lead to negative growth? Justify with specific reason.

5. You have to create at least 15 logical & meaningful charts having important insights.

[ Hints : - Do the Vizualization in  a structured way while following "UBM" Rule.

U - Univariate Analysis,

B - Bivariate Analysis (Numerical - Categorical, Numerical - Numerical, Categorical - Categorical)

M - Multivariate Analysis
 ]

6. You may add more ml algorithms for model creation. Make sure for each and every algorithm, the following format should be answered.

*   Explain the ML Model used and it's performance using Evaluation metric Score Chart.

*   Cross- Validation & Hyperparameter Tuning

*   Have you seen any improvement? Note down the improvement with updates Evaluation metric Score Chart.

*   Explain each evaluation metric's indication towards business and the business impact pf the ML model used.
"""


def header(nb: Notebook, name: str, ptype: str, summary: str, problem: str) -> None:
    """Template cells 0-10: name, type, summary, GitHub link, problem statement, guidelines."""
    nb.md(f"# **Project Name**    - {name}")
    nb.md(f"##### **Project Type**    - {ptype}\n##### **Contribution**    - Individual\n"
          "##### **Team Member 1 -** Suman Sadhukhan")
    nb.md("# **Project Summary -**")
    nb.md(summary)
    nb.md("# **GitHub Link -**")
    nb.md(f"{REPO_URL}\n\nThe repository holds the whole MLOps system this notebook is part of: the shared "
          "`voyage` package, the Flask API, Docker images, Kubernetes manifests, the Airflow DAG, the Jenkins "
          "pipeline, MLflow tracking code, the Streamlit app, tests and per-part notes (`NOTES.md`).")
    nb.md("# **Problem Statement**")
    nb.md(problem)
    nb.md("# **General Guidelines** : -  ")
    nb.md(GUIDELINES)
    nb.md("# ***Let's Begin !***")


def chart(nb: Notebook, number: int, title: str, kind: str, code: str, why: str, insight: str, impact: str) -> None:
    """One template chart block: heading, code, and the three questions."""
    nb.md(f"#### Chart - {number} - {title}  *({kind})*")
    nb.code(f"# Chart - {number} visualization code\n" + code.strip("\n"))
    nb.md("##### 1. Why did you pick the specific chart?")
    nb.md(why)
    nb.md("##### 2. What is/are the insight(s) found from the chart?")
    nb.md(insight)
    nb.md("##### 3. Will the gained insights help creating a positive business impact?\n"
          "Are there any insights that lead to negative growth? Justify with specific reason.")
    nb.md(impact)


def hypothesis(nb: Notebook, number: int, h: str, code: str, test: str, why: str) -> None:
    nb.md(f"### Hypothetical Statement - {number}")
    nb.md("#### 1. State Your research hypothesis as a null hypothesis and alternate hypothesis.")
    nb.md(h)
    nb.md("#### 2. Perform an appropriate statistical test.")
    nb.code("# Perform Statistical Test to obtain P-Value\n" + code.strip("\n"))
    nb.md("##### Which statistical test have you done to obtain P-Value?")
    nb.md(test)
    nb.md("##### Why did you choose the specific statistical test?")
    nb.md(why)


IMPORTS = r"""
# Import Libraries
import json
import warnings

import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", "{:,.3f}".format)
RNG = np.random.default_rng(42)          # one seeded random generator: every result is reproducible
print("pandas", pd.__version__, "| numpy", np.__version__)
"""

LOAD = r"""
# Load Dataset (the project's shared loader: fixed column types, month/day/year dates, never guessed)
from voyage import data

try:
    users, flights, hotels = data.load_all(ROOT / "data" / "raw")
except FileNotFoundError as e:           # clear message instead of a long traceback
    raise SystemExit(f"Data not found ({e}). Run setup/01_get_data.py first.")
problems = data.validate(users, flights, hotels)   # the data contract used by Airflow before every retraining
print("Data contract:", "OK" if not problems else problems)
trips = data.build_trips(flights, hotels)          # one row per trip: outbound + return leg + hotel (if any)
print({"users": users.shape, "flights": flights.shape, "hotels": hotels.shape, "trips": trips.shape})
"""


def know_your_data(nb: Notebook, focus: str, focus_note: str) -> None:
    """Template section 1 for the three tables, with `focus` as the main table of this notebook."""
    nb.md("## ***1. Know Your Data***")
    nb.md("### Import Libraries")
    nb.code(IMPORTS)
    nb.md("### Dataset Loading")
    nb.md("The data is AlmaBetter's `travel_capstone.zip` (users, flights, hotels). In Colab the setup cell clones "
          "the project repository and downloads it; locally it was downloaded and fingerprinted by "
          "`setup/01_get_data.py`.")
    nb.setup()
    nb.style()
    nb.code(LOAD)
    nb.md("### Dataset First View")
    nb.code(f"# Dataset First Look\n{focus}.head()")
    nb.md("### Dataset Rows & Columns count")
    nb.code("# Dataset Rows & Columns count\nfor name, df in {'users': users, 'flights': flights, 'hotels': hotels}.items():\n"
            "    print(f\"{name:<8} {df.shape[0]:>8,} rows × {df.shape[1]} columns\")")
    nb.md("### Dataset Information")
    nb.code(f"# Dataset Info\n{focus}.info()")
    nb.md("#### Duplicate Values")
    nb.code("# Dataset Duplicate Value Count\nfor name, df in {'users': users, 'flights': flights, 'hotels': hotels}.items():\n"
            "    print(f\"{name:<8} duplicate rows: {int(df.duplicated().sum())}\")")
    nb.md("#### Missing Values/Null Values")
    nb.code("# Missing Values/Null Values Count\nfor name, df in {'users': users, 'flights': flights, 'hotels': hotels}.items():\n"
            "    print(f\"{name:<8} missing values: {int(df.isna().sum().sum())}\")")
    nb.code("# Visualizing the missing values\n"
            "# There are none, so a heatmap would be blank; instead we show the per-column count as a table\n"
            f"{focus}.isna().sum().to_frame('missing values').T")
    nb.md("### What did you know about your dataset?")
    nb.md(focus_note)
