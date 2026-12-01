# Phase 14: Publishing (GitHub, Colab check, Google Drive)

> **One-line summary for the video:** "The code is public on GitHub, the three notebooks open in Colab and were tested
> with Colab-style library versions, and the submission folder on Google Drive holds the notebooks, the screenshots
> document, the reflective summary, the source code and the models, viewable by anyone with the link."

---

## 1. The links

| What | Where |
|---|---|
| GitHub repository (public) | https://github.com/techysuman27/voyage-analytics-mlops |
| Drive submission folder (anyone with the link: viewer) | https://drive.google.com/drive/folders/1ZzgLY2PSP5FTtia-I8ZjZMGJRMHJommn?usp=sharing |
| Notebooks in Colab | the "Open in Colab" badges in the README |

The October build (repo `MLOps-Travel-App`, its Render API, Streamlit Cloud app and Drive folder) was left untouched,
as decided.

## 2. Files

| File | What it does |
|---|---|
| `docs/submission/md_to_docx.js` | Markdown → Word for the Start Here and Reflective Summary documents: joins wrapped lines into paragraphs, keeps list numbering, builds real tables, links |
| `docs/submission/PUBLISHING_NOTES.md` | This file |
| Outside the repo: `Mod 1/drive_upload/` | The folder uploaded to Drive (Start Here, 3 notebooks, screenshots doc, reflective summary, source code, models) |

## 3. Concepts, explained simply

- **Pre-publish audit:** before anything becomes public, check what will be published: secrets (none: passwords live in
  git-ignored files that are read at run time), data (the CSVs are downloaded by a script, not committed), personal
  details (commits use GitHub's private "noreply" e-mail), size (about 20 MB).
- **Why a "Colab-like" test:** Colab has its own, usually older, library versions. Running the notebooks from a fresh
  clone of the public repo, in an empty environment with older versions (pandas 2.2, scikit-learn 1.6, matplotlib 3.10),
  catches "works on my machine" problems before a reviewer meets them.
- **Anonymous check:** opening the links from a program with no login proves that a reviewer will see them.

## 4. Results

| Check | Result |
|---|---|
| Audit | 0 secrets, 0 data files, 0 e-mail addresses except noreply; 273 files, about 20 MB |
| GitHub | Public; 21 commits and 273 files, identical to the PC (checked through the GitHub API); README renders with all 17 images, 5 tables, 3 Colab badges |
| Colab-like test | All 3 notebooks ran from a fresh clone with pandas 2.2.3, numpy 2.1.3, scikit-learn 1.6.1, matplotlib 3.10: **0 errors, 0 warnings, identical results** (MAPE 3.87%, accuracy 51.9%, hit@3 39.6%) in 47 s, 34 s and 40 s |
| Drive | 328 files uploaded; folder shared "Anyone with the link: Viewer"; an anonymous request lists all 8 items |

## 5. Problems hit (symptom → cause → how found → fix → lesson)

| # | Symptom | Cause | How we found it | Fix | Lesson |
|---|---|---|---|---|---|
| 1 | Windows "Part of this app has been blocked" (SciPy `_quadpack`) during the Colab-like test | Smart App Control checks a compiled file the first time it loads; the test environment had fresh copies | The pop-up + the log: the block hit the first import, before the warm-up step | The project's warm-up script ran next and nothing stayed blocked; all notebooks passed | The same Phase 2 lesson: new environment, new first-load checks |
| 2 | The Start Here / Reflective Summary Word files came out broken (sentences split, "1." on every item, tables as text) | The reused converter treated every source line as a paragraph and had no tables | Rendered the .docx to PDF and looked at it | New `md_to_docx.js` | Look at every document before delivering it |
| 3 | The browser pane could not upload files, and "Save as Google Docs" did nothing | The pane can't control Windows' file picker, and it blocks new tabs not opened by the user's own click | Tried both; the tab context reported the blocked tab, the folder showed no new Doc | You chose the folder in the picker; you click "Save as Google Docs" | Know which steps need a human click |
| 4 | The first free-memory check showed 0.2 GB | Kubernetes, Jenkins, the app and MLflow all running | Free-memory check before the test | Stopped Jenkins and the app for the test | Check resources before heavy jobs |

## 6. How to repeat the checks

```powershell
Invoke-WebRequest https://raw.githubusercontent.com/techysuman27/voyage-analytics-mlops/main/README.md -UseBasicParsing | Select-Object StatusCode
```
```powershell
Invoke-WebRequest "https://drive.google.com/drive/folders/1ZzgLY2PSP5FTtia-I8ZjZMGJRMHJommn?usp=sharing" -UseBasicParsing | Select-Object StatusCode
```

## 7. Check yourself
1. **How did you make sure nothing private was published?** Audited the files first: no secrets (git-ignored, read at run
   time), no data, noreply author e-mail; then checked the public repo against the local one.
2. **How do you know the notebooks work in Colab?** They were run from a fresh clone with Colab-style older libraries
   and gave identical results; their first cell clones the repo and downloads the data in Colab.
3. **Why is the data not in the repository?** It belongs to AlmaBetter; `setup/01_get_data.py` downloads it and checks
   its fingerprint, which keeps the repo small and the data source clear.
