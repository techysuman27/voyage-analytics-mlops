"""
Builds and executes 10_submission/02_Gender_Classification.ipynb (AlmaBetter ML template).

    <venv python> 10_submission/build_02_classification.py
"""
from common import HERE, Notebook, chart, header, hypothesis, know_your_data

nb = Notebook()

SUMMARY = r"""
The Voyage Analytics brief asks for a **classification model that predicts a user's gender** and for it to be deployed.
This notebook builds that model honestly: it first finds out what the data can and cannot support, then compares three
model families, tunes them, and saves the chosen one.

**The data.** 1,340 users with a name, a company (5 companies), an age (21–65) and a gender label with three values:
female (448), male (452) and **none** (440). What "none" means is not documented. The files are complete (no missing
values, no duplicates). Flights and hotels were joined to each user to see whether travel behaviour differs by label.

**What carries a signal, and what does not.** Company (chi-square p = 0.37), age (ANOVA p = 0.62), number of flights,
spend and cabin class are all the same for the three labels. Only the **first name** carries information: 167 of the
169 names ending in "a" belong to female users (chi-square p ≈ 6e-45). The "none" users, however, have the same kind
of names as everyone else: two thirds of them share their first name with a female or male user. So no input can
recognise "none" reliably, and that caps what any model can achieve on three labels.

**How the name is used.** Most first names (384 of 616) appear only once, so a model that memorised names would fail
on new ones. Instead the first name is cleaned (lower case, letters only, first word) and cut into overlapping
**letter pieces** (character 2- to 4-grams such as "ria" or "a·" for "ends in a"), weighted with TF-IDF. The model then
learns which pieces point to which label, which works for names it has never seen.

**Models.** Two baselines (always the most common label; a random guess in the data's proportions) and three models,
all tuned with grid search and stratified 5-fold cross-validation, scored with **macro F1** (each label counts equally,
so a model cannot look good by ignoring one): ML Model 1 naive Bayes, ML Model 2 **logistic regression**, ML Model 3 a
linear support vector machine. All three reach a macro F1 of about 0.50–0.51 against 0.33 for random guessing; their
differences are within noise. Logistic regression is chosen because it also gives **probabilities**, which the
deployed API uses to flag confident answers, and its weights explain each decision. On the untouched test set (268
users) it reaches **52% accuracy and macro F1 0.51**, against 34% accuracy (majority label) and macro F1 0.33
(random guessing). Between female and male
alone the first name is right about **89%** of the time: the name is informative, and the undocumented "none" label is
what holds the three-label score down. The model learned what one would expect: names ending in "a" or "e" lean
female; endings such as "d", "t" and "n" lean male.

**Responsible use.** Inferring gender from a name is error-prone and sensitive. The deployed model uses the first name
only (company and age add nothing, so they are not collected: data minimisation), the API never logs the names it
receives, every answer states the model's limits, and the result is meant for aggregate statistics, never for decisions
about an individual.

**From notebook to production.** The same code is tracked and registered in MLflow (gender-classifier, champion),
served by the Flask API (`/api/v1/users/gender/predict`), packaged in Docker, deployed by Jenkins to Kubernetes, and
tested on every commit. This notebook ends by saving the model and reloading it to label new names.
"""

PROBLEM = r"""
Voyage Analytics wants to understand its users better and asked for a **model that classifies a user's gender** from
the user data, deployed as a service. The task here is to find out which user attributes genuinely carry that
information, build the best model the data supports, measure it fairly across the three labels in the data (female,
male, none), and state plainly what it can and cannot do, because a wrong guess about a person is both likely and
sensitive.
"""

header(nb, "Voyage Analytics: Gender Classification of Users", "Classification", SUMMARY, PROBLEM)

know_your_data(nb, "users", r"""
- **users** (1,340 rows): `code` (user id), `company`, `name` (first + last), `gender` (target: female / male / none),
  `age`. **flights** and **hotels** describe each user's travel and are used to check whether behaviour differs by label.
- No missing values and no duplicate rows; the data contract passes.
- The three labels are balanced (about a third each), and the meaning of "none" is not documented.
""")

# ════════════════════════════════════════════════════════════════════ 2. variables
nb.md("## ***2. Understanding Your Variables***")
nb.code("# Dataset Columns\nusers.columns.tolist()")
nb.code("# Dataset Describe\nusers.describe(include='all').T")
nb.md(r"""
### Variables Description
| Column | Meaning | Notes |
|---|---|---|
| `code` | user id | joins `flights.userCode`, `hotels.userCode` |
| `company` | employer | 5 companies |
| `name` | full name | free text: the only column that needs text processing |
| `gender` | **target** | female 448, male 452, none 440 (meaning of "none" not documented) |
| `age` | years | 21 – 65 |
""")
nb.md("### Check Unique Values for each variable.")
nb.code("# Check Unique Values for each variable.\nusers.nunique().to_frame('unique values')")

# ════════════════════════════════════════════════════════════════════ 3. wrangling
nb.md("## 3. ***Data Wrangling***")
nb.md("### Data Wrangling Code")
nb.code(r"""
# Write your code to make your dataset analysis ready.
from voyage import classification as C

df = users.copy()
df["first_name"] = [C.first_name(n) for n in df["name"]]        # 'Wilma Mcinnis' → 'wilma' (same function as the API)
df["name_length"] = df["first_name"].str.len()
df["last_letter"] = df["first_name"].str[-1]
df["ends_in_a"] = (df["last_letter"] == "a").astype(int)

# Travel behaviour per user (does it differ by label?)
behaviour = flights.groupby("userCode").agg(flight_legs=("price", "size"), avg_price=("price", "mean"),
                                            first_class_share=("flightType", lambda s: float((s == "firstClass").mean())))
df = df.merge(behaviour, left_on="code", right_index=True, how="left")
df["hotel_bookings"] = df["code"].map(hotels.groupby("userCode").size()).fillna(0).astype(int)

name_counts = df["first_name"].value_counts()
print("distinct first names:", len(name_counts), "| used by one user only:", int((name_counts == 1).sum()))
print("users with no flights:", int(df["flight_legs"].isna().sum()))
df.head()
""")
nb.md(r"""
### What all manipulations have you done and insights you found?
- Extracted the **first name** with the same function the API uses (lower case, letters only, first word), plus its
  length, last letter and an "ends in a" flag.
- Joined each user's travel behaviour (flight legs, average price, share of first-class legs, hotel bookings).
- **Insights:** 616 distinct first names, 384 of them used by a single user, so a model must read the *letters* of a
  name rather than memorise names. 5 users never flew (their behaviour columns are empty and are only used in charts).
""")

# ════════════════════════════════════════════════════════════════════ 4. charts
nb.md("## ***4. Data Vizualization, Storytelling & Experimenting with charts : Understand the relationships between variables***")
nb.md("### Univariate analysis")

chart(nb, 1, "Users per gender label", "Univariate", r"""
counts = df["gender"].value_counts().reindex(GENDER_ORDER)
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.barh(counts.index, counts.values, color=[GENDER_COLORS[g] for g in counts.index], height=0.6)
for y, v in enumerate(counts.values):
    ax.text(v, y, f" {v} ({v / counts.sum():.1%})", va="center", fontsize=9, color=INK2)
ax.invert_yaxis(); ax.set_xlabel("Users"); ax.set_title("The three labels are balanced"); ax.set_xlim(0, counts.max() * 1.25)
save(fig, "nb2_c01_labels")
""", "A bar chart is the clearest way to compare the size of a few categories.",
     "Female 448, male 452, none 440: about a third each. Random guessing would be right about 33% of the time.",
     "Balanced labels mean no resampling is needed and accuracy is meaningful; but the undocumented 'none' third is a "
     "warning sign: a label nobody can define is hard to predict and hard to use.")

chart(nb, 2, "Age of users", "Univariate", r"""
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.hist(df["age"], bins=range(21, 67, 3), color=BLUE, edgecolor=SURFACE)
ax.set_title("Ages are spread evenly from 21 to 65"); ax.set_xlabel("Age"); ax.set_ylabel("Users")
save(fig, "nb2_c02_age")
""", "A histogram shows the shape of a numeric variable.",
     "Ages are almost uniformly spread between 21 and 65 (median 42): typical of synthetic data.",
     "A flat age profile gives no obvious segment to target; any age effect on the label must be checked, not assumed.")

chart(nb, 3, "Users per company", "Univariate", r"""
comp = df["company"].value_counts().sort_values()
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.barh(comp.index, comp.values, color=BLUE, height=0.6)
for y, v in enumerate(comp.values):
    ax.text(v, y, f" {v}", va="center", fontsize=9, color=INK2)
ax.set_title("Users per company"); ax.set_xlabel("Users")
save(fig, "nb2_c03_company")
""", "A sorted bar chart compares category sizes.",
     "5 companies; 4You has the most users (453), Umbrella LTDA the fewest (194).",
     "Company sizes matter for corporate travel deals, but company only helps this model if the label mix differs by "
     "company (chart 6).")

chart(nb, 4, "How often does a first name repeat?", "Univariate (text)", r"""
bins = pd.cut(name_counts, [0, 1, 2, 5, 10, 100], labels=["1 user", "2 users", "3–5", "6–10", "more than 10"])
dist = bins.value_counts().reindex(bins.cat.categories)
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.bar(dist.index.astype(str), dist.values, color=BLUE, width=0.6)
for x, v in enumerate(dist.values):
    ax.text(x, v, f"{v}", ha="center", va="bottom", fontsize=9, color=INK2)
ax.set_title("Most first names belong to a single user"); ax.set_xlabel("Users sharing the first name"); ax.set_ylabel("First names")
save(fig, "nb2_c04_name_repeats")
print("most common:", name_counts.head(5).to_dict())
""", "Counting how many users share each first name shows whether a model could simply memorise names.",
     "384 of 616 first names are used once; only a few (robert 30, john 24, david 22) are common.",
     "A lookup table of names would fail on most new users, so the model must generalise from letter patterns: a design "
     "decision taken directly from this chart.")

nb.md("### Bivariate analysis")
chart(nb, 5, "Age by gender label", "Bivariate (numeric – categorical)", r"""
fig, ax = plt.subplots(figsize=(7.5, 3.4))
bp = ax.boxplot([df.loc[df["gender"] == g, "age"] for g in GENDER_ORDER], orientation="horizontal", widths=0.55,
                patch_artist=True, medianprops=dict(color=INK))
for patch, g in zip(bp["boxes"], GENDER_ORDER):
    patch.set_facecolor(GENDER_COLORS[g]); patch.set_alpha(0.85)
ax.set_yticks(range(1, 4), GENDER_ORDER); ax.invert_yaxis()
ax.set_title("Age does not differ between labels"); ax.set_xlabel("Age")
save(fig, "nb2_c05_age_by_gender")
print(df.groupby("gender")["age"].median().to_dict())
""", "Box plots compare the spread and median of a number across groups.",
     "The three boxes are nearly identical (medians 41–43).",
     "Age cannot help predict the label, so it is left out of the deployed model: less personal data, same accuracy.")

chart(nb, 6, "Gender label mix by company", "Bivariate (categorical – categorical)", r"""
mix = pd.crosstab(df["company"], df["gender"], normalize="index")[GENDER_ORDER]
fig, ax = plt.subplots(figsize=(8.5, 3.6))
left = np.zeros(len(mix))
for g in GENDER_ORDER:
    ax.barh(mix.index, mix[g], left=left, color=GENDER_COLORS[g], label=g, edgecolor=SURFACE, linewidth=1.5)
    for y, (l, v) in enumerate(zip(left, mix[g])):
        ax.text(l + v / 2, y, f"{v:.0%}", ha="center", va="center", fontsize=8, color=INK)
    left += mix[g].to_numpy()
ax.set_xlim(0, 1); ax.set_xlabel("Share of the company's users"); ax.set_title("Every company has about a third of each label")
ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
save(fig, "nb2_c06_company_mix")
""", "100% stacked bars compare the label mix across companies regardless of company size.",
     "Every company has between 28% and 38% of each label, with no label dominating any company.",
     "Company does not identify the label: no business rule like 'company X is mostly female' exists here.")

chart(nb, 7, "Last letter of the first name by label", "Bivariate (categorical – categorical)", r"""
top = df["last_letter"].value_counts().head(10).index
mix = pd.crosstab(df.loc[df["last_letter"].isin(top), "last_letter"], df["gender"], normalize="index")[GENDER_ORDER]
mix = mix.reindex(top)
fig, ax = plt.subplots(figsize=(8.5, 4.4))
left = np.zeros(len(mix))
for g in GENDER_ORDER:
    ax.barh([f'"{l}"' for l in mix.index], mix[g], left=left, color=GENDER_COLORS[g], label=g, edgecolor=SURFACE, linewidth=1.2)
    left += mix[g].to_numpy()
ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel("Share of users with that last letter")
ax.set_title("The last letter of the first name is a strong clue"); ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
save(fig, "nb2_c07_last_letter")
""", "Stacked shares for the 10 most common last letters show whether letters carry the label.",
     "Names ending in 'a' are 67% female and almost never male; 'd' and 't' endings are mostly male. Every letter still "
     "has a large 'none' share.",
     "This is the signal a name model can use; the 'none' share in every row also shows why that label stays hard.")

chart(nb, 8, "First-name length by label", "Bivariate (numeric – categorical)", r"""
fig, ax = plt.subplots(figsize=(8, 3.4))
lengths = range(int(df["name_length"].min()), int(df["name_length"].max()) + 1)
for g in GENDER_ORDER:
    share = df.loc[df["gender"] == g, "name_length"].value_counts(normalize=True).reindex(lengths, fill_value=0)
    ax.plot(share.index, share.values, marker="o", markersize=4, color=GENDER_COLORS[g], label=g)
ax.set_title("Name length is the same for every label"); ax.set_xlabel("Letters in the first name"); ax.set_ylabel("Share of users")
ax.legend()
save(fig, "nb2_c08_name_length")
print(df.groupby("gender")["name_length"].mean().round(2).to_dict())
""", "Lines of the length distribution per label compare three distributions on one axis.",
     "Average length is 5.7–5.9 letters for all labels: length alone says nothing.",
     "It shows the signal is in *which* letters, not how many: the model needs letter pieces, not simple counts.")

chart(nb, 9, "Flight legs per user by label", "Bivariate (numeric – categorical)", r"""
fig, ax = plt.subplots(figsize=(7.5, 3.4))
bp = ax.boxplot([df.loc[df["gender"] == g, "flight_legs"].dropna() for g in GENDER_ORDER], orientation="horizontal",
                widths=0.55, patch_artist=True, medianprops=dict(color=INK))
for patch, g in zip(bp["boxes"], GENDER_ORDER):
    patch.set_facecolor(GENDER_COLORS[g]); patch.set_alpha(0.85)
ax.set_yticks(range(1, 4), GENDER_ORDER); ax.invert_yaxis()
ax.set_title("Users of every label travel the same amount"); ax.set_xlabel("Flight legs per user")
save(fig, "nb2_c09_legs_by_gender")
print(df.groupby("gender")["flight_legs"].mean().round(1).to_dict())
""", "Box plots compare how much users of each label travel.",
     "About 203 legs per user for every label.",
     "Travel volume cannot reveal the label, and marketing need not treat labels differently on frequency.")

chart(nb, 10, "Cabin class mix by label", "Bivariate (categorical – categorical)", r"""
f = flights.merge(df[["code", "gender"]], left_on="userCode", right_on="code")
mix = pd.crosstab(f["gender"], f["flightType"], normalize="index")[CLASS_ORDER].reindex(GENDER_ORDER)
fig, ax = plt.subplots(figsize=(8.5, 3.2))
left = np.zeros(len(mix))
for cls in CLASS_ORDER:
    ax.barh(mix.index, mix[cls], left=left, color=CLASS_COLORS[cls], label=cls, edgecolor=SURFACE, linewidth=1.5)
    for y, (l, v) in enumerate(zip(left, mix[cls])):
        ax.text(l + v / 2, y, f"{v:.0%}", ha="center", va="center", fontsize=8, color="white" if cls != "economic" else INK)
    left += mix[cls].to_numpy()
ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel("Share of flight legs")
ax.set_title("Every label books the same class mix"); ax.legend(title="Class", loc="upper left", bbox_to_anchor=(1, 1))
save(fig, "nb2_c10_class_by_gender")
""", "100% stacked bars compare the class mix of the three labels.",
     "About 28% economy, 29% premium and 43% first class for every label.",
     "No label is more premium than another, so class preferences give no clue to the label, and no "
     "gender-targeted upselling is supported by this data.")

chart(nb, 11, "Do labels share first names?", "Bivariate (categorical – categorical)", r"""
labels_per_name = df.groupby("first_name")["gender"].nunique()
df["name_shared"] = df["first_name"].map(labels_per_name) > 1
share = df.groupby("gender")["name_shared"].mean().reindex(GENDER_ORDER)
fig, ax = plt.subplots(figsize=(7.5, 3.2))
ax.barh(share.index, share.values, color=[GENDER_COLORS[g] for g in share.index], height=0.6)
for y, v in enumerate(share.values):
    ax.text(v, y, f" {v:.0%}", va="center", fontsize=9, color=INK2)
ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel("Users whose first name also appears under another label")
ax.set_title("'none' users mostly share their name with other labels")
save(fig, "nb2_c11_shared_names")
""", "This chart measures how much the labels overlap on the one input that carries a signal.",
     "67% of 'none' users share their first name with a female or male user (male 60%, female 46%).",
     "It explains the model's ceiling in advance: if the same name appears under different labels, no name-based model "
     "can always be right. Expect 'none' to be the weakest label.")

nb.md("### Multivariate analysis")
chart(nb, 12, "The most common first names and their labels", "Multivariate (name × label × count)", r"""
top = name_counts.head(15).index
tab = pd.crosstab(df.loc[df["first_name"].isin(top), "first_name"], df["gender"]).reindex(index=top, columns=GENDER_ORDER, fill_value=0)
fig, ax = plt.subplots(figsize=(8.5, 5))
left = np.zeros(len(tab))
for g in GENDER_ORDER:
    ax.barh(tab.index, tab[g], left=left, color=GENDER_COLORS[g], label=g, edgecolor=SURFACE, linewidth=1)
    left += tab[g].to_numpy()
ax.invert_yaxis(); ax.set_xlabel("Users"); ax.set_title("Common names: one main label, plus 'none'")
ax.legend(loc="lower right")
save(fig, "nb2_c12_common_names")
""", "Stacked bars per name show, for the names we know best, how consistent the label is.",
     "Each common name has one main label (robert, john, david: male; mary, linda, lisa: female) plus a large 'none' part, "
     "and almost never the opposite label.",
     "The model can trust common names for female vs male, but even 'robert' is often 'none': confidence must be "
     "reported with each answer.")

chart(nb, 13, "Median age by company and label", "Multivariate (company × label × age)", r"""
grid = df.pivot_table(index="company", columns="gender", values="age", aggfunc="median")[GENDER_ORDER]
fig, ax = plt.subplots(figsize=(6.8, 4))
im = ax.imshow(grid.to_numpy(dtype=float), cmap=SEQ_BLUE, vmin=30, vmax=55); ax.grid(False)
ax.set_xticks(range(3), GENDER_ORDER); ax.set_yticks(range(len(grid)), grid.index)
for i in range(grid.shape[0]):
    for j in range(grid.shape[1]):
        ax.text(j, i, f"{grid.iloc[i, j]:.0f}", ha="center", va="center", fontsize=9, color=INK)
ax.set_title("Median age: no pattern by company or label"); fig.colorbar(im, ax=ax, shrink=0.8, label="Median age")
save(fig, "nb2_c13_age_company_label")
""", "A heatmap shows a three-way relationship in one table.",
     "Medians sit between 37 and 46 with no consistent direction by company or by label.",
     "Even combined, company and age don't separate the labels; this is later confirmed by a model using them (no better "
     "than guessing).")

chart(nb, 14, "Correlation Heatmap", "Multivariate", r"""
num = df.assign(is_female=(df["gender"] == "female").astype(int), is_male=(df["gender"] == "male").astype(int),
                is_none=(df["gender"] == "none").astype(int))[
    ["is_female", "is_male", "is_none", "ends_in_a", "name_length", "age", "flight_legs", "avg_price", "first_class_share", "hotel_bookings"]]
corr = num.corr()
fig, ax = plt.subplots(figsize=(8.4, 6.8))
im = ax.imshow(corr.to_numpy(), cmap=DIV_RED_BLUE, vmin=-1, vmax=1); ax.grid(False)
ax.set_xticks(range(len(corr)), corr.columns, rotation=40, ha="right"); ax.set_yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                color="white" if abs(corr.iloc[i, j]) > 0.6 else INK)
ax.set_title("Correlations: only the name ending relates to the label"); fig.colorbar(im, ax=ax, shrink=0.8)
save(fig, "nb2_c14_correlation")
""", "A correlation heatmap checks every numeric feature against each label (as 0/1 columns) at once.",
     "`ends_in_a` correlates with `is_female` (+0.34) and against `is_male` (−0.33); age, travel and spending "
     "correlate with no label (|r| ≤ 0.05). Flight legs and hotel bookings correlate with each other, as expected.",
     "It confirms the feature choice: the first name is the only useful input. Behaviour-based gender profiling is not "
     "supported by this data, which is also the more privacy-friendly outcome.")

chart(nb, 15, "Pair Plot", "Multivariate", r"""
g = sns.pairplot(df[["age", "name_length", "flight_legs", "avg_price", "gender"]].dropna(), hue="gender",
                 hue_order=GENDER_ORDER, palette=GENDER_COLORS, plot_kws=dict(s=10, alpha=0.6, linewidth=0), height=2.1)
sns.move_legend(g, "lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, title=None)
g.figure.suptitle("Pair plot: numeric features by label", x=0.01, y=1.07, ha="left", fontweight="bold")
save(g.figure, "nb2_c15_pairplot")
""", "A pair plot shows every pairwise relationship and each distribution, coloured by label.",
     "The three colours overlap completely in every panel: no numeric feature, alone or in pairs, separates the labels.",
     "Numeric profile data can't be used to infer the label; only the name can. This narrows the model, and the data "
     "it needs, to a single field.")

# ════════════════════════════════════════════════════════════════════ 5. hypotheses
nb.md("## ***5. Hypothesis Testing***")
nb.md("### Based on your chart experiments, define three hypothetical statements from the dataset. In the next three "
      "questions, perform hypothesis testing to obtain final conclusion about the statements through your code and "
      "statistical testing.")
nb.md("1. The gender label is independent of the company (chart 6).\n2. Mean age is the same for the three labels "
      "(chart 5).\n3. Among female and male users, a first name ending in 'a' is linked to the label (chart 7).")
hypothesis(nb, 1, "**H0:** label and company are independent. **H1:** the label mix depends on the company.", r"""
chi2, p, dof, _ = stats.chi2_contingency(pd.crosstab(df["company"], df["gender"]))
print(f"chi-square = {chi2:.2f}, dof = {dof}, p = {p:.3f}")
""", "Chi-square test of independence.",
    "Both variables are categorical, and the test compares the observed counts in each company × label cell with "
    "the counts expected if they were independent. **Result:** p ≈ 0.37 > 0.05: we cannot reject H0; company tells "
    "us nothing about the label.")
hypothesis(nb, 2, "**H0:** the mean age is the same for female, male and none. **H1:** at least one mean differs.", r"""
f_stat, p = stats.f_oneway(*[g["age"] for _, g in df.groupby("gender")])
print(f"one-way ANOVA F = {f_stat:.3f}, p = {p:.3f}")
""", "One-way ANOVA.",
    "It compares the means of three independent groups; the groups are large and of equal size, so ANOVA is robust "
    "even though ages are uniform rather than normal. **Result:** p ≈ 0.62: we cannot reject H0; age does not "
    "differ by label.")
hypothesis(nb, 3, "**H0:** among female and male users, ending in 'a' is independent of the label. **H1:** it is linked.", r"""
fm = df[df["gender"] != "none"]
table = pd.crosstab(fm["ends_in_a"], fm["gender"])
chi2, p, dof, _ = stats.chi2_contingency(table)
print(table); print(f"chi-square = {chi2:.1f}, p = {p:.1e}")
""", "Chi-square test of independence on a 2 × 2 table.",
    "Both variables are categorical and every expected count is large, so the chi-square approximation is valid. "
    "**Result:** p ≈ 6e-45: we reject H0. 167 of the 169 such names are female. This is the kind of signal the "
    "letter-piece features capture.")

# ════════════════════════════════════════════════════════════════════ 6. feature engineering
nb.md("## ***6. Feature Engineering & Data Pre-processing***")
nb.md("### 1. Handling Missing Values")
nb.code("# Handling Missing Values & Missing Value Imputation\nprint('missing values in users:', int(users.isna().sum().sum()))")
nb.md("#### What all missing value imputation techniques have you used and why did you use those techniques?\n"
      "None needed: the users table has no missing values. (The 5 users without flights only lack the behaviour columns "
      "used in charts, which the model does not use.) The API rejects an empty name instead of imputing one.")
nb.md("### 2. Handling Outliers")
nb.code("# Handling Outliers & Outlier treatments\nprint(df['age'].describe()[['min', 'max']].to_dict(), '| first-name length range:',\n"
        "      (int(df['name_length'].min()), int(df['name_length'].max())))")
nb.md("##### What all outlier treatment techniques have you used and why did you use those techniques?\nNone needed: ages "
      "are within 21–65 and first names are 2–11 letters; nothing is implausible. Age is not used by the final model anyway.")
nb.md("### 3. Categorical Encoding")
nb.code(r"""
# Encode your categorical columns (used only by the comparison model with company and age)
from sklearn.preprocessing import OneHotEncoder
print(OneHotEncoder(handle_unknown="ignore").fit(df[["company"]]).categories_)
""")
nb.md("#### What all categorical encoding techniques have you used & why did you use those techniques?\n**One-hot "
      "encoding** for `company` (no natural order), inside a pipeline so it is fitted on training folds only. It is used "
      "only to *test* whether company helps (it does not); the target labels are kept as text classes, which "
      "scikit-learn's classifiers accept directly.")

nb.md("### 4. Textual Data Preprocessing\n(It's mandatory for textual dataset i.e., NLP, Sentiment Analysis, Text Clustering etc.)\n\n"
      "The `name` column is text, so each step is applied (or explicitly checked) on it. The whole recipe is the "
      "function `voyage.classification.first_name()`, used identically in training and by the API.")
nb.md("#### 1. Expand Contraction")
nb.code("# Expand Contraction\nprint('names containing an apostrophe:', int(df['name'].str.contains(\"'\").sum()), '→ nothing to expand')")
nb.md("#### 2. Lower Casing")
nb.code("# Lower Casing\nsample = df['name'].head(3).tolist()\nprint([s.lower() for s in sample])")
nb.md("#### 3. Removing Punctuations")
nb.code("# Remove Punctuations\nimport re\nprint('names with punctuation:', int(df['name'].str.contains(r\"[^\\w\\s]\", regex=True).sum()),\n"
        "      '| example:', re.sub(r\"[^\\w]|[\\d_]\", \"\", \"O'Brien\".lower()))")
nb.md("#### 4. Removing URLs & Removing words and digits contain digits.")
nb.code("# Remove URLs & Remove words and digits contain digits\nprint('names with digits:', int(df['name'].str.contains(r\"\\d\", regex=True).sum()),\n"
        "      '| names with URLs:', int(df['name'].str.contains('http|www', regex=True).sum()), '| example:', C.first_name('Maria2 Silva'))")
nb.md("#### 5. Removing Stopwords & Removing White spaces")
nb.code("# Remove Stopwords\n# Names contain no stopwords (no 'the', 'and', ...); removing words would only lose information.")
nb.code("# Remove White spaces\nprint(repr(C.first_name('   Maria   Silva  ')))")
nb.md("#### 6. Rephrase Text")
nb.code("# Rephrase Text\n# Not applicable: a name has no paraphrase.")
nb.md("#### 7. Tokenization")
nb.code("# Tokenization\ntokens = df['name'].head(3).str.split()\nprint(tokens.tolist(), '→ first token kept:', [t[0].lower() for t in tokens])")
nb.md("#### 8. Text Normalization")
nb.code("# Normalizing Text (i.e., Stemming, Lemmatization etc.)\n# Deliberately NOT stemmed: stemming would cut the endings ('mari-a' → 'mari') that carry the signal.")
nb.md("##### Which text normalization technique have you used and why?\nOnly lower casing and keeping letters. Stemming or "
      "lemmatization is designed for words of a language (\"travelling\" → \"travel\"); applied to names it would remove "
      "exactly the endings that hypothesis 3 shows are informative.")
nb.md("#### 9. Part of speech tagging")
nb.code("# POS Taging\n# Not applicable: every token is a proper noun, so POS tags carry no information.")
nb.md("#### 10. Text Vectorization")
nb.code(r"""
# Vectorizing Text: character n-grams inside word boundaries, weighted with TF-IDF
from sklearn.feature_extraction.text import TfidfVectorizer
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)).fit(df["first_name"])
example = vec.transform(["maria"])
print("vocabulary size:", len(vec.vocabulary_))
print("'maria' →", sorted(vec.get_feature_names_out()[example.indices]))
""")
nb.md("##### Which text vectorization technique have you used and why?\n**Character n-gram TF-IDF** (pieces of 2–4 "
      "letters, with the word boundary marked by a space). Word-level methods (bag of words, word embeddings) would treat "
      "each name as one unknown token, and 384 names occur only once. Letter pieces let a new name share pieces with "
      "known ones; TF-IDF down-weights pieces that occur in almost every name.")

nb.md("### 4. Feature Manipulation & Selection")
nb.md("#### 1. Feature Manipulation")
nb.code("# Manipulate Features to minimize feature correlation and create new features\nX_all = C.prepare(users)    # first_name (+ company, age for the comparison only)\nX_all.head(3)")
nb.md("#### 2. Feature Selection")
nb.code(r"""
# Select your features wisely to avoid overfitting: does company/age add anything to the name?
from sklearn.model_selection import StratifiedKFold, cross_val_score
y_all = users["gender"].astype(str).to_numpy()
cands = {c.name: c for c in C.candidates()}
for name in ["company_age_logistic", "name_logistic", "name_company_age_logistic"]:
    s = cross_val_score(cands[name].make(), X_all, y_all, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="f1_macro")
    print(f"{name:<27} macro F1 {s.mean():.3f}")
""")
nb.md("##### What all feature selection methods have you used  and why?\nA **wrapper comparison**: the same model "
      "with and without each group of features, scored by cross-validation. Company + age alone score like guessing; "
      "adding them to the name does not improve it. So only the first name is kept (also good practice: collect no "
      "personal data that doesn't help).\n\n##### Which all features you found important and why?\nThe letter pieces of "
      "the first name, especially its ending (hypothesis 3, chart 7). Nothing else carries information about the label.")
nb.md("### 5. Data Transformation")
nb.md("#### Do you think that your data needs to be transformed? If yes, which transformation have you used. Explain Why?\n"
      "Yes: the text must become numbers. The TF-IDF transformation (above) turns each first name into a sparse vector "
      "of letter-piece weights. No numeric transformation is needed (the final model has no numeric inputs).")
nb.code("# Transform Your data\nprint('TF-IDF matrix for all users:', vec.transform(df['first_name']).shape)")
nb.md("### 6. Data Scaling")
nb.code("# Scaling your data\n# TF-IDF vectors are already L2-normalised (each name's vector has length 1); age would be standardised only in the comparison model.")
nb.md("##### Which method have you used to scale you data and why?\nTF-IDF's built-in **L2 normalisation**, so long and "
      "short names are comparable. `StandardScaler` is used for age in the comparison model only.")
nb.md("### 7. Dimesionality Reduction")
nb.md("##### Do you think that dimensionality reduction is needed? Explain Why?\nNo. The TF-IDF matrix has a few thousand "
      "columns but is very sparse, and linear models with regularisation handle that well; reducing it (e.g. SVD) would "
      "make the letter-piece weights impossible to read, losing the model's explanation.")
nb.code("# DImensionality Reduction (If needed)\n# Not needed (see above).")
nb.md("##### Which dimensionality reduction technique have you used and why? (If dimensionality reduction done on dataset.)\nNone.")
nb.md("### 8. Data Splitting")
nb.code(r"""
# Split your data to train and test. Choose Splitting ratio wisely.
train, test = C.split(users)                      # stratified 80/20, seed 42 (the same split as the deployed model)
Xtr, ytr = C.prepare(train), train["gender"].astype(str).to_numpy()
Xte, yte = C.prepare(test), test["gender"].astype(str).to_numpy()
print(f"train {len(train)} users {pd.Series(ytr).value_counts().to_dict()} | test {len(test)} users {pd.Series(yte).value_counts().to_dict()}")
""")
nb.md("##### What data splitting ratio have you used and why?\n**80/20, stratified** by label: 1,072 users to learn and "
      "tune (with 5-fold cross-validation inside), 268 users kept aside and scored once at the end. Stratifying keeps "
      "each label's share equal in both parts, so the test score isn't distorted by chance.")
nb.md("### 9. Handling Imbalanced Dataset")
nb.md("##### Do you think the dataset is imbalanced? Explain Why.\nNo: the three labels are 33–34% each (chart 1).")
nb.code("# Handling Imbalanced Dataset (If needed)\nprint(users['gender'].value_counts(normalize=True).round(3).to_dict())")
nb.md("##### What technique did you use to handle the imbalance dataset and why? (If needed to be balanced)\nNone needed. "
      "Macro F1 is still used as the main metric so that no label can be ignored.")

# ════════════════════════════════════════════════════════════════════ 7. models
nb.md("## ***7. ML Model Implementation***")
nb.code(r"""
# Helpers shared by the three models: repeated cross-validation, baselines, score chart
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

def cv_score(pipe, X=Xtr, y=ytr, repeats=3):
    '''3 × stratified 5-fold cross-validation on the training users; mean accuracy, macro F1, balanced accuracy.'''
    scores = []
    for rep in range(repeats):
        pred = np.empty(len(y), dtype=object)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(X, y):
            pred[te] = clone(pipe).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        scores.append(C.metrics(y, pred))
    return {k: float(np.mean([s[k] for s in scores])) for k in scores[0]}

def name_pipe(vectorizer, model):
    return Pipeline([("prep", ColumnTransformer([("name", vectorizer, "first_name")])), ("model", model)])

def tune(pipe, grid):
    '''Grid search with stratified 5-fold CV, scored by macro F1.'''
    search = GridSearchCV(pipe, grid, scoring="f1_macro", cv=StratifiedKFold(5, shuffle=True, random_state=42)).fit(Xtr, ytr)
    return search.best_params_, search

def score_chart(results, title, name):
    '''Evaluation metric score chart: accuracy and macro F1 (higher is better).'''
    d = pd.DataFrame(results).T
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.6 * len(d) + 1.6))
    for ax, m in zip(axes, ["accuracy", "macro_f1"]):
        colors = [AXIS if "baseline" in i else ("#86b6ef" if "default" in i else BLUE) for i in d.index]
        ax.barh(d.index, d[m], color=colors, height=0.6)
        for y, v in enumerate(d[m]):
            ax.text(v, y, f" {v:.3f}", va="center", fontsize=8, color=INK2)
        ax.set_xlim(0, 0.7); ax.set_title(m.replace("_", " ").upper(), fontsize=10); ax.invert_yaxis()
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=12)
    save(fig, name)

baselines = {"majority (baseline)": cv_score(Pipeline([("model", DummyClassifier(strategy="most_frequent"))])),
             "random by share (baseline)": cv_score(Pipeline([("model", DummyClassifier(strategy="stratified", random_state=42))]))}
pd.DataFrame(baselines).T.round(3)
""")

nb.md("### ML Model - 1")
nb.md("**Multinomial naive Bayes** on letter-piece **counts** (1–3 letters): for each label it learns how often each "
      "piece appears, then picks the label that makes the name's pieces most likely. Very fast and a classic text baseline.")
nb.code(r"""
# ML Model - 1 Implementation
model1 = name_pipe(CountVectorizer(analyzer="char_wb", ngram_range=(1, 3)), MultinomialNB(alpha=1.0))
# Fit the Algorithm and predict (inside cv_score: out-of-fold predictions)
m1_default = cv_score(model1)
print({k: round(v, 3) for k, v in m1_default.items()})
""")
nb.md("#### 1. Explain the ML Model used and it's performance using Evaluation metric Score Chart.")
nb.code(r"""
# Visualizing evaluation Metric Score chart
score_chart({**baselines, "ML Model 1, default": m1_default}, "ML Model 1 (naive Bayes) vs baselines: cross-validated", "nb2_m1_score")
""")
nb.md("#### 2. Cross- Validation & Hyperparameter Tuning")
nb.code(r"""
# ML Model - 1 Implementation with hyperparameter optimization techniques (GridSearchCV)
best1, search1 = tune(model1, {"model__alpha": [0.1, 0.3, 1.0, 3.0], "prep__name__ngram_range": [(1, 3), (2, 4), (1, 4)]})
model1_tuned = clone(model1).set_params(**best1)
m1_tuned = cv_score(model1_tuned)
print("best:", best1, {k: round(v, 3) for k, v in m1_tuned.items()})
score_chart({"ML Model 1, default": m1_default, "ML Model 1, tuned": m1_tuned}, "ML Model 1 before and after tuning", "nb2_m1_tuned")
""")
nb.md("##### Which hyperparameter optimization technique have you used and why?\n**GridSearchCV** with stratified 5-fold "
      "CV, scored by macro F1, over the smoothing `alpha` (how much unseen pieces are allowed) and the letter-piece "
      "lengths. The grid is small (12 settings), so an exhaustive search is cheap; the tuned setting is then re-scored "
      "with the same 3 × 5-fold procedure as every other model, so all comparisons are like for like.")
nb.md("##### Have you seen any improvement? Note down the improvement with updates Evaluation metric Score Chart.\nSee the chart and printed scores above. Yes, slightly: macro F1 0.496 → 0.507 (accuracy 50.7% → 51.5%) with less smoothing (alpha 0.1) and letter pieces of 2–4 letters instead of 1–3.")

nb.md("### ML Model - 2")
nb.md("**Logistic regression** on letter-piece **TF-IDF** (2–4 letters): a weighted sum of the pieces is turned into "
      "three probabilities that add up to 1. Its weights are directly readable (which pieces push towards which label), "
      "and its probabilities let the API say when it is confident.")
nb.code(r"""
# ML Model - 2 Implementation
model2 = name_pipe(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)), LogisticRegression(max_iter=3000, C=1.0))
m2_default = cv_score(model2)
print({k: round(v, 3) for k, v in m2_default.items()})
""")
nb.md("#### 1. Explain the ML Model used and it's performance using Evaluation metric Score Chart.")
nb.code(r"""
# Visualizing evaluation Metric Score chart
score_chart({**baselines, "ML Model 1, tuned": m1_tuned, "ML Model 2, default": m2_default},
            "ML Model 2 (logistic regression) vs Model 1 and baselines", "nb2_m2_score")
""")
nb.md("#### 2. Cross- Validation & Hyperparameter Tuning")
nb.code(r"""
# ML Model - 2 Implementation with hyperparameter optimization techniques (GridSearchCV)
best2, search2 = tune(model2, {"model__C": [0.3, 1.0, 3.0, 10.0], "prep__name__ngram_range": [(2, 4), (1, 4), (2, 5)]})
model2_tuned = clone(model2).set_params(**best2)
m2_tuned = cv_score(model2_tuned)
print("best:", best2, {k: round(v, 3) for k, v in m2_tuned.items()})
score_chart({"ML Model 2, default": m2_default, "ML Model 2, tuned": m2_tuned}, "ML Model 2 before and after tuning", "nb2_m2_tuned")
""")
nb.md("##### Which hyperparameter optimization technique have you used and why?\nGridSearchCV (stratified 5-fold, macro "
      "F1) over the regularisation strength `C` (lower = simpler model) and the letter-piece lengths: 12 settings.")
nb.md("##### Have you seen any improvement? Note down the improvement with updates Evaluation metric Score Chart.\nBarely: macro F1 0.509 → 0.511 (C = 3, pieces of 1–4 letters), while accuracy stayed at 52.2–52.3%. That is within the noise of cross-validation (about 2 users out of 1,072). The deployed model kept the default (C = 1, 2–4 letters), which Phase 10 chose with the same procedure.")
nb.md("#### 3. Explain each evaluation metric's indication towards business and the business impact pf the ML model used.\n"
      "- **Accuracy**: share of users labelled correctly; easy to communicate, fair here because the labels are balanced.\n"
      "- **Macro F1**: the average, over the three labels, of the balance between precision and recall; every label "
      "counts equally, so a model can't look good by ignoring one (the majority baseline has 34% accuracy but macro F1 0.17). "
      "Used to choose models.\n"
      "- **Precision per label**: when the model says \"female\", how often it is right: the cost of a wrong label in a report.\n"
      "- **Recall per label**: of the real female users, how many it finds: how complete a segment count would be.\n\n"
      "Business impact: the model can estimate the **gender mix of a customer group** (e.g. for aggregate reporting), "
      "clearly better than guessing; it is not reliable enough to label any individual, and the 'none' label is "
      "found only about a third of the time (recall 31%).")

nb.md("### ML Model - 3")
nb.md("**Linear support vector machine** (LinearSVC) on the same TF-IDF letter pieces: instead of probabilities it finds "
      "the boundaries that separate the labels with the widest margin. Often the strongest linear text classifier, but "
      "it gives no probabilities.")
nb.code(r"""
# ML Model - 3 Implementation
model3 = name_pipe(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)), LinearSVC(C=1.0))
m3_default = cv_score(model3)
print({k: round(v, 3) for k, v in m3_default.items()})
""")
nb.md("#### 1. Explain the ML Model used and it's performance using Evaluation metric Score Chart.")
nb.code(r"""
# Visualizing evaluation Metric Score chart
score_chart({**baselines, "ML Model 1, tuned": m1_tuned, "ML Model 2, tuned": m2_tuned, "ML Model 3, default": m3_default},
            "ML Model 3 (linear SVM) vs the others", "nb2_m3_score")
""")
nb.md("#### 2. Cross- Validation & Hyperparameter Tuning")
nb.code(r"""
# ML Model - 3 Implementation with hyperparameter optimization techniques (GridSearchCV)
best3, search3 = tune(model3, {"model__C": [0.03, 0.1, 0.3, 1.0], "prep__name__ngram_range": [(2, 4), (1, 4), (2, 5)]})
model3_tuned = clone(model3).set_params(**best3)
m3_tuned = cv_score(model3_tuned)
print("best:", best3, {k: round(v, 3) for k, v in m3_tuned.items()})
score_chart({"ML Model 3, default": m3_default, "ML Model 3, tuned": m3_tuned}, "ML Model 3 before and after tuning", "nb2_m3_tuned")
""")
nb.md("##### Which hyperparameter optimization technique have you used and why?\nGridSearchCV (stratified 5-fold, macro "
      "F1) over the margin's softness `C` and the letter-piece lengths: 12 settings.")
nb.md("##### Have you seen any improvement? Note down the improvement with updates Evaluation metric Score Chart.\nYes, slightly: macro F1 0.501 → 0.508 (C = 0.3, pieces of 2–5 letters). Its accuracy (52.7%) is the highest of the three, but its macro F1 stays just below logistic regression.")

nb.md("### 1. Which Evaluation metrics did you consider for a positive business impact and why?")
nb.md("**Macro F1** to choose (all three labels matter equally), reported with **accuracy** and **per-label precision "
      "and recall** so the weakness on 'none' is visible rather than averaged away.")
nb.md("### 2. Which ML model did you choose from the above created models as your final prediction model and why?")
nb.code(r"""
# Final choice, then ONE evaluation on the untouched test set
table = pd.DataFrame({**baselines, "ML Model 1 (naive Bayes, tuned)": m1_tuned, "ML Model 2 (logistic, tuned)": m2_tuned,
                      "ML Model 3 (linear SVM, tuned)": m3_tuned}).T
print(table.round(3))
final = clone(model2_tuned).fit(Xtr, ytr)
pred = final.predict(Xte)
test_m = C.metrics(yte, pred)
print("TEST logistic:", {k: round(v, 3) for k, v in test_m.items()})
print("TEST majority:", {k: round(v, 3) for k, v in C.metrics(yte, np.full(len(yte), pd.Series(ytr).mode()[0])).items()})
print(pd.DataFrame(C.per_class(yte, pred)).T.round(3))

cm = np.array(C.confusion(yte, pred))
fig, ax = plt.subplots(figsize=(5.6, 4.6))
share = cm / cm.sum(axis=1, keepdims=True)
im = ax.imshow(share, cmap=SEQ_BLUE, vmin=0, vmax=1); ax.grid(False)
ax.set_xticks(range(3), C.CLASSES); ax.set_yticks(range(3), C.CLASSES)
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{cm[i, j]}\n{share[i, j]:.0%}", ha="center", va="center", fontsize=9, color="white" if share[i, j] > 0.5 else INK)
ax.set_xlabel("Predicted label"); ax.set_ylabel("True label"); ax.set_title("Test set: confusion matrix")
save(fig, "nb2_final_confusion")
""")
nb.md("**ML Model 2, logistic regression (tuned).** It has the highest cross-validated macro F1 (0.511), but all three "
      "models are within 0.004 of each other, which is noise. The deciding reasons are practical: it gives "
      "**probabilities** (the API flags an answer as confident when the top probability is at least 0.62) and its weights "
      "explain every prediction; the linear SVM gives no probabilities. **Test set (268 users, scored once):** accuracy "
      "51.9%, macro F1 0.513, against 33.6% and 0.168 for the majority baseline. 'none' is the weak label (recall 31%): "
      "40% of the 'none' users are predicted male and 30% female. The deployed model (default settings) scored 53.0% "
      "and 0.519 on the same users, a difference of 3 users.")
nb.code(r"""
# Why does 'none' cap the score? The same model on female vs male only (cross-validated, training users)
fm = train["gender"].astype(str) != "none"
binary = cv_score(clone(model2_tuned), Xtr[fm.to_numpy()].reset_index(drop=True), ytr[fm.to_numpy()])
print(f"female vs male only: accuracy {binary['accuracy']:.3f} (guessing ≈ 0.50)")
""")
nb.md("### 3. Explain the model which you have used and the feature importance using any model explainability tool?")
nb.code(r"""
# Explainability: logistic regression weights per letter piece (the model's own explanation)
vec_f = final.named_steps["prep"].named_transformers_["name"]
pieces = vec_f.get_feature_names_out()
coef = final.named_steps["model"].coef_
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True)
for ax, k, label in zip(axes, range(3), final.named_steps["model"].classes_):
    top = np.argsort(coef[k])[-8:]
    ax.barh([pieces[i].replace(" ", "·") for i in top], coef[k][top], color=GENDER_COLORS[label], height=0.6)
    ax.set_title(f"Pushes towards '{label}'", fontsize=10)
fig.suptitle("Top letter pieces per label (· marks the start or end of the name)", x=0.01, ha="left", fontweight="bold", fontsize=12)
save(fig, "nb2_final_pieces")
""")
nb.md("Logistic regression is explained by its own weights: each letter piece adds to or subtracts from each label's "
      "score. The strongest female pieces are endings like **\"a·\"** and **\"e·\"**; male pieces are endings like "
      "**\"d·\"**, **\"t·\"** and **\"n·\"**. The 'none' pieces are weak and scattered (fragments of particular names), "
      "which is what one expects from a label that shares its names with the other two. Feature importance: the end "
      "of the first name matters most.")

# ════════════════════════════════════════════════════════════════════ 8. future work
nb.md("## ***8.*** ***Future Work (Optional)***")
nb.md("### 1. Save the best performing ml model in a pickle file or joblib file format for deployment process.")
nb.code(r"""
# Save the File (refitted on ALL users first: more names to learn from, same recipe)
import joblib
final_all = clone(final).fit(C.prepare(users), users["gender"].astype(str).to_numpy())
MODEL_FILE = ROOT / "data" / "processed" / "gender_classifier.joblib"     # data/processed is not committed to git
MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(final_all, MODEL_FILE)
print("saved", MODEL_FILE.name, f"({MODEL_FILE.stat().st_size / 1024:.0f} KB)")
# (In the deployed system the model is saved with skops, a safer format, and registered in MLflow.)
""")
nb.md("### 2. Again Load the saved model file and try to predict unseen data for a sanity check.")
nb.code(r"""
# Load the File and predict unseen data.
loaded = joblib.load(MODEL_FILE)
new = pd.DataFrame({"name": ["Maria Silva", "Robert Jones", "Juliana Costa", "Edward Brown", "Kim Park"]})
proba = loaded.predict_proba(C.prepare(new))
out = new.assign(label=loaded.predict(C.prepare(new)), **{f"p_{c}": proba[:, i].round(2) for i, c in enumerate(loaded.classes_)})
print("identical to the in-memory model:", (loaded.predict(Xte) == final_all.predict(Xte)).all())
out
""")
nb.md("### ***Congrats! Your model is successfully created and ready for deployment on a live server for a real user interaction !!!***")
nb.md(r"""
# **Conclusion**

- **The data decided the scope.** Company, age and travel behaviour carry no information about the label (p = 0.37,
  p = 0.62, identical travel); only the first name does. So the model reads the letters of the first name.
- **The ceiling is the label, not the model.** Three model families score alike (macro F1 ≈ 0.50–0.51). Female vs male
  is about 89% accurate, but the undocumented 'none' label shares its names with the other two and is found only about a
  third of the time, which holds three-label accuracy at about 52% (random guessing: 33%).
- **The chosen model** is logistic regression on character n-grams: as accurate as the others, explainable by its
  weights, and able to give probabilities for a confidence flag.
- **Responsible use:** first name only (data minimisation), names never logged by the API, limits stated with every
  answer, aggregate statistics only.
- **In production** it runs through the same MLOps path as the price model: MLflow registry, Flask API, Docker,
  Jenkins, Kubernetes.
""")
nb.md("### ***Hurrah! You have successfully completed your Machine Learning Capstone Project !!!***")

nb.build_and_run(HERE / "02_Gender_Classification.ipynb")
