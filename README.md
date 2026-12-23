# Case Study 21: Student Dropout Early Warning

**Paarshvi Vijoy** · Roll No. 150096725188 · Cohort: Jeff Bezos
Machine Learning Fundamentals · B.Tech CSE 2025-29 · Semester III

A university wants to find first-year students who may drop out, early enough for counsellors to help.
Counsellor time is limited, so this project ranks students by risk, explains each ranking with
readable reasons, and gives counsellors a list they can act on through a Streamlit app.

**Live app:** _add your Streamlit link here after deploying_

## Deliverables

| Deliverable | File |
|---|---|
| Solution Report (9 pages, no code) | [docs/1_Solution_Report.pdf](docs/1_Solution_Report.pdf) ([Word](docs/1_Solution_Report.docx)) |
| Presentation (12 slides, with speaker notes) | [docs/2_Presentation.pdf](docs/2_Presentation.pdf) ([PowerPoint](docs/2_Presentation.pptx)) |
| Data and feature analysis | Report section 3, [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb), [notebooks/02_preprocessing.ipynb](notebooks/02_preprocessing.ipynb) |
| Model reasoning | Report section 4, [notebooks/03_model_training.ipynb](notebooks/03_model_training.ipynb) |
| Evaluation plan (capacity-based) | Report section 5, [notebooks/04_evaluation.ipynb](notebooks/04_evaluation.ipynb) |
| Decision and risk plan | Report section 6 |
| Ranked list by risk band with reasons | [results/risk_list.csv](results/risk_list.csv) and the app's first page |
| Streamlit app | [app.py](app.py) |

## Results in brief

Tested on 885 students the model never saw (284 of them dropped out), with 50 counselling slots:

| Point in the year | Real dropouts in the top 50 | Real dropouts in the top 150 |
|---|---|---|
| Week 0 (enrolment) | 39 | 100 |
| Week 6 (fee deadline) | 46 | 121 |
| Week 20 (end of semester 1) | 49 | 140 |
| Week 40 (end of semester 2) | 49 | 147 |

* **Model:** logistic regression. It is as accurate as a decision tree, a random forest and
  gradient boosting within cross-validation noise, ranks the whole list best (PR-AUC 0.870),
  and its score is a sum of reasons a counsellor can read.
* **Privacy:** gender, nationality, marital status, special needs and family background are left out
  of the model. Leaving them out costs nothing once semester 1 results exist.
* **Fairness:** both gender groups are reached equally; younger students (17-20) are reached less
  often. The report explains what to do about it.

## Dataset

[Predict students' dropout and academic success](https://www.kaggle.com/datasets/thedevastator/higher-education-predictors-of-student-retention)
on Kaggle (CC0 public domain). 4,424 students, 35 columns, no missing values. Saved as `data/dataset.csv`.

## Project structure

```
app.py                  Streamlit app (4 pages)
utils.py                shared code: feature timeline, protection classes, metrics, reasons
notebooks/              01 EDA, 02 preprocessing, 03 model training, 04 evaluation
data/                   dataset.csv, and the train/test split made by notebook 02
models/                 dropout_models.pkl: one logistic regression per point in the year
results/                result tables (CSV), the ranked risk list, figures/
tests/                  11 automatic checks
docs/                   report and presentation
```

## Run it on your computer

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

To re-run the analysis, open the notebooks in order (01 to 04), or run them all:

```bash
pip install jupyter pytest
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
python -m pytest -q
```

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and click **Create app**.
3. Choose the repository, branch `main` and main file `app.py`.
4. Under **Advanced settings**, choose Python **3.12**, then click **Deploy**.
5. Paste the app's link at the top of this README.
