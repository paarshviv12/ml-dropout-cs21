# Shared code for the notebooks and the Streamlit app.
# Case Study 21: Student Dropout Early Warning.

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

DATA_PATH = 'data/dataset.csv'
SEED = 42
SLOTS = 50          # counselling slots for one intake of about 885 students (assumption)


def load_data(path=DATA_PATH):
    data = pd.read_csv(path, encoding='utf-8-sig')   # the file starts with a byte-order mark
    data['Dropout'] = (data['Target'] == 'Dropout').astype(int)
    data.insert(0, 'Student ID', ['S' + str(i + 1).zfill(4) for i in range(len(data))])
    return data


# ---------- Features, grouped by WHEN the university knows them ----------
# Week numbers are an assumption for a two-semester year (about 20 weeks each).

ENROLMENT = [                      # week 0: known when the student joins
    'Application mode', 'Application order', 'Course', 'Daytime/evening attendance',
    'Previous qualification', 'Displaced', 'Age at enrollment',
    'Scholarship holder', 'Unemployment rate', 'Inflation rate', 'GDP',
]
FEES = ['Debtor', 'Tuition fees up to date']          # about week 6: first fee deadline
SEM1 = [                                              # about week 20: end of semester 1
    'Curricular units 1st sem (credited)', 'Curricular units 1st sem (enrolled)',
    'Curricular units 1st sem (evaluations)', 'Curricular units 1st sem (approved)',
    'Curricular units 1st sem (grade)', 'Curricular units 1st sem (without evaluations)',
]
SEM2 = [c.replace('1st', '2nd') for c in SEM1]        # about week 40: end of semester 2

# Kept OUT of every model: personal and family data the university should not act on.
# Notebook 03 measures what leaving them out costs. Some are used to check fairness.
PERSONAL = ['Gender', 'Marital status', 'Nacionality', 'International', 'Educational special needs']
FAMILY = ["Mother's qualification", "Father's qualification", "Mother's occupation", "Father's occupation"]
EXCLUDED = PERSONAL + FAMILY

STAGES = {
    'Week 0 (enrolment)': ENROLMENT,
    'Week 6 (fee deadline)': ENROLMENT + FEES,
    'Week 20 (end of semester 1)': ENROLMENT + FEES + SEM1,
    'Week 40 (end of semester 2)': ENROLMENT + FEES + SEM1 + SEM2,
}
MAIN_STAGE = 'Week 20 (end of semester 1)'

CATEGORICAL = ['Application mode', 'Course', 'Previous qualification',
               "Mother's qualification", "Father's qualification",
               "Mother's occupation", "Father's occupation"]

# Data-protection class of every column (used in the report and the app).
PROTECTION = {
    'Public (regional statistics)': ['Unemployment rate', 'Inflation rate', 'GDP'],
    'Internal (academic record)': ['Application mode', 'Application order', 'Course',
                                   'Daytime/evening attendance', 'Previous qualification'] + SEM1 + SEM2,
    'Confidential (personal and family)': ['Age at enrollment', 'Displaced', "Mother's qualification",
                                           "Father's qualification", "Mother's occupation",
                                           "Father's occupation", 'Gender', 'Marital status',
                                           'Nacionality', 'International'],
    'Restricted (financial and health)': ['Debtor', 'Tuition fees up to date', 'Scholarship holder',
                                          'Educational special needs'],
}


def make_preprocessor(features):
    cats = [c for c in features if c in CATEGORICAL]
    nums = [c for c in features if c not in CATEGORICAL]
    return ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=20), cats),
        ('num', StandardScaler(), nums),
    ])


def make_logistic(features):
    return Pipeline([
        ('prep', make_preprocessor(features)),
        ('model', LogisticRegression(max_iter=2000, class_weight='balanced')),
    ])


# ---------- Capacity-based metrics ----------

def precision_recall_at_k(y_true, scores, k):
    # Flag the k students with the highest risk. Of those, how many really dropped out
    # (precision), and what share of all dropouts did we reach (recall)?
    y_true = np.asarray(y_true)
    top = np.argsort(-np.asarray(scores), kind='stable')[:k]
    hits = int(y_true[top].sum())
    return hits / k, hits / max(int(y_true.sum()), 1), hits


def risk_bands(scores, slots=SLOTS):
    # High = the students who get a slot now. Medium = the next 2 x slots (watch list).
    order = np.argsort(-np.asarray(scores), kind='stable')
    rank = np.empty(len(order), dtype=int)
    rank[order] = np.arange(1, len(order) + 1)
    band = np.where(rank <= slots, 'High', np.where(rank <= 3 * slots, 'Medium', 'Low'))
    return rank, band


# ---------- Reasons a counsellor can read ----------
# Each reason is worded as a support need, never as a label on the student.

# Each column has a reason for a LOW value and one for a HIGH value (compared with the
# average training student). None means "no reason to show for that direction".
# 'any' is used for category codes and context columns.
REASONS = {
    'Tuition fees up to date': {'low': 'Fees not up to date: offer a financial support check-in', 'high': None},
    'Debtor': {'low': None, 'high': 'Outstanding payments: offer a financial support check-in'},
    'Scholarship holder': {'low': 'No scholarship: check eligibility for financial aid', 'high': None},
    'Age at enrollment': {'low': None, 'high': 'Mature student: may need flexible study support'},
    'Daytime/evening attendance': {'low': 'Evening timetable: may need flexible support', 'high': None},
    'Displaced': {'any': 'Housing situation linked with higher risk: check living arrangements'},
    'Application order': {'low': None, 'high': 'Course was a lower choice: check course fit'},
    'Application mode': {'any': 'Admission route linked with higher risk: offer a welcome check-in'},
    'Course': {'any': 'Course with higher dropout: offer programme mentoring'},
    'Previous qualification': {'any': 'Previous qualification route: offer study skills support'},
    'Unemployment rate': {'any': 'Regional economy at entry (context only)'},
    'Inflation rate': {'any': 'Regional economy at entry (context only)'},
    'GDP': {'any': 'Regional economy at entry (context only)'},
    'Curricular units 1st sem (approved)': {'low': 'Few semester 1 units passed: offer academic support', 'high': None},
    'Curricular units 1st sem (grade)': {'low': 'Low semester 1 grades: offer tutoring', 'high': None},
    'Curricular units 1st sem (evaluations)': {'low': 'Few semester 1 exams taken: check engagement',
                                               'high': 'Many semester 1 exam attempts: offer study skills support'},
    'Curricular units 1st sem (enrolled)': {'low': 'Light semester 1 course load: check study plan',
                                            'high': 'Heavy semester 1 course load: check study plan'},
    'Curricular units 1st sem (credited)': {'any': 'Credit transfer pattern: check study plan'},
    'Curricular units 1st sem (without evaluations)': {'low': None,
                                                       'high': 'Units with no exam taken in semester 1: check engagement'},
}
for _c in SEM2:
    _one = _c.replace('2nd', '1st')
    REASONS[_c] = {k: (v.replace('semester 1', 'semester 2') if v else None) for k, v in REASONS[_one].items()}


def reason_for(col, value, mean):
    options = REASONS.get(col, {})
    if 'any' in options:
        return options['any']
    return options.get('low' if value < mean else 'high')


def transformed(pipeline, X):
    Z = pipeline.named_steps['prep'].transform(X)
    return Z.toarray() if hasattr(Z, 'toarray') else Z


def feature_contributions(pipeline, X, baseline):
    # For logistic regression the risk score is a sum of one term per input column.
    # baseline = the average transformed training row, so each term says how much
    # this column raises (+) or lowers (-) risk compared with an average student.
    # Terms that come from the same original column (one-hot) are added back together.
    prep = pipeline.named_steps['prep']
    coef = pipeline.named_steps['model'].coef_[0]
    names = prep.get_feature_names_out()
    terms = (transformed(pipeline, X) - baseline) * coef
    out = pd.DataFrame(index=X.index)
    for col in X.columns:
        idx = [i for i, n in enumerate(names) if n.split('__', 1)[1] == col or n.split('__', 1)[1].startswith(col + '_')]
        out[col] = terms[:, idx].sum(axis=1)
    return out


def top_reasons(contrib_row, values_row, means, n=3):
    # The columns that raise this student's risk the most, as readable reasons.
    # A reason is shown only if its wording matches the student's actual value.
    pos = contrib_row[contrib_row > 0].sort_values(ascending=False)
    reasons = []
    for col in pos.index:
        text = reason_for(col, values_row[col], means[col])
        if text and text not in reasons:
            reasons.append(text)
        if len(reasons) == n:
            break
    return reasons
