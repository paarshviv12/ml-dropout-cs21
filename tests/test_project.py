# Checks for the shared code, the saved models and the saved results.
# Run from the project folder:  python -m pytest -q

import os
import sys
import pickle

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import (STAGES, MAIN_STAGE, SLOTS, EXCLUDED, PROTECTION, REASONS,
                   load_data, precision_recall_at_k, risk_bands,
                   feature_contributions, top_reasons, reason_for)


@pytest.fixture(scope='module')
def saved():
    return pickle.load(open('models/dropout_models.pkl', 'rb'))


@pytest.fixture(scope='module')
def test_set():
    return pd.read_csv('data/test.csv')


def test_data_loads_cleanly():
    data = load_data()
    assert data.shape == (4424, 37)
    assert data.isnull().sum().sum() == 0
    assert data['Dropout'].sum() == 1421


def test_precision_recall_at_k_by_hand():
    y = [1, 0, 1, 0, 0, 1]
    scores = [0.9, 0.8, 0.7, 0.2, 0.1, 0.05]
    # top 3 = rows 0, 1, 2 -> two real dropouts out of 3; 2 of all 3 dropouts reached
    p, r, hits = precision_recall_at_k(y, scores, 3)
    assert hits == 2 and p == pytest.approx(2 / 3) and r == pytest.approx(2 / 3)


def test_risk_bands_follow_capacity():
    scores = np.linspace(1, 0, 20)
    rank, band = risk_bands(scores, slots=3)
    assert list(rank[:4]) == [1, 2, 3, 4]
    assert (band == 'High').sum() == 3
    assert (band == 'Medium').sum() == 6
    assert (band == 'Low').sum() == 11


def test_every_stage_adds_features_and_excludes_personal_data():
    previous = set()
    for features in STAGES.values():
        assert previous < set(features)
        assert not set(features) & set(EXCLUDED)
        previous = set(features)


def test_every_column_has_a_protection_class():
    data = load_data()
    classified = [c for cols in PROTECTION.values() for c in cols]
    assert len(classified) == len(set(classified))
    assert set(classified) == set(data.columns) - {'Student ID', 'Target', 'Dropout'}


def test_every_model_feature_has_reason_text():
    for features in STAGES.values():
        for f in features:
            assert f in REASONS


def test_saved_model_reproduces_reported_result(saved, test_set):
    m = saved[MAIN_STAGE]
    prob = m['pipeline'].predict_proba(test_set[m['features']])[:, 1]
    p, r, hits = precision_recall_at_k(test_set['Dropout'], prob, SLOTS)
    reported = pd.read_csv('results/early_vs_late.csv').set_index('Stage')
    assert hits == reported.loc[MAIN_STAGE, 'Dropouts in top 50']


def test_reasons_match_the_students_values(saved, test_set):
    m = saved[MAIN_STAGE]
    X = test_set[m['features']]
    contrib = feature_contributions(m['pipeline'], X, m['baseline'])
    for i in range(len(X)):
        for text in top_reasons(contrib.iloc[i], X.iloc[i], m['means']):
            cols = [c for c in m['features'] if text in REASONS[c].values()]
            assert any(reason_for(c, X.iloc[i][c], m['means'][c]) == text for c in cols)


def test_contributions_add_up_to_the_model_score(saved, test_set):
    # Logistic regression: log-odds = intercept + sum of terms. Our terms are measured
    # from the average student, so they must add up to (log-odds - average log-odds).
    m = saved[MAIN_STAGE]
    X = test_set[m['features']].head(30)
    contrib = feature_contributions(m['pipeline'], X, m['baseline'])
    lr = m['pipeline'].named_steps['model']
    prob = m['pipeline'].predict_proba(X)[:, 1]
    log_odds = np.log(prob / (1 - prob))
    avg = lr.intercept_[0] + float(np.dot(m['baseline'], lr.coef_[0]))
    assert np.allclose(contrib.sum(axis=1).values, log_odds - avg, atol=1e-6)


def test_a_student_with_no_risky_values_gets_no_wrong_reason():
    assert reason_for('Tuition fees up to date', 1, 0.88) is None
    assert reason_for('Daytime/evening attendance', 1, 0.89) is None
    assert reason_for('Daytime/evening attendance', 0, 0.89).startswith('Evening')


def test_app_pages_and_every_stage_run_without_errors():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(os.path.abspath('app.py'), default_timeout=60).run()
    for page in ['Risk list', 'Model performance', 'Data and privacy', 'Check one student']:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception
    for stage in STAGES:
        app.main.radio[0].set_value(stage).run()
        assert not app.exception
        app.button[0].click().run()
        assert not app.exception
        assert len(app.metric) == 3
