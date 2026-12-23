# Student Dropout Early Warning: Streamlit app for counsellors.
# Run with:  streamlit run app.py

import os
import pandas as pd
import streamlit as st
from pickle import load

from utils import (STAGES, MAIN_STAGE, SLOTS, CATEGORICAL, PROTECTION, EXCLUDED,
                   precision_recall_at_k, risk_bands, feature_contributions, top_reasons)

HERE = os.path.dirname(os.path.abspath(__file__))


def path(*parts):
    return os.path.join(HERE, *parts)


st.set_page_config(page_title='Student Dropout Early Warning', layout='wide')


@st.cache_resource
def load_models():
    return load(open(path('models', 'dropout_models.pkl'), 'rb'))


@st.cache_data
def load_csv(*parts):
    return pd.read_csv(path(*parts))


models = load_models()
train = load_csv('data', 'train.csv')
test = load_csv('data', 'test.csv')


def score(stage, df):
    m = models[stage]
    prob = m['pipeline'].predict_proba(df[m['features']])[:, 1]
    contrib = feature_contributions(m['pipeline'], df[m['features']], m['baseline'])
    X = df[m['features']]
    reasons = [top_reasons(contrib.iloc[i], X.iloc[i], m['means']) for i in range(len(df))]
    return prob, reasons


def build_list(df, stage, slots):
    prob, reasons = score(stage, df)
    rank, band = risk_bands(prob, slots)
    out = pd.DataFrame({
        'Rank': rank,
        'Student ID': df['Student ID'].values if 'Student ID' in df else [f'Row {i + 1}' for i in range(len(df))],
        'Risk band': band,
        'Risk score': prob.round(3),
        'Reason 1': [r[0] if len(r) > 0 else '' for r in reasons],
        'Reason 2': [r[1] if len(r) > 1 else '' for r in reasons],
        'Reason 3': [r[2] if len(r) > 2 else '' for r in reasons],
    })
    return out.sort_values('Rank'), prob


# ---------------- Sidebar ----------------
st.sidebar.title('Dropout Early Warning')
page = st.sidebar.radio('Go to', ['Risk list', 'Check one student', 'Model performance', 'Data and privacy'])
st.sidebar.markdown('---')
st.sidebar.caption('Case Study 21 · Machine Learning Fundamentals · '
                   'Paarshvi Vijoy · Roll No. 150096725188 · Cohort: Jeff Bezos')
st.sidebar.caption('For counsellors only. The list must not be shared with teaching staff or students.')


# ---------------- Page 1: ranked risk list ----------------
if page == 'Risk list':
    st.title('Ranked risk list')
    st.write('The students most likely to drop out come first. **High** = gets a counselling slot now, '
             '**Medium** = the next group to watch, **Low** = everyone else. Reasons are written as support needs.')

    c1, c2 = st.columns(2)
    stage = c1.selectbox('Point in the year', list(STAGES), index=list(STAGES).index(MAIN_STAGE))
    slots = c2.number_input('Counselling slots available', min_value=5, max_value=500, value=SLOTS, step=5)

    source = st.radio('Students to rank', ['Demo: 885 held-out test students', 'Upload a CSV'], horizontal=True)
    if source == 'Upload a CSV':
        st.caption('The CSV needs these columns: ' + ', '.join(models[stage]['features']))
        upload = st.file_uploader('CSV file', type='csv')
        if upload is None:
            st.stop()
        df = pd.read_csv(upload, encoding='utf-8-sig')
        missing = [c for c in models[stage]['features'] if c not in df.columns]
        if missing:
            st.error('Missing columns: ' + ', '.join(missing))
            st.stop()
    else:
        df = test

    risk_list, prob = build_list(df, stage, int(slots))
    high = (risk_list['Risk band'] == 'High').sum()
    medium = (risk_list['Risk band'] == 'Medium').sum()
    a, b, c = st.columns(3)
    a.metric('Students ranked', len(risk_list))
    b.metric('High (slot now)', int(high))
    c.metric('Medium (watch)', int(medium))

    if slots >= len(df):
        st.info(f'There are enough slots ({int(slots)}) for all {len(df)} students on this list, so everyone is High. '
                'The order still shows who to contact first.')

    if 'Dropout' in df:
        p, r, hits = precision_recall_at_k(df['Dropout'], prob, min(int(slots), len(df)))
        st.info(f'Demo check against real outcomes: {hits} of the {min(int(slots), len(df))} High students '
                f'really dropped out (precision {p:.0%}). They are {r:.0%} of all {int(df["Dropout"].sum())} dropouts.')

    bands = st.multiselect('Show bands', ['High', 'Medium', 'Low'], default=['High', 'Medium'])
    st.dataframe(risk_list[risk_list['Risk band'].isin(bands)], hide_index=True, width='stretch')
    st.download_button('Download the list (CSV)', risk_list.to_csv(index=False), 'risk_list.csv', 'text/csv')


# ---------------- Page 2: one student ----------------
# The form follows the student's first year in order. Each step only appears once that
# point in the year is reached. Less important or harder to find fields sit in a collapsed
# "optional" section, already filled in with a typical student.
STEP_LABELS = {
    'Week 0 (enrolment)': 'At enrolment',
    'Week 6 (fee deadline)': 'After the fee deadline',
    'Week 20 (end of semester 1)': 'After semester 1',
    'Week 40 (end of semester 2)': 'After semester 2',
}
# (title, when, main fields, optional fields)
STEPS = [
    ('Enrolment', 'week 0',
     ['Age at enrollment', 'Course', 'Scholarship holder'],
     ['Application mode', 'Application order', 'Previous qualification',
      'Daytime/evening attendance', 'Displaced']),
    ('Fees', 'week 6',
     ['Tuition fees up to date', 'Debtor'], []),
    ('Semester 1 results', 'week 20',
     ['Curricular units 1st sem (enrolled)', 'Curricular units 1st sem (approved)',
      'Curricular units 1st sem (credited)'],
     ['Curricular units 1st sem (grade)',
      'Curricular units 1st sem (evaluations)', 'Curricular units 1st sem (without evaluations)']),
    ('Semester 2 results', 'week 40',
     ['Curricular units 2nd sem (enrolled)', 'Curricular units 2nd sem (approved)',
      'Curricular units 2nd sem (credited)'],
     ['Curricular units 2nd sem (grade)',
      'Curricular units 2nd sem (evaluations)', 'Curricular units 2nd sem (without evaluations)']),
    ('Regional economy', 'context only, same for every student that year',
     [], ['Unemployment rate', 'Inflation rate', 'GDP']),
]
FRIENDLY = {
    'Age at enrollment': 'Age at enrolment',
    'Course': 'Course (code)',
    'Scholarship holder': 'Has a scholarship',
    'Application mode': 'Application route (code)',
    'Application order': 'Choice order (1 = first)',
    'Previous qualification': 'Previous qualification (code)',
    'Daytime/evening attendance': 'Timetable',
    'Displaced': 'Lives away from home',
    'Tuition fees up to date': 'Tuition fees paid up to date',
    'Debtor': 'Owes the university money',
    'Unemployment rate': 'Unemployment rate (%)',
    'Inflation rate': 'Inflation rate (%)',
    'GDP': 'GDP growth (%)',
}
for s, word in (('1st', '1'), ('2nd', '2')):
    FRIENDLY.update({
        f'Curricular units {s} sem (enrolled)': f'Units taken in semester {word}',
        f'Curricular units {s} sem (approved)': f'Units passed in semester {word}',
        f'Curricular units {s} sem (credited)': f'Units credited in semester {word}',
        f'Curricular units {s} sem (grade)': 'Average grade (0 to 20)',
        f'Curricular units {s} sem (evaluations)': 'Assessments taken',
        f'Curricular units {s} sem (without evaluations)': 'Units with no assessment',
    })


def field(container, f):
    """One input, with a plain label and a typical student as the default."""
    series = train[f]
    label = FRIENDLY.get(f, f)
    typical = series.mode()[0]
    if f == 'Daytime/evening attendance':
        pick = container.radio(label, ['Daytime', 'Evening'], index=0 if typical == 1 else 1, horizontal=True, key=f)
        return 1 if pick == 'Daytime' else 0
    if f in CATEGORICAL:
        options = sorted(series.unique().tolist())
        return container.selectbox(label, options, index=options.index(typical), key=f)
    if series.nunique() == 2:
        return int(container.toggle(label, value=bool(typical), key=f))
    if series.dtype.kind == 'f':
        return container.number_input(label, float(series.min()), float(series.max()),
                                      round(float(series.median()), 2), step=0.1, key=f)
    return container.number_input(label, int(series.min()), int(series.max()), int(series.median()), step=1, key=f)


if page == 'Check one student':
    st.title('Check one student')
    st.write('Fill in what you know so far. Anything left alone stays as a typical student.')

    stage = st.radio('How far into the year is the student?', list(STAGES),
                     index=list(STAGES).index(MAIN_STAGE), format_func=STEP_LABELS.get, horizontal=True)
    features = models[stage]['features']
    values = {}

    with st.form('one_student'):
        steps = [s for s in STEPS if any(f in features for f in s[2] + s[3])]
        number = 0
        for title, when, main, _ in steps:
            main = [f for f in main if f in features]
            if not main:
                continue
            number += 1
            with st.container(border=True):
                st.markdown(f'**{number}. {title}** · {when}')
                cols = st.columns(3)
                for i, f in enumerate(main):
                    values[f] = field(cols[i % 3], f)

        with st.expander('Optional details · already filled in with a typical student'):
            st.caption('Fill in the application route and previous qualification if you know them. '
                       'They change the score more than the other fields here.')
            for title, when, _, optional in steps:
                optional = [f for f in optional if f in features]
                if not optional:
                    continue
                st.markdown(f'**{title}** · {when}')
                cols = st.columns(3)
                for i, f in enumerate(optional):
                    values[f] = field(cols[i % 3], f)

        submitted = st.form_submit_button('Check risk', type='primary')

    if submitted:
        for s, word in (('1st', '1'), ('2nd', '2')):
            taken, passed = f'Curricular units {s} sem (enrolled)', f'Curricular units {s} sem (approved)'
            if taken in values and values[passed] > values[taken]:
                st.warning(f'Units passed in semester {word} is more than units taken. Please check.')
        one = pd.DataFrame([values])[features]
        prob, reasons = score(stage, one)
        test_prob, _ = score(stage, test)
        rank = int((test_prob > prob[0]).sum()) + 1
        band = 'High' if rank <= SLOTS else 'Medium' if rank <= 3 * SLOTS else 'Low'
        with st.container(border=True):
            a, b, c = st.columns(3)
            a.metric('Risk band (50 slots)', band)
            b.metric('Rank among 885 students', rank)
            c.metric('Risk score', f'{prob[0]:.2f}')
            if reasons[0]:
                st.markdown('**Why, and what support to offer**')
                for r in reasons[0]:
                    st.write('• ' + r)
            else:
                st.write('Nothing raises this student above an average student.')
        st.caption('The score ranks students. It is not a promise that this student will drop out, '
                   'and it must never be used to penalise anyone.')


# ---------------- Page 3: performance ----------------
elif page == 'Model performance':
    st.title('How well does it work?')
    st.write('Tested on 885 students the model never saw. 284 of them dropped out.')

    st.subheader('Precision and recall at k')
    st.image(path('results', 'figures', '08_precision_recall_at_k.png'))

    st.subheader('Early vs late detection')
    st.dataframe(load_csv('results', 'early_vs_late.csv').round(3), hide_index=True, width='stretch')
    st.image(path('results', 'figures', '09_early_vs_late.png'))

    st.subheader('Model comparison')
    comp = load_csv('results', 'model_comparison.csv')
    pick = st.selectbox('Point in the year', list(STAGES), index=list(STAGES).index(MAIN_STAGE))
    st.dataframe(comp[comp['Stage'] == pick].drop(columns='Stage').round(3), hide_index=True, width='stretch')
    st.write('Chosen: **logistic regression**. It is as good as the tree models within the spread of '
             'cross-validation, and its reasons can be explained to a counsellor.')

    st.subheader('Fairness check (top 150)')
    st.dataframe(load_csv('results', 'fairness.csv').round(3), hide_index=True, width='stretch')
    st.warning('Younger students (17-20) who drop out are reached less often than older ones. '
               'Counsellors should not treat a Low band as proof that a young student is fine.')


# ---------------- Page 4: data and privacy ----------------
else:
    st.title('Data and privacy')
    st.write('Dataset: *Predict students\' dropout and academic success* (Kaggle, CC0), 4,424 students, '
             'about 1 in 3 dropped out.')
    a, b = st.columns(2)
    a.image(path('results', 'figures', '01_target.png'))
    b.image(path('results', 'figures', '04_sem1_units.png'))
    st.image(path('results', 'figures', '02_rates_by_feature.png'))

    st.subheader('Data-protection classes')
    rows = [(c, level, 'No' if c in EXCLUDED else 'Yes') for level, cs in PROTECTION.items() for c in cs]
    st.dataframe(pd.DataFrame(rows, columns=['Feature', 'Protection class', 'Used by the model']),
                 hide_index=True, width='stretch')
    st.subheader('What leaving data out costs')
    st.dataframe(load_csv('results', 'privacy_ablation.csv').round(3), hide_index=True, width='stretch')
