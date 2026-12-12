"""
Medical Insurance Cost Predictor: Streamlit dashboard
Run locally:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Insurance Cost Predictor", page_icon="🩺", layout="wide")

DATA_URL = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
NUM_COLS = ["age", "bmi", "children"]
CAT_COLS = ["sex", "smoker", "region"]
SEED = 42


# ---------- data & model ----------
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("data/insurance.csv")
    except FileNotFoundError:
        df = pd.read_csv(DATA_URL)
    return df.drop_duplicates().reset_index(drop=True)


@st.cache_resource
def train_model(df):
    """Train the tuned Random Forest from the notebook (best GridSearchCV params)."""
    X, y = df.drop(columns="charges"), df["charges"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    pipe = Pipeline([
        ("prep", ColumnTransformer([
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CAT_COLS),
        ])),
        ("model", RandomForestRegressor(n_estimators=200, max_depth=4, min_samples_leaf=10,
                                        random_state=SEED, n_jobs=-1)),
    ])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    metrics = {
        "R²": r2_score(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "MAE": mean_absolute_error(y_test, pred),
    }
    explainer = shap.TreeExplainer(pipe.named_steps["model"])
    test_df = X_test.assign(actual=y_test.values, predicted=pred)
    return pipe, explainer, metrics, test_df


def nice_name(f):
    return (f.replace("num__", "").replace("cat__", "").replace("_yes", " = yes")
             .replace("sex_male", "sex = male").replace("region_", "region = "))


df = load_data()
model, explainer, metrics, test_df = train_model(df)
feat_names = [nice_name(f) for f in model.named_steps["prep"].get_feature_names_out()]

# ---------- sidebar inputs ----------
st.sidebar.header("👤 Enter your details")
age = st.sidebar.slider("Age", 18, 64, 35)
sex = st.sidebar.radio("Sex", ["female", "male"], horizontal=True)
height = st.sidebar.number_input("Height (cm)", 140, 210, 168)
weight = st.sidebar.number_input("Weight (kg)", 40, 200, 75)
bmi = round(weight / (height / 100) ** 2, 1)
st.sidebar.caption(f"BMI: **{bmi}**" + ("  (obese range)" if bmi >= 30 else ""))
children = st.sidebar.slider("Children", 0, 5, 0)
smoker = st.sidebar.radio("Smoker", ["no", "yes"], horizontal=True)
region = st.sidebar.selectbox("Region (US)", ["northeast", "northwest", "southeast", "southwest"])

person = pd.DataFrame([dict(age=age, sex=sex, bmi=bmi, children=children, smoker=smoker, region=region)])
prediction = model.predict(person)[0]

# ---------- header ----------
st.title("🩺 Medical Insurance Cost Predictor")
st.caption("Random Forest model trained on 1,337 US insurance records · explained with SHAP")

tab_pred, tab_explore, tab_model = st.tabs(["💰 Prediction", "📊 Explore the data", "🧪 Model performance"])

# ---------- tab 1: prediction ----------
with tab_pred:
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted annual charges", f"${prediction:,.0f}")
    pct = (df["charges"] < prediction).mean() * 100
    c2.metric("Higher than", f"{pct:.0f}% of people")
    c3.metric("Dataset median", f"${df['charges'].median():,.0f}")

    st.subheader("🔄 What-if scenarios")
    scenarios = {"Current": person.iloc[0].to_dict()}
    if smoker == "yes":
        scenarios["Quit smoking"] = {**scenarios["Current"], "smoker": "no"}
    if bmi >= 25:
        scenarios["BMI → 24"] = {**scenarios["Current"], "bmi": 24.0}
    scenarios["10 years older"] = {**scenarios["Current"], "age": min(age + 10, 64)}
    sc = pd.DataFrame(scenarios.values(), index=scenarios.keys())
    sc["predicted"] = model.predict(sc)
    fig = px.bar(sc.reset_index(), x="index", y="predicted", text_auto="$,.0f",
                 labels={"index": "", "predicted": "Predicted charges ($)"},
                 color="index", color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_layout(showlegend=False, height=350)
    st.plotly_chart(fig, width="stretch")

    st.subheader("🔍 Why this prediction?")
    x_t = model.named_steps["prep"].transform(person)
    sv = explainer.shap_values(x_t)[0]
    base = float(np.ravel(explainer.expected_value)[0])
    contrib = pd.DataFrame({"feature": feat_names, "impact": sv}).sort_values("impact", key=abs)
    wf = go.Figure(go.Waterfall(
        orientation="h", y=["Average person"] + contrib["feature"].tolist() + ["Your prediction"],
        x=[base] + contrib["impact"].tolist() + [0],
        measure=["absolute"] + ["relative"] * len(contrib) + ["total"],
        text=[f"${base:,.0f}"] + [f"{v:+,.0f}" for v in contrib["impact"]] + [f"${prediction:,.0f}"],
        increasing={"marker": {"color": "#e4572e"}}, decreasing={"marker": {"color": "#29b36b"}},
        totals={"marker": {"color": "#4a6fa5"}}))
    wf.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Charges ($)")
    st.plotly_chart(wf, width="stretch")
    st.caption("Red bars push the cost up and green bars push it down, relative to the average prediction (SHAP values).")

# ---------- tab 2: explore ----------
with tab_explore:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Records", f"{len(df):,}")
    k2.metric("Avg charges", f"${df['charges'].mean():,.0f}")
    k3.metric("Smokers", f"{(df['smoker'] == 'yes').mean():.0%}")
    k4.metric("Smoker / non-smoker cost", f"{df.groupby('smoker')['charges'].mean().pipe(lambda s: s['yes'] / s['no']):.1f}×")

    color_by = st.radio("Colour points by", ["smoker", "sex", "region"], horizontal=True)
    a, b = st.columns(2)
    a.plotly_chart(px.scatter(df, x="age", y="charges", color=color_by, opacity=0.6,
                              title="Age vs charges"), width="stretch")
    b.plotly_chart(px.scatter(df, x="bmi", y="charges", color=color_by, opacity=0.6,
                              title="BMI vs charges").add_vline(x=30, line_dash="dash", line_color="grey"),
                   width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(px.box(df, x="smoker", y="charges", color="sex", title="Charges by smoking status & sex"),
                   width="stretch")
    b.plotly_chart(px.histogram(df, x="charges", nbins=50, color="smoker", barmode="overlay",
                                title="Distribution of charges"), width="stretch")
    with st.expander("See raw data"):
        st.dataframe(df, width="stretch")

# ---------- tab 3: model ----------
with tab_model:
    m1, m2, m3 = st.columns(3)
    m1.metric("Test R²", f"{metrics['R²']:.3f}")
    m2.metric("RMSE", f"${metrics['RMSE']:,.0f}")
    m3.metric("MAE", f"${metrics['MAE']:,.0f}")

    a, b = st.columns(2)
    fig = px.scatter(test_df, x="actual", y="predicted", color="smoker", opacity=0.7,
                     title="Actual vs predicted (test set)")
    mx = max(test_df["actual"].max(), test_df["predicted"].max())
    fig.add_shape(type="line", x0=0, y0=0, x1=mx, y1=mx, line=dict(dash="dash", color="grey"))
    a.plotly_chart(fig, width="stretch")

    imp = pd.DataFrame({"feature": feat_names,
                        "importance": model.named_steps["model"].feature_importances_}).sort_values("importance")
    b.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h", title="Feature importance"),
                   width="stretch")
    st.info("Model: Random Forest (200 trees, max depth 4, min 10 samples per leaf), tuned with 5-fold GridSearchCV. "
            "Full analysis in `insurance_cost_prediction.ipynb`.")

st.sidebar.markdown("---")
st.sidebar.caption("⚠️ Portfolio demo on a public US dataset, not a real insurance quote.")
