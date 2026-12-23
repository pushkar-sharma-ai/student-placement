import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    precision_score, recall_score, f1_score
)

# -------------------- PAGE CONFIG & DESIGN --------------------
st.set_page_config(
    page_title="Student Placement Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #0b1020; color: #edf2ff; }
[data-testid="stSidebar"] { background: #111a2e; border-right: 1px solid #263451; }
.hero {
  padding: 30px; border-radius: 22px; margin-bottom: 22px;
  background: linear-gradient(115deg,#172c50 0%,#263b70 52%,#392b68 100%);
  border: 1px solid #405582;
}
.kicker { color:#a9c7ff; text-transform:uppercase; letter-spacing:2px; font-size:11px; font-weight:800; }
.hero h1 { font-family:'Space Grotesk',sans-serif; color:white; font-size:clamp(28px,4vw,43px); margin:8px 0 5px; }
.hero p { color:#d4def4; font-size:15px; margin:0; }
.metric-card { background:linear-gradient(145deg,#17243b,#121c30); border:1px solid #2c3e5e; border-radius:16px; padding:17px 19px; }
.metric-label { color:#9eafca; font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:1px; }
.metric-value { color:white; font-family:'Space Grotesk',sans-serif; font-size:27px; font-weight:700; margin-top:5px; }
.section-title { font-family:'Space Grotesk',sans-serif; font-size:23px; font-weight:700; color:#f5f7ff; margin:10px 0 4px; }
.muted { color:#a8b6ce; font-size:13px; }
.stButton>button, .stDownloadButton>button { border-radius:10px; border:1px solid #6a8fe0; font-weight:700; }
[data-testid="stDataFrame"] { border:1px solid #2b3b59; border-radius:12px; }
</style>
""", unsafe_allow_html=True)


def metric_card(label, value):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True
    )


# -------------------- LOAD THE PRE-INCLUDED DATASET --------------------
# Keep student_placement.csv in the same GitHub folder as this app.
@st.cache_data
def load_dataset():
    from pathlib import Path
    df = pd.read_csv(Path(__file__).parent / "student_placement.csv")
    return df
    


@st.cache_resource
def train_placement_model(data):
    df = data.copy()
    df.columns = df.columns.astype(str).str.strip().str.lower()

    expected = [
        "cgpa", "internships", "aptitude_score", "communication",
        "backlogs", "projects", "branch", "placed"
    ]
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(
            "Dataset columns missing: " + ", ".join(missing)
        )

    # Match the cleaning and preprocessing steps in the original notebook.
    df = df[expected].copy()
    df = df.drop_duplicates()

    df["cgpa"] = pd.to_numeric(df["cgpa"], errors="coerce")
    wrong_cgpa = df["cgpa"] > 10
    df.loc[wrong_cgpa, "cgpa"] = df.loc[wrong_cgpa, "cgpa"] / 10

    df["aptitude_score"] = pd.to_numeric(df["aptitude_score"], errors="coerce")
    df["aptitude_score"] = df["aptitude_score"].fillna(df["aptitude_score"].median())

    for col in ["internships", "backlogs", "projects"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["communication"] = df["communication"].astype("string").str.strip().str.capitalize()
    df["communication"] = df["communication"].replace("Avg", "Average")
    df["branch"] = df["branch"].astype("string").str.strip().str.upper()
    df["branch"] = df["branch"].replace({
        "C.S.E": "CSE", "C S E": "CSE", "MECH": "ME"
    })
    df["placed"] = df["placed"].astype("string").str.strip().str.capitalize()

    # Map communication and one-hot encode branch, as in the notebook.
    df["communication"] = df["communication"].map({
        "Poor": 0, "Average": 1, "Good": 2
    })
    df = pd.get_dummies(df, columns=["branch"], dtype=int)

    # Make sure prediction-time features match training-time features.
    df = df.dropna(subset=["placed", "communication"])
    df = df[df["placed"].isin(["Yes", "No"])]

    X = df.drop(columns="placed")
    y = df["placed"]

    if y.nunique() != 2 or y.value_counts().min() < 2:
        raise ValueError("The cleaned dataset must contain at least 2 examples of both Yes and No.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    member_1 = LogisticRegression()
    member_2 = KNeighborsClassifier(n_neighbors=7)
    member_3 = DecisionTreeClassifier(max_depth=4, random_state=42)

    model = VotingClassifier(
        estimators=[
            ("logistic", member_1),
            ("knn", member_2),
            ("tree", member_3)
        ],
        voting="soft"
    )
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)

    return {
        "data": df,
        "X": X,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "scaler": scaler,
        "model": model,
        "features": X.columns.tolist()
    }


# -------------------- SIDEBAR --------------------
with st.sidebar:
    st.markdown("## 🎓 Placement AI")
    st.caption("Student Placement Prediction")
    st.markdown("---")
    st.markdown("**Machine learning type**")
    st.write("Supervised Learning")
    st.write("Classification")
    st.write("Ensemble Learning")
    st.markdown("---")
    st.markdown("**Voting team**")
    st.write("• Logistic Regression")
    st.write("• K-Nearest Neighbors")
    st.write("• Decision Tree")
    st.caption("Combined with Soft Voting")
    st.markdown("---")
    st.caption("Dataset is loaded automatically from the project files.")


# -------------------- HEADER --------------------
st.markdown("""
<div class="hero">
  <div class="kicker">Machine Learning · Student Analytics</div>
  <h1>Student Placement Predictor</h1>
  <p>Explore student data, evaluate a soft-voting ensemble, and estimate placement outcomes.</p>
</div>
""", unsafe_allow_html=True)

try:
    raw_data = load_dataset()
    results = train_placement_model(raw_data)
except FileNotFoundError:
    st.error(
        "Dataset file not found. Add **student_placement.csv** to the same folder "
        "as **voting_app.py** in your GitHub repository."
    )
    st.stop()
except Exception as exc:
    st.error(f"Unable to prepare the dataset or train the model: {exc}")
    st.stop()

data = results["data"]
model = results["model"]
scaler = results["scaler"]
X_test = results["X_test"]
y_test = results["y_test"]
y_pred = results["y_pred"]

train_accuracy = accuracy_score(
    results["y_train"],
    model.predict(scaler.transform(results["X_train"]))
)
test_accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label="Yes", zero_division=0)
recall = recall_score(y_test, y_pred, pos_label="Yes", zero_division=0)
f1 = f1_score(y_test, y_pred, pos_label="Yes", zero_division=0)

# -------------------- KPI ROW --------------------
c1, c2, c3, c4 = st.columns(4)
with c1: metric_card("Dataset rows", f"{len(data):,}")
with c2: metric_card("Train accuracy", f"{train_accuracy:.1%}")
with c3: metric_card("Test accuracy", f"{test_accuracy:.1%}")
with c4: metric_card("Placement F1-score", f"{f1:.3f}")

overview_tab, explore_tab, evaluation_tab, predict_tab = st.tabs([
    "📊 Dataset Overview", "🔎 Explore Data", "🧠 Model Evaluation", "🎯 Predict a Student"
])

# -------------------- OVERVIEW --------------------
with overview_tab:
    st.markdown('<div class="section-title">Dataset snapshot</div>', unsafe_allow_html=True)
    st.markdown('<div class="muted">This dataset is already included with the app and loads automatically.</div>', unsafe_allow_html=True)

    left, right = st.columns([1.35, 1])
    with left:
        st.markdown("#### Dataset preview")
        st.dataframe(data.head(15), use_container_width=True, hide_index=True)
    with right:
        st.markdown("#### Placement distribution")
        counts = data["placed"].value_counts().reindex(["Yes", "No"]).fillna(0)
        fig, ax = plt.subplots(figsize=(5, 3.6))
        bars = ax.bar(counts.index, counts.values, color=["#42d6b0", "#7897ed"], width=.58)
        ax.set_ylabel("Students")
        ax.bar_label(bars, padding=4)
        ax.set_facecolor("#111a2e")
        fig.patch.set_facecolor("#111a2e")
        ax.tick_params(colors="#d7e0f2")
        ax.yaxis.label.set_color("#d7e0f2")
        for spine in ax.spines.values():
            spine.set_color("#344765")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown("#### Dataset information")
    info = pd.DataFrame({
        "Column": data.columns,
        "Data type": [str(t) for t in data.dtypes],
        "Missing values": data.isnull().sum().values
    })
    st.dataframe(info, use_container_width=True, hide_index=True)

# -------------------- EXPLORATORY ANALYSIS --------------------
with explore_tab:
    st.markdown('<div class="section-title">Explore student patterns</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### CGPA distribution by placement")
        fig, ax = plt.subplots(figsize=(6, 3.8))
        sns.histplot(data=data, x="cgpa", hue="placed", bins=12, kde=True, ax=ax)
        ax.set_facecolor("#111a2e")
        fig.patch.set_facecolor("#111a2e")
        ax.tick_params(colors="#d7e0f2")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col2:
        st.markdown("#### Average student metrics")
        numeric_cols = ["cgpa", "internships", "aptitude_score", "backlogs", "projects"]
        means = data.groupby("placed")[numeric_cols].mean().round(2)
        st.dataframe(means, use_container_width=True)
        fig, ax = plt.subplots(figsize=(6, 3.8))
        means[["cgpa", "aptitude_score"]].plot(kind="bar", ax=ax)
        ax.set_ylabel("Average")
        ax.set_facecolor("#111a2e")
        fig.patch.set_facecolor("#111a2e")
        ax.tick_params(colors="#d7e0f2")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown("#### Communication level vs placement")
    comm_table = pd.crosstab(data["communication"], data["placed"])
    comm_table.index = comm_table.index.map({0: "Poor", 1: "Average", 2: "Good"})
    st.dataframe(comm_table, use_container_width=True)

# -------------------- MODEL EVALUATION --------------------
with evaluation_tab:
    st.markdown('<div class="section-title">Soft Voting Classifier performance</div>', unsafe_allow_html=True)
    st.write("The ensemble combines probability predictions from Logistic Regression, KNN, and Decision Tree.")

    m1, m2, m3 = st.columns(3)
    with m1: metric_card("Precision · Yes", f"{precision:.3f}")
    with m2: metric_card("Recall · Yes", f"{recall:.3f}")
    with m3: metric_card("F1-score · Yes", f"{f1:.3f}")

    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
    left, right = st.columns([1, 1.15])
    with left:
        st.markdown("#### Confusion matrix")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=model.classes_, yticklabels=model.classes_, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:
        st.markdown("#### Classification report")
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

    st.markdown("#### Test-set predictions")
    test_results = X_test.reset_index(drop=True).copy()
    test_results["Actual placement"] = y_test.reset_index(drop=True)
    test_results["Predicted placement"] = y_pred
    test_results["Probability: Yes"] = model.predict_proba(
        scaler.transform(X_test)
    )[:, list(model.classes_).index("Yes")].round(3)
    st.dataframe(test_results, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download test predictions",
        test_results.to_csv(index=False).encode("utf-8"),
        file_name="placement_test_predictions.csv",
        mime="text/csv"
    )

# -------------------- NEW STUDENT PREDICTION --------------------
with predict_tab:
    st.markdown('<div class="section-title">Try a new student profile</div>', unsafe_allow_html=True)
    st.markdown('<div class="muted">Enter details to get a prediction from the trained ensemble.</div>', unsafe_allow_html=True)

    # Build input fields from the feature columns actually created from the CSV.
    branch_columns = [c for c in results["features"] if c.startswith("branch_")]
    known_branches = [c.replace("branch_", "") for c in branch_columns]
    if not known_branches:
        known_branches = ["CSE", "ECE", "ME"]

    with st.form("student_prediction_form"):
        a, b, c = st.columns(3)
        with a:
            cgpa = st.number_input("CGPA", min_value=0.0, max_value=10.0, value=7.8, step=0.1)
            internships = st.number_input("Internships", min_value=0, max_value=20, value=1)
            aptitude_score = st.number_input("Aptitude score", min_value=0.0, max_value=100.0, value=70.0)
        with b:
            communication_label = st.selectbox("Communication", ["Poor", "Average", "Good"])
            backlogs = st.number_input("Backlogs", min_value=0, max_value=20, value=0)
            projects = st.number_input("Projects", min_value=0, max_value=30, value=3)
        with c:
            branch = st.selectbox("Branch", known_branches)
            st.caption("Prediction uses patterns learned from the included dataset.")

        submit = st.form_submit_button("✨ Predict placement", use_container_width=True)

    if submit:
        new_student = pd.DataFrame([{
            "cgpa": cgpa,
            "internships": internships,
            "aptitude_score": aptitude_score,
            "communication": {"Poor": 0, "Average": 1, "Good": 2}[communication_label],
            "backlogs": backlogs,
            "projects": projects
        }])
        for branch_col in branch_columns:
            new_student[branch_col] = int(branch_col == f"branch_{branch}")

        # Align columns exactly to the training matrix.
        new_student = new_student.reindex(columns=results["features"], fill_value=0)
        new_scaled = scaler.transform(new_student)
        prediction = model.predict(new_scaled)[0]
        yes_index = list(model.classes_).index("Yes")
        probability_yes = model.predict_proba(new_scaled)[0][yes_index]

        st.markdown("---")
        if prediction == "Yes":
            st.success("Model prediction: Likely to be placed")
        else:
            st.warning("Model prediction: Not likely to be placed")

        p1, p2 = st.columns(2)
        with p1: metric_card("Predicted class", prediction)
        with p2: metric_card("Estimated placement probability", f"{probability_yes:.1%}")
        st.progress(float(probability_yes))
        st.caption("A model estimate only; it does not guarantee an actual placement outcome.")

st.markdown("---")
st.markdown(
    '<div class="muted" style="text-align:center;padding:8px 0 18px;">'
    'Student Placement Predictor · Supervised Learning · Classification · Soft Voting Ensemble'
    '</div>',
    unsafe_allow_html=True
)
