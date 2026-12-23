"""Streamlit inference and exploration dashboard for campus sports activity."""

import os
import pickle

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from sports_data import create_features, load_observations, project_data_path


st.set_page_config(
    page_title="Campus Sports | Activity Insights",
    page_icon="🏟️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Apply a consistent color system to the page, sidebar, charts, and cards.
st.markdown(
    """
    <style>
    :root {
        --ink: #172a3a;
        --muted: #607484;
        --teal: #0f766e;
        --mint: #d7f3e8;
        --paper: #f5f8f7;
    }
    .stApp { background: var(--paper); color: var(--ink); }
    html, body, [class*="css"] { font-family: 'Segoe UI', Arial, sans-serif; }
    section[data-testid="stMain"] {
        background: var(--paper);
        color: var(--ink);
    }
    section[data-testid="stMain"] h1,
    section[data-testid="stMain"] h2,
    section[data-testid="stMain"] h3,
    section[data-testid="stMain"] p,
    section[data-testid="stMain"] label,
    section[data-testid="stMain"] li,
    section[data-testid="stMain"] [data-testid="stCaptionContainer"],
    section[data-testid="stMain"] [data-testid="stMetricLabel"],
    section[data-testid="stMain"] [data-testid="stMetricValue"] {
        color: var(--ink) !important;
    }
    section[data-testid="stMain"] h1,
    section[data-testid="stMain"] h2,
    section[data-testid="stMain"] h3 {
        font-family: 'Segoe UI', Arial, sans-serif;
    }
    [data-testid="stSidebar"] { background: #102b3a; }
    [data-testid="stSidebar"] * { color: #eef7f4; }
    [data-testid="stSidebar"] [data-baseweb="select"] div { color: #172a3a; }
    [data-testid="stSidebar"] input { color: #172a3a; }
    .hero {
        padding: 2rem 2.2rem;
        border-radius: 22px;
        background: linear-gradient(115deg, #102b3a 0%, #145b60 58%, #1c8b78 100%);
        color: #f5fffb;
        margin: 0.4rem 0 1.5rem 0;
        box-shadow: 0 14px 36px rgba(16, 43, 58, 0.16);
    }
    section[data-testid="stMain"] .hero h1 {
        color: #ffffff !important; font-size: 2.25rem; margin: 0.3rem 0;
    }
    section[data-testid="stMain"] .hero p {
        color: #d3eee7 !important; font-size: 1rem; margin: 0.25rem 0;
    }
    .eyebrow {
        text-transform: uppercase; letter-spacing: 0.14em;
        font-weight: 700; font-size: 0.72rem; color: #a9e3d2 !important;
    }
    .section-label {
        color: var(--muted) !important; font-weight: 600; font-size: 0.84rem;
        text-transform: uppercase; letter-spacing: 0.09em;
    }
    div[data-testid="stMetric"] {
        background: #ffffff; border: 1px solid #e1ebe7;
        padding: 1rem 1.1rem; border-radius: 16px;
        box-shadow: 0 5px 16px rgba(20, 54, 60, 0.04);
    }
    div[data-testid="stMetricLabel"],
    div[data-testid="stMetricLabel"] *,
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] * {
        color: #123b43 !important;
    }
    div[data-testid="stMetricLabel"] * { color: #607484 !important; }
    div[data-testid="stMetricValue"] * {
        font-size: clamp(1.25rem, 2vw, 1.9rem);
    }
    div[data-testid="stTabs"] button { font-weight: 600; }
    section[data-testid="stMain"] button[role="tab"] {
        color: #405667 !important;
    }
    section[data-testid="stMain"] button[role="tab"][aria-selected="true"] {
        color: #0f766e !important;
    }
    section[data-testid="stMain"] div[data-testid="stAlert"] {
        border-radius: 12px;
    }
    section[data-testid="stMain"] div[data-testid="stAlert"] *,
    section[data-testid="stMain"] div[data-testid="stAlert"] p,
    section[data-testid="stMain"] div[data-testid="stAlert"] code {
        color: #493a18 !important;
    }
    .sidebar-note {
        border: 1px solid rgba(220, 245, 237, 0.2);
        border-radius: 14px; padding: 0.9rem; margin-top: 1rem;
        background: rgba(255, 255, 255, 0.06); color: #d7e9e5;
        font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def get_observations(file_path):
    """Cache source data between Streamlit reruns."""
    return load_observations(file_path)


@st.cache_resource
def get_trained_artifact(file_path, modified_time):
    """Load already-trained pipelines and metrics; this function never trains."""
    # Only load a pickle that was generated locally by the project's notebook.
    with open(file_path, "rb") as artifact_file:
        artifact = pickle.load(artifact_file)

    required_keys = ["metadata", "models"]
    for key in required_keys:
        if key not in artifact:
            raise ValueError("The saved model artifact is missing: " + key)
    if artifact["metadata"].get("format_version") != 2:
        raise ValueError("The model artifact version is not supported.")
    if len(artifact["models"]) == 0:
        raise ValueError("The saved model artifact contains no trained models.")
    return artifact


# The app can show data insights even before a user has trained models.
data_path = project_data_path("uet_peshawar_sports_observations.csv")
observations = get_observations(data_path)
slot_order = observations["time_slot"].drop_duplicates().tolist()
artifact_path = project_data_path("sports_models.pkl")
artifact = None
artifact_problem = None

if not os.path.exists(artifact_path):
    artifact_problem = (
        "No trained model artifact was found. Run the cells in "
        "`sports_model_training.ipynb` through the save step, then refresh "
        "this page."
    )
else:
    try:
        artifact = get_trained_artifact(
            artifact_path,
            os.path.getmtime(artifact_path),
        )
    except (OSError, EOFError, pickle.UnpicklingError, ValueError, KeyError) as error:
        artifact_problem = "Could not load the saved model artifact: " + str(error)

# Create the page header and key dataset facts.
st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">Campus recreation · UET Peshawar</div>
        <h1>Sports activity, at a glance.</h1>
        <p>Explore observed campus patterns and estimate the activity most
        likely to happen in a time slot.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if artifact_problem:
    st.warning(artifact_problem)

total_days = pd.to_datetime(observations["date"]).nunique()
total_activities = observations["dominant_activity"].nunique()
period_start = pd.to_datetime(observations["date"]).min()
period_end = pd.to_datetime(observations["date"]).max()
period_label = (
    period_start.strftime("%b")
    + "–"
    + period_end.strftime("%b")
    + " '"
    + period_end.strftime("%y")
)

metric_columns = st.columns(4)
metric_columns[0].metric("Field observations", len(observations))
metric_columns[1].metric("Days recorded", total_days)
metric_columns[2].metric("Activities", total_activities)
metric_columns[3].metric(
    "Observation period",
    period_label,
)

overview_tab, model_tab, prediction_tab, data_tab = st.tabs(
    ["Overview", "Model performance", "Activity estimator", "Data"]
)

with overview_tab:
    st.markdown('<div class="section-label">What is happening?</div>', unsafe_allow_html=True)
    chart_column, slot_column = st.columns([1, 1.25], gap="large")

    with chart_column:
        st.subheader("Activity mix")
        activity_counts = (
            observations["dominant_activity"]
            .value_counts()
            .rename_axis("Activity")
            .reset_index(name="Observations")
            .sort_values("Observations")
        )
        figure, axis = plt.subplots(figsize=(7, 4.7))
        axis.barh(
            activity_counts["Activity"],
            activity_counts["Observations"],
            color="#16877b",
            height=0.66,
        )
        axis.set_xlabel("Observations", color="#607484")
        axis.set_ylabel("")
        axis.set_title("Recorded activities", loc="left", fontweight="bold", pad=14)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_visible(False)
        axis.spines["bottom"].set_color("#dce7e3")
        axis.tick_params(axis="y", length=0, colors="#304858")
        axis.tick_params(axis="x", colors="#607484")
        axis.grid(axis="x", color="#e8efec", linewidth=0.8)
        axis.set_axisbelow(True)
        figure.patch.set_facecolor("#ffffff")
        axis.set_facecolor("#ffffff")
        figure.tight_layout()
        st.pyplot(figure, use_container_width=True)
        plt.close(figure)

    with slot_column:
        st.subheader("Activity by time slot")
        slot_counts = pd.crosstab(
            observations["time_slot"],
            observations["dominant_activity"],
        ).reindex(slot_order)
        figure, axis = plt.subplots(figsize=(8, 4.7))
        sns.heatmap(
            slot_counts,
            annot=True,
            fmt="d",
            cmap=sns.light_palette("#16877b", as_cmap=True),
            linewidths=1,
            linecolor="#ffffff",
            cbar=False,
            annot_kws={"size": 9},
            ax=axis,
        )
        axis.set_title("Observed frequency", loc="left", fontweight="bold", pad=14)
        axis.set_xlabel("")
        axis.set_ylabel("")
        axis.tick_params(axis="x", rotation=25, colors="#304858")
        axis.tick_params(axis="y", rotation=0, colors="#304858")
        figure.patch.set_facecolor("#ffffff")
        axis.set_facecolor("#ffffff")
        figure.tight_layout()
        st.pyplot(figure, use_container_width=True)
        plt.close(figure)

    st.caption(
        "Each observation records the dominant activity, not individual "
        "participants. Counts are aggregate headcounts only."
    )

with model_tab:
    st.markdown('<div class="section-label">Synthetic data model check</div>', unsafe_allow_html=True)
    st.subheader("Compare trained classifiers")
    if artifact is None:
        st.info(
            "Model scores and confusion matrices will appear here after the "
            "training notebook saves `sports_models.pkl`."
        )
    else:
        metadata = artifact["metadata"]
        model_results = artifact["models"]
        st.caption(
            "Trained on "
            + str(metadata["training_rows"])
            + " synthetic rows and scored on "
            + str(metadata["test_rows"])
            + " held-out synthetic rows."
        )
        score_columns = st.columns(len(model_results))
        for index, model_name in enumerate(model_results):
            model_result = model_results[model_name]
            score_columns[index].metric(
                model_name,
                "{:.1%}".format(model_result["accuracy"]),
                "Weighted F1 {:.1%}".format(model_result["weighted_f1"]),
            )

        selected_model_name = st.selectbox(
            "Confusion matrix",
            list(model_results.keys()),
            key="confusion_model",
        )
        selected_result = model_results[selected_model_name]
        figure, axis = plt.subplots(figsize=(8, 5.5))
        sns.heatmap(
            selected_result["confusion_matrix"],
            annot=True,
            fmt="d",
            cmap=sns.light_palette("#16877b", as_cmap=True),
            linewidths=1,
            linecolor="#ffffff",
            xticklabels=selected_result["activity_labels"],
            yticklabels=selected_result["activity_labels"],
            cbar=False,
            ax=axis,
        )
        axis.set_title(
            selected_model_name + " · actual vs predicted",
            loc="left",
            fontweight="bold",
            pad=14,
        )
        axis.set_xlabel("Predicted activity")
        axis.set_ylabel("Actual activity")
        axis.tick_params(axis="x", rotation=30)
        figure.patch.set_facecolor("#ffffff")
        axis.set_facecolor("#ffffff")
        figure.tight_layout()
        st.pyplot(figure, use_container_width=True)
        plt.close(figure)
        st.caption(
            "Accuracy is the share of correct predictions. Weighted F1 balances "
            "precision and recall while accounting for activity frequency."
        )

with prediction_tab:
    st.markdown('<div class="section-label">Use a saved model</div>', unsafe_allow_html=True)
    st.subheader("Estimate an activity")
    st.write(
        "Choose the date, recreation area, daylight slot, and expected "
        "headcount to get a model estimate."
    )
    if artifact is None:
        st.info("Train and save the models in the notebook to enable estimates.")
    else:
        model_names = list(artifact["models"].keys())
        chosen_model = st.selectbox(
            "Model",
            model_names,
            key="prediction_model",
        )
        with st.form("activity_prediction_form"):
            input_column_one, input_column_two = st.columns(2)
            with input_column_one:
                prediction_date = st.date_input("Date")
                prediction_slot = st.selectbox(
                    "Time slot",
                    slot_order,
                )
            with input_column_two:
                prediction_ground = st.selectbox(
                    "Ground",
                    sorted(observations["ground_code"].unique()),
                )
                max_count = max(int(observations["student_count"].max()) * 2, 1)
                prediction_count = st.number_input(
                    "Expected people count",
                    min_value=0,
                    max_value=max_count,
                    value=int(observations["student_count"].median()),
                    step=1,
                )
            submitted = st.form_submit_button(
                "Estimate activity",
                type="primary",
                use_container_width=True,
            )

        if submitted:
            input_data = pd.DataFrame(
                [
                    {
                        "date": prediction_date.strftime("%Y-%m-%d"),
                        "time_slot": prediction_slot,
                        "ground_code": prediction_ground,
                        "student_count": prediction_count,
                    }
                ]
            )
            input_features = create_features(input_data)
            input_features = pd.get_dummies(input_features)
            input_features = input_features.reindex(
                columns=artifact["feature_columns"],
                fill_value=0,
            )
            trained_model = artifact["models"][chosen_model]["model"]
            predicted_activity = trained_model.predict(input_features)[0]
            st.success("Most likely activity: " + str(predicted_activity))
            st.caption(
                "This estimate is based on the provided observations and is "
                "not a guarantee of actual activity."
            )

with data_tab:
    st.markdown('<div class="section-label">Recorded observations</div>', unsafe_allow_html=True)
    st.subheader("Dataset")
    st.write(
        "The supplied field log covers three daylight time slots per day. "
        "Synthetic rows are not shown here as real-world observations."
    )
    ordered_observations = observations.copy()
    ordered_observations["time_slot"] = pd.Categorical(
        ordered_observations["time_slot"],
        categories=slot_order,
        ordered=True,
    )
    ordered_observations = ordered_observations.sort_values(
        ["date", "time_slot"]
    )
    st.dataframe(ordered_observations, use_container_width=True, hide_index=True)
    if artifact is not None:
        st.caption(
            "Models were trained using "
            + str(artifact["metadata"]["training_rows"])
            + " synthetic rows. The table above remains the original collected data."
        )
