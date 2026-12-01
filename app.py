from __future__ import annotations

import pandas as pd
import streamlit as st

from threat_model import FEATURES, train_model, predict_threat

st.set_page_config(
    page_title="Vehicle Threat Monitor",
    page_icon="🚘",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: #0b1220; color: #e7eefb; }
    [data-testid="stSidebar"] { background: #111b2d; }
    .hero { padding: 1.35rem 1.6rem; border: 1px solid #263750;
        border-radius: 16px; background: linear-gradient(120deg,#14243b,#101a2b); }
    .hero h1 { margin: 0; color: #f3f7ff; font-size: 2rem; }
    .hero p { color: #a9bad1; margin: .55rem 0 0; }
    .notice { padding: .8rem 1rem; border-radius: 10px;
        background: #202b3b; border-left: 4px solid #45c3a5; color: #d7e3f2; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return train_model(samples_per_class=500, random_state=42)


model, test_accuracy, training_data = load_model()
class_names = list(model.classes_)

st.markdown(
    """
    <div class="hero">
      <h1>Vehicle Network Threat Monitor</h1>
      <p>Explore simulated network telemetry and identify patterns that resemble
      common threat scenarios using a Random Forest classifier.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("")
st.markdown(
    '<div class="notice"><b>Simulation only:</b> All records are synthetic. '
    'This educational demo is not connected to a vehicle, does not inspect live '
    'traffic, and is not suitable for safety or security decisions.</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Model snapshot")
    st.metric("Synthetic holdout accuracy", f"{test_accuracy:.1%}")
    st.caption(
        "Measured on a held-out split from the same synthetic generator; "
        "not a real-world performance estimate."
    )
    st.divider()
    st.caption("Model: Random Forest · 4 simulated classes")
    st.caption(f"Training examples: {len(training_data):,}")

overview_tab, analyze_tab, data_tab = st.tabs(
    ["Overview", "Analyze telemetry", "Synthetic dataset"]
)

with overview_tab:
    st.subheader("What this demo looks for")
    st.write(
        "The model compares nine descriptive metrics—such as message rate, "
        "bus load, timing variation, and payload diversity—against simulated "
        "patterns. Predictions are indicators for exploration, not proof of an attack."
    )
    descriptions = {
        "Normal": "Telemetry within the simulated baseline ranges.",
        "Flooding": "Unusually dense message activity and high simulated bus load.",
        "Spoofing": "Repeated or unusually concentrated identifier/payload patterns.",
        "Replay": "Low payload variation and repeated-looking telemetry sequences.",
    }
    cols = st.columns(4)
    for col, label in zip(cols, class_names):
        col.metric(label, "Scenario")
        col.caption(descriptions.get(label, "Simulated telemetry pattern."))

    importance = pd.Series(
        model.feature_importances_, index=FEATURES, name="Importance"
    ).sort_values()
    st.subheader("Global feature importance")
    st.caption("Relative model influence across the synthetic training set.")
    st.bar_chart(importance)

with analyze_tab:
    st.subheader("Analyze one simulated telemetry sample")
    st.caption("Adjust values below, then classify the sample.")
    with st.form("telemetry_form"):
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            messages_per_sec = st.slider("Messages per second", 50, 6500, 600, 25)
            unique_id_count = st.slider("Unique message IDs", 1, 40, 16)
            mean_interarrival_ms = st.slider(
                "Mean inter-arrival (ms)", 0.1, 100.0, 18.0, 0.1
            )
        with col_b:
            interarrival_jitter_ms = st.slider(
                "Inter-arrival jitter (ms)", 0.01, 20.0, 3.0, 0.01
            )
            bus_load_pct = st.slider("Estimated bus load (%)", 0.0, 100.0, 35.0)
            error_frame_rate_pct = st.slider(
                "Error frame rate (%)", 0.0, 15.0, 0.5
            )
        with col_c:
            dominant_id_share_pct = st.slider(
                "Most common ID share (%)", 0.0, 100.0, 20.0
            )
            payload_change_rate_pct = st.slider(
                "Payload change rate (%)", 0.0, 100.0, 45.0
            )
            unique_payload_ratio_pct = st.slider(
                "Unique payload ratio (%)", 0.0, 100.0, 65.0
            )
        submitted = st.form_submit_button("Predict threat pattern", type="primary")

    if submitted:
        telemetry = {
            "messages_per_sec": messages_per_sec,
            "unique_id_count": unique_id_count,
            "mean_interarrival_ms": mean_interarrival_ms,
            "interarrival_jitter_ms": interarrival_jitter_ms,
            "bus_load_pct": bus_load_pct,
            "error_frame_rate_pct": error_frame_rate_pct,
            "dominant_id_share_pct": dominant_id_share_pct,
            "payload_change_rate_pct": payload_change_rate_pct,
            "unique_payload_ratio_pct": unique_payload_ratio_pct,
        }
        prediction, probabilities = predict_threat(model, telemetry)
        if prediction == "Normal":
            st.success(f"Predicted pattern: {prediction}")
        else:
            st.warning(f"Predicted pattern: {prediction}")
        st.caption(
            "Model confidence is a probability over these simulated classes, "
            "not a calibrated estimate of real-world risk."
        )
        probability_frame = pd.DataFrame(
            {"Class": probabilities.keys(), "Probability": probabilities.values()}
        ).set_index("Class")
        st.bar_chart(probability_frame)
        st.dataframe(
            pd.DataFrame([telemetry]).T.rename(columns={0: "Value"}),
            use_container_width=True,
        )

with data_tab:
    st.subheader("Synthetic training data")
    st.caption(
        "Generated locally when the app starts. The table contains no vehicle "
        "captures or real network identifiers."
    )
    counts = training_data["threat_type"].value_counts().rename("Examples")
    st.bar_chart(counts)
    selected_class = st.selectbox("Filter by simulated class", class_names)
    st.dataframe(
        training_data[training_data["threat_type"] == selected_class].head(100),
        use_container_width=True,
        hide_index=True,
    )
