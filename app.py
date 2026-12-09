import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_artifacts():
    model_path = BASE_DIR / "model.joblib"
    info_path = BASE_DIR / "model_info.json"

    model = joblib.load(model_path)
    with info_path.open("r", encoding="utf-8") as file:
        info = json.load(file)

    return model, info


def build_song_row(audio_features, selected_genres, info):
    row_data = {column: 0 for column in info["feature_columns"]}

    for feature in info["num_features"]:
        row_data[feature] = audio_features[feature]

    for genre in selected_genres:
        column = f"track_genre_{genre}"
        if column in row_data:
            row_data[column] = 1

    return pd.DataFrame([row_data])[info["feature_columns"]]


@st.cache_data
def load_dataset_ranges():
    frame = pd.read_csv(BASE_DIR / "dataset.csv")

    ranges = {}
    for feature in [
        "duration_ms", "explicit", "danceability", "energy", "key",
        "loudness", "mode", "speechiness", "acousticness",
        "instrumentalness", "liveness", "valence", "tempo",
        "time_signature",
    ]:
        if feature in frame.columns:
            clean = frame[feature].dropna()
            ranges[feature] = {
                "min": float(clean.min()),
                "max": float(clean.max()),
                "median": float(clean.median()),
            }

    return frame, ranges


st.set_page_config(page_title="Song Popularity Predictor", page_icon="🎵")
st.title("Song Popularity Predictor")

model, info = load_artifacts()
frame, ranges = load_dataset_ranges()
time_signature_codes = {
    "3/4": 0,
    "4/4": 1,
    "5/4": 2,
    "6/4": 3,
    "7/4": 4,
}
observed_time_signatures = set(
    frame["time_signature"].dropna().astype(int).unique()
)
time_signature_options = [
    label
    for label, code in time_signature_codes.items()
    if code in observed_time_signatures
]

st.caption(
    "This app supports music teams deciding whether a track profile looks likely "
    "to earn higher Spotify popularity before release, allowing teams to make "
    "informed decisions about whether to take on an artist or a song."
)

prediction_tab, quality_tab, limits_tab = st.tabs(
    ["Prediction", "How good is this?", "Limits"]
)

with prediction_tab:
    st.subheader("Enter a song profile")

    with st.form("prediction_form"):
        selected_genres = st.multiselect(
            "Select one or more genres",
            options=info["genres"],
            default=["pop"],
        )

        duration_columns = st.columns(2)
        with duration_columns[0]:
            duration_minutes = st.number_input(
                "Minutes", min_value=0, max_value=60, value=2, step=1
            )
        with duration_columns[1]:
            duration_seconds = st.number_input(
                "Seconds", min_value=0.0, max_value=59.99,
                value=56.32, step=0.01
            )

        duration_ms = int((duration_minutes * 60 + duration_seconds) * 1000)
        duration_limits = ranges["duration_ms"]
        duration_ms = int(np.clip(
            duration_ms, duration_limits["min"], duration_limits["max"]
        ))

        explicit_input = st.selectbox("Explicit language", options=["No", "Yes"])

        key_names = [
            "C", "C#", "D", "D#", "E", "F",
            "F#", "G", "G#", "A", "A#", "B",
        ]
        key = st.selectbox(
            "Musical key",
            options=range(len(key_names)),
            format_func=lambda value: key_names[value],
        )
        mode = st.selectbox(
            "Mode",
            options=[0, 1],
            format_func=lambda value: "Minor" if value == 0 else "Major",
        )
        time_signature_label = st.selectbox(
            "Time signature",
            options=time_signature_options,
        )
        time_signature = time_signature_codes[time_signature_label]
        tempo_limits = ranges["tempo"]
        tempo = st.number_input(
            "Tempo (BPM)",
            min_value=float(tempo_limits["min"]),
            max_value=float(tempo_limits["max"]),
            value=float(np.clip(143.064, tempo_limits["min"], tempo_limits["max"])),
        )
        loudness_limits = ranges["loudness"]
        loudness = st.slider(
            "Loudness (dB)",
            float(loudness_limits["min"]),
            float(loudness_limits["max"]),
            -6.644,
        )

        def restricted_slider(label, feature, default):
            feature_range = ranges[feature]
            low = float(feature_range["min"])
            high = float(feature_range["max"])
            low = max(0.0, low) if high <= 1.0 else low
            high = min(1.0, high) if high <= 1.0 else high
            return st.slider(
                label,
                min_value=low,
                max_value=high,
                value=float(np.clip(default, low, high)),
                step=0.001,
            )

        danceability = restricted_slider("Danceability", "danceability", 0.613)
        energy = restricted_slider("Energy", "energy", 0.471)
        speechiness = restricted_slider("Speechiness", "speechiness", 0.107)
        acousticness = restricted_slider("Acousticness", "acousticness", 0.316)
        instrumentalness = restricted_slider(
            "Instrumentalness", "instrumentalness", 0.000001
        )
        liveness = restricted_slider("Liveness", "liveness", 0.117)
        valence = restricted_slider("Valence", "valence", 0.406)

        submitted = st.form_submit_button("Predict popularity")

    if submitted:
        audio_inputs = {
            "duration_ms": duration_ms,
            "explicit": int(explicit_input == "Yes"),
            "danceability": danceability,
            "energy": energy,
            "key": key,
            "loudness": loudness,
            "mode": mode,
            "speechiness": speechiness,
            "acousticness": acousticness,
            "instrumentalness": instrumentalness,
            "liveness": liveness,
            "valence": valence,
            "tempo": tempo,
            "time_signature": time_signature,
        }

        row = build_song_row(audio_inputs, selected_genres, info)
        prediction = float(model.predict(row)[0])
        if not np.isfinite(prediction):
            st.error("The model could not produce a valid prediction.")
        else:
            prediction = float(np.clip(prediction, 0.0, 100.0))
            test_mae = float(info.get("test_mae", 0.0))
            baseline_mae = float(info.get("baseline_mae", 17.18))
            mean_popularity = float(info.get("mean_popularity", 37.15))
            difference = prediction - mean_popularity

            st.metric(
                "Predicted Popularity",
                f"{prediction:.1f} / 100",
                f"Typical miss: ± {test_mae:.2f} points",
            )

            if difference >= 0:
                conclusion = (
                    f"This song is predicted to have a popularity score of "
                    f"{prediction:.1f}, which is {difference:.1f} points above "
                    f"the mean score of {mean_popularity:.1f}."
                )
            else:
                conclusion = (
                    f"This song is predicted to have a popularity score of "
                    f"{prediction:.1f}, which is {abs(difference):.1f} points below "
                    f"the mean score of {mean_popularity:.1f}."
                )
            st.success(conclusion)

with quality_tab:
    st.subheader("Held-out test performance")
    test_mae = float(info.get("test_mae", 0.0))
    test_rmse = float(info.get("test_rmse", 0.0))
    baseline_mae = float(info.get("baseline_mae", 17.18))
    baseline_rmse = float(info.get("baseline_rmse", 20.22))

    if not all(np.isfinite([test_mae, test_rmse, baseline_mae, baseline_rmse])):
        st.error("One or more test metrics are unavailable.")
    else:
        col1, col2 = st.columns(2)
        col1.metric(
            "Random forest MAE",
            f"{test_mae:.2f} points",
            f"{baseline_mae - test_mae:.2f} points better than baseline",
        )
        col2.metric(
            "Random forest RMSE",
            f"{test_rmse:.2f} points",
            f"{baseline_rmse - test_rmse:.2f} points better than baseline",
        )

        st.write(
            f"Baseline: always predict **{float(info.get('mean_popularity', 37.15)):.2f}** "
            f"(MAE {baseline_mae:.2f}, RMSE {baseline_rmse:.2f}). "
            f"The random forest test MAE is **{test_mae:.2f}**, "
            f"so it reduces average miss in popularity points."
        )

with limits_tab:
    st.subheader("When not to trust this prediction")

    def format_duration(milliseconds):
        total_seconds = int(round(milliseconds / 1000))
        minutes, seconds = divmod(total_seconds, 60)
        return f"{minutes}:{seconds:02d}"

    st.write(
        "- Use it mainly for profiles similar to the Spotify track data used to train "
        "the model. It is a decision aid, not a guaranteed popularity forecast."
    )
    st.write(
        "- Numeric input limits from the training data are listed below."
    )
    st.write(
        "- Categorical training inputs include explicit language (yes/no), "
        "one of 12 musical keys, modality (major/minor), time signature, "
        "and track genre."
    )
    st.write(
        "- Danceability, energy, speechiness, acousticness, instrumentalness, "
        "liveness, and valence are measured on a 0-to-1 scale."
    )
    st.write(
        f"- Maximum track length in the training data is "
        f"{format_duration(ranges['duration_ms']['max'])} (minutes:seconds)."
    )
    st.write(
        f"- Loudness ranges from {ranges['loudness']['min']:.2f} dB to "
        f"{ranges['loudness']['max']:.2f} dB in the training data."
    )
    st.write(
        f"- Tempo in the training data is at most "
        f"{ranges['tempo']['max']:.2f} BPM."
    )

    st.write(
        f"- Training rows: **{int(info.get('train_rows', 0)):,}**."
    )