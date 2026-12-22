
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import tempfile
import os

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras import layers, models

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="EV Charging Demand Prediction",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ EV Charging Demand Prediction")
st.caption("Deep Learning | LSTM + Attention Model")

# ==========================================
# 2. GITHUB DATASET
# ==========================================

GITHUB_CSV_URL = (
    "https://raw.githubusercontent.com/"
    "anirudhkumar44/EV-charging/main/"
    "ev_charging_demand_prediction_dataset.csv"
)

@st.cache_data
def load_dataset():
    response = pd.read_csv(GITHUB_CSV_URL)

    if "energy_demand_kwh" not in response.columns:
        raise ValueError(
            "Invalid CSV file. Expected EV dataset columns."
        )

    return response

try:
    df = load_dataset()
    st.success("Dataset loaded successfully from GitHub!")

except Exception as e:
    st.error(f"Dataset loading failed: {e}")
    st.stop()

# ==========================================
# 3. DATA PREPROCESSING
# ==========================================

FEATURE_COLUMNS = [
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "is_holiday",
    "temperature_c",
    "humidity_pct",
    "traffic_index",
    "ev_charging_sessions",
    "total_chargers",
    "available_chargers"
]

TARGET_COLUMN = "energy_demand_kwh"
LOOKBACK = 24

required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    st.error(f"Missing columns: {missing}")
    st.stop()

if "timestamp" in df.columns:
    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce"
    )
    df = df.sort_values("timestamp")

df = df.dropna(
    subset=required_columns
).reset_index(drop=True)

if len(df) <= LOOKBACK + 10:
    st.error("Insufficient dataset rows for LSTM.")
    st.stop()

# ==========================================
# 4. DATASET OVERVIEW
# ==========================================

st.header("1. Dataset Overview")

c1, c2, c3 = st.columns(3)

c1.metric("Total Records", f"{len(df):,}")
c2.metric("Input Features", len(FEATURE_COLUMNS))
c3.metric("Target Variable", TARGET_COLUMN)

with st.expander("View Dataset"):
    st.dataframe(df, use_container_width=True)

with st.expander("Dataset Information"):
    info = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values
    })

    st.dataframe(info, use_container_width=True)

# ==========================================
# 5. EXPLORATORY DATA ANALYSIS
# ==========================================

st.header("2. Exploratory Data Analysis")

tab1, tab2, tab3 = st.tabs([
    "Demand Trend",
    "Demand Distribution",
    "Correlation"
])

with tab1:

    fig, ax = plt.subplots(figsize=(12, 4))

    x_axis = (
        df["timestamp"]
        if "timestamp" in df.columns
        else np.arange(len(df))
    )

    ax.plot(x_axis, df[TARGET_COLUMN])

    ax.set_title("EV Charging Demand Over Time")
    ax.set_xlabel("Time")
    ax.set_ylabel("Energy Demand (kWh)")

    st.pyplot(fig)
    plt.close(fig)

with tab2:

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.hist(df[TARGET_COLUMN], bins=40)

    ax.set_title("Energy Demand Distribution")
    ax.set_xlabel("Energy Demand (kWh)")
    ax.set_ylabel("Frequency")

    st.pyplot(fig)
    plt.close(fig)

with tab3:

    corr = df[
        FEATURE_COLUMNS + [TARGET_COLUMN]
    ].corr(numeric_only=True)

    st.dataframe(
        corr[[TARGET_COLUMN]].sort_values(
            by=TARGET_COLUMN,
            ascending=False
        )
    )

    fig, ax = plt.subplots(figsize=(11, 4))

    corr[TARGET_COLUMN].drop(
        TARGET_COLUMN
    ).sort_values().plot(kind="bar", ax=ax)

    ax.set_title("Feature Correlation with Energy Demand")

    st.pyplot(fig)
    plt.close(fig)

# ==========================================
# 6. LSTM DATA PREPARATION
# ==========================================

st.header("3. LSTM Data Preparation")

st.write("""
The LSTM model uses the previous 24 hours of
EV charging information to predict the next hour.
""")

x_values = df[FEATURE_COLUMNS].astype(
    "float32"
).to_numpy()

y_values = df[[TARGET_COLUMN]].astype(
    "float32"
).to_numpy()

split_index = int(len(df) * 0.80)

# Scaling
x_scaler = MinMaxScaler()
y_scaler = MinMaxScaler()

x_scaler.fit(x_values[:split_index])
y_scaler.fit(y_values[:split_index])

x_scaled = x_scaler.transform(x_values)
y_scaled = y_scaler.transform(y_values)

# Creating sequences
X_sequences = []
y_sequences = []
target_indices = []

for i in range(LOOKBACK, len(df)):

    X_sequences.append(
        x_scaled[i - LOOKBACK:i, :]
    )

    y_sequences.append(y_scaled[i, 0])
    target_indices.append(i)

X_sequences = np.array(
    X_sequences, dtype="float32"
)

y_sequences = np.array(
    y_sequences, dtype="float32"
)

target_indices = np.array(target_indices)

# Train test split
train_mask = target_indices < split_index
test_mask = target_indices >= split_index

X_train = X_sequences[train_mask]
y_train = y_sequences[train_mask]

X_test = X_sequences[test_mask]
y_test = y_sequences[test_mask]

c1, c2, c3 = st.columns(3)

c1.metric("Training Sequences", len(X_train))
c2.metric("Testing Sequences", len(X_test))
c3.metric("Lookback Hours", LOOKBACK)

st.subheader("LSTM Input Shapes")

shape1, shape2 = st.columns(2)

shape1.write(f"X_train: {X_train.shape}")
shape1.write(f"y_train: {y_train.shape}")

shape2.write(f"X_test: {X_test.shape}")
shape2.write(f"y_test: {y_test.shape}")

with st.expander("View first 24-hour input sequence"):

    sequence_df = pd.DataFrame(
        X_train[0],
        columns=FEATURE_COLUMNS
    )

    st.dataframe(
        sequence_df,
        use_container_width=True
    )

with st.expander("View actual first 24-hour input data"):

    original_sequence = pd.DataFrame(
        x_values[LOOKBACK - 24:LOOKBACK],
        columns=FEATURE_COLUMNS
    )

    st.dataframe(
        original_sequence,
        use_container_width=True
    )

with st.expander("View training target values"):

    st.dataframe(
        pd.DataFrame({
            "Scaled Target": y_train[:50]
        })
    )

# ==========================================
# 7. LSTM + ATTENTION ARCHITECTURE
# ==========================================

st.header("4. LSTM + Attention Architecture")

def build_model():

    inputs = layers.Input(
        shape=(LOOKBACK, len(FEATURE_COLUMNS))
    )

    x = layers.LSTM(
        64,
        return_sequences=True
    )(inputs)

    x = layers.Dropout(0.2)(x)

    attention = layers.Attention()([x, x])

    x = layers.GlobalAveragePooling1D()(attention)

    x = layers.Dense(
        32,
        activation="relu"
    )(x)

    x = layers.Dropout(0.2)(x)

    outputs = layers.Dense(1)(x)

    model = models.Model(inputs, outputs)

    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae"]
    )

    return model


model = build_model()

model_summary = []

model.summary(
    print_fn=lambda line: model_summary.append(line)
)

with st.expander("View Model Architecture"):

    st.code("\n".join(model_summary))

# ==========================================
# 8. TRAINING SETTINGS
# ==========================================

st.header("5. Train LSTM Model")

epochs = st.sidebar.slider(
    "Training Epochs",
    5, 100, 30, 5
)

batch_size = st.sidebar.selectbox(
    "Batch Size",
    [16, 32, 64],
    index=1
)

# ==========================================
# 9. MODEL TRAINING
# ==========================================

if st.button("🚀 Train LSTM Model", type="primary"):

    tf.keras.backend.clear_session()

    np.random.seed(42)
    tf.random.set_seed(42)

    model = build_model()

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    progress = st.progress(0)
    status = st.empty()

    class StreamlitProgress(tf.keras.callbacks.Callback):

        def on_epoch_end(self, epoch, logs=None):

            progress.progress(
                min((epoch + 1) / epochs, 1.0)
            )

            status.write(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Loss: {logs['loss']:.5f} | "
                f"Validation Loss: {logs['val_loss']:.5f}"
            )

    with st.spinner("Training LSTM + Attention model..."):

        history = model.fit(
            X_train,
            y_train,
            validation_split=0.15,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[
                early_stopping,
                StreamlitProgress()
            ],
            shuffle=False,
            verbose=0
        )

        predicted_scaled = model.predict(
            X_test,
            verbose=0
        )

        actual = y_scaler.inverse_transform(
            y_test.reshape(-1, 1)
        ).ravel()

        predicted = y_scaler.inverse_transform(
            predicted_scaled
        ).ravel()

        mae = mean_absolute_error(actual, predicted)

        rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )

        r2 = r2_score(actual, predicted)

        # Next hour demonstration prediction
        next_input = x_scaled[-LOOKBACK:].reshape(
            1, LOOKBACK, len(FEATURE_COLUMNS)
        )

        next_scaled = model.predict(
            next_input,
            verbose=0
        )

        next_demand = float(
            y_scaler.inverse_transform(
                next_scaled
            )[0, 0]
        )

    # Store results
    st.session_state["trained"] = True
    st.session_state["history"] = history.history
    st.session_state["actual"] = actual
    st.session_state["predicted"] = predicted
    st.session_state["mae"] = mae
    st.session_state["rmse"] = rmse
    st.session_state["r2"] = r2
    st.session_state["next_demand"] = next_demand
    st.session_state["model"] = model

    progress.progress(1.0)
    status.success("Model training completed!")

# ==========================================
# 10. MODEL PERFORMANCE
# ==========================================

if st.session_state.get("trained", False):

    st.header("6. Model Performance")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "MAE",
        f"{st.session_state['mae']:.2f} kWh"
    )

    c2.metric(
        "RMSE",
        f"{st.session_state['rmse']:.2f} kWh"
    )

    c3.metric(
        "R² Score",
        f"{st.session_state['r2']:.4f}"
    )

    # ======================================
    # TRAINING LOSS
    # ======================================

    st.subheader("Training vs Validation Loss")

    history = st.session_state["history"]

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(
        history["loss"],
        label="Training Loss"
    )

    ax.plot(
        history["val_loss"],
        label="Validation Loss"
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("LSTM Model Learning Curve")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    # ======================================
    # ACTUAL VS PREDICTED
    # ======================================

    st.subheader("Actual vs Predicted Demand")

    actual = st.session_state["actual"]
    predicted = st.session_state["predicted"]

    count = min(200, len(actual))

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(
        actual[:count],
        label="Actual Demand"
    )

    ax.plot(
        predicted[:count],
        label="Predicted Demand"
    )

    ax.set_xlabel("Test Hour")
    ax.set_ylabel("Energy Demand (kWh)")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    # ======================================
    # NEXT HOUR PREDICTION
    # ======================================

    st.header("7. Next Hour Prediction")

    st.metric(
        "Predicted Energy Demand",
        f"{st.session_state['next_demand']:.2f} kWh"
    )

    st.caption(
        "Uses the last 24 available feature rows. "
        "Future weather and traffic are not separately forecast."
    )

    # ======================================
    # PREDICTION TABLE
    # ======================================

    st.subheader("Prediction Results")

    results = pd.DataFrame({
        "Actual Demand (kWh)": actual,
        "Predicted Demand (kWh)": predicted
    })

    st.dataframe(
        results.head(100),
        use_container_width=True
    )

    st.download_button(
        "Download Prediction Results",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="ev_prediction_results.csv",
        mime="text/csv"
    )

    # ======================================
    # SAVE MODEL DOWNLOAD
    # ======================================

    with tempfile.NamedTemporaryFile(
        suffix=".keras",
        delete=False
    ) as temp_file:

        model_path = temp_file.name

    try:

        st.session_state["model"].save(model_path)

        with open(model_path, "rb") as f:
            model_bytes = f.read()

        st.download_button(
            "Download Trained LSTM Model",
            data=model_bytes,
            file_name="ev_charging_lstm_attention.keras",
            mime="application/octet-stream"
        )

    finally:

        if os.path.exists(model_path):
            os.remove(model_path)

# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "EV Charging Demand Prediction | "
    "LSTM + Attention | Deep Learning Project"
)
