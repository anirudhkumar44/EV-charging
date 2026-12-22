
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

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

# Replace this with your actual GitHub RAW CSV URL
GITHUB_CSV_URL = "https://github.com/anirudhkumar44/EV-charging/blob/main/ev_charging_demand_prediction_dataset.csv"

@st.cache_data
def load_dataset():
    return pd.read_csv("https://github.com/anirudhkumar44/EV-charging/blob/main/ev_charging_demand_prediction_dataset.csv")

try:
    df = load_dataset()
    st.success("Dataset successfully loaded from GitHub!")
except Exception as e:
    st.error(f"Dataset loading failed: {e}")
    st.info("Check your GitHub RAW CSV URL.")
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

missing = [c for c in required_columns if c not in df.columns]

if missing:
    st.error(f"Missing columns: {missing}")
    st.stop()

if "timestamp" in df.columns:
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.sort_values("timestamp")

df = df.dropna(subset=required_columns).reset_index(drop=True)

if len(df) <= LOOKBACK + 10:
    st.error("Not enough valid rows for LSTM training.")
    st.stop()

# ==========================================
# 4. DATASET OVERVIEW
# ==========================================

st.header("1. Dataset Overview")

c1, c2, c3 = st.columns(3)

c1.metric("Total Rows", len(df))
c2.metric("Input Features", len(FEATURE_COLUMNS))
c3.metric("Target", TARGET_COLUMN)

with st.expander("View complete dataset"):
    st.dataframe(df, use_container_width=True)

with st.expander("Dataset information"):
    info = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values
    })
    st.dataframe(info, use_container_width=True)

# ==========================================
# 5. DATA VISUALIZATION
# ==========================================

st.header("2. Exploratory Data Analysis")

tab1, tab2, tab3 = st.tabs([
    "Demand Trend",
    "Demand Distribution",
    "Feature Correlation"
])

with tab1:
    fig, ax = plt.subplots(figsize=(12, 4))

    x = df["timestamp"] if "timestamp" in df.columns else np.arange(len(df))

    ax.plot(x, df[TARGET_COLUMN])
    ax.set_title("EV Charging Energy Demand")
    ax.set_ylabel("Energy Demand (kWh)")
    ax.set_xlabel("Time")

    st.pyplot(fig)
    plt.close(fig)

with tab2:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(df[TARGET_COLUMN], bins=40)
    ax.set_title("Energy Demand Distribution")
    ax.set_xlabel("Energy Demand (kWh)")

    st.pyplot(fig)
    plt.close(fig)

with tab3:
    corr = df[FEATURE_COLUMNS + [TARGET_COLUMN]].corr()

    st.dataframe(
        corr[[TARGET_COLUMN]].sort_values(
            by=TARGET_COLUMN,
            ascending=False
        )
    )

    fig, ax = plt.subplots(figsize=(10, 4))
    corr[TARGET_COLUMN].drop(TARGET_COLUMN).plot(
        kind="bar",
        ax=ax
    )
    ax.set_title("Feature Correlation")

    st.pyplot(fig)
    plt.close(fig)

# ==========================================
# 6. LSTM DATA PREPARATION
# ==========================================

st.header("3. LSTM Data Preparation")

st.write("""
LSTM uses the previous 24 hours of data to predict
the next hour's EV charging energy demand.
""")

x_values = df[FEATURE_COLUMNS].astype("float32").values
y_values = df[[TARGET_COLUMN]].astype("float32").values

split_index = int(len(df) * 0.80)

x_scaler = MinMaxScaler()
y_scaler = MinMaxScaler()

x_scaler.fit(x_values[:split_index])
y_scaler.fit(y_values[:split_index])

x_scaled = x_scaler.transform(x_values)
y_scaled = y_scaler.transform(y_values)

X_sequences = []
y_sequences = []
target_indices = []

for i in range(LOOKBACK, len(df)):
    X_sequences.append(x_scaled[i-LOOKBACK:i])
    y_sequences.append(y_scaled[i, 0])
    target_indices.append(i)

X_sequences = np.array(X_sequences, dtype="float32")
y_sequences = np.array(y_sequences, dtype="float32")
target_indices = np.array(target_indices)

train_mask = target_indices < split_index
test_mask = target_indices >= split_index

X_train = X_sequences[train_mask]
y_train = y_sequences[train_mask]

X_test = X_sequences[test_mask]
y_test = y_sequences[test_mask]

a, b, c = st.columns(3)

a.metric("Training Sequences", len(X_train))
b.metric("Testing Sequences", len(X_test))
c.metric("Sequence Length", LOOKBACK)

st.subheader("LSTM Input Data")

st.write("X_train shape:", X_train.shape)
st.write("y_train shape:", y_train.shape)
st.write("X_test shape:", X_test.shape)
st.write("y_test shape:", y_test.shape)

with st.expander("View first 24-hour LSTM input sequence"):
    sequence_df = pd.DataFrame(
        X_train[0],
        columns=FEATURE_COLUMNS
    )
    st.dataframe(sequence_df, use_container_width=True)

with st.expander("View first training target values"):
    st.dataframe(
        pd.DataFrame({
            "Scaled Target": y_train[:20]
        })
    )

# ==========================================
# 7. BUILD LSTM + ATTENTION MODEL
# ==========================================

st.header("4. LSTM + Attention Model")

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

st.subheader("Model Architecture")

model_summary = []
model.summary(print_fn=lambda line: model_summary.append(line))

st.code("\n".join(model_summary))

# ==========================================
# 8. MODEL TRAINING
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

if st.button("🚀 Train LSTM Model", type="primary"):

    tf.keras.backend.clear_session()
    np.random.seed(42)
    tf.random.set_seed(42)

    # Rebuild model after clearing session
    inputs = layers.Input(
        shape=(LOOKBACK, len(FEATURE_COLUMNS))
    )

    x = layers.LSTM(64, return_sequences=True)(inputs)
    x = layers.Dropout(0.2)(x)
    attention = layers.Attention()([x, x])
    x = layers.GlobalAveragePooling1D()(attention)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1)(x)

    model = models.Model(inputs, outputs)

    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae"]
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    with st.spinner("Training LSTM + Attention..."):

        history = model.fit(
            X_train,
            y_train,
            validation_split=0.15,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping],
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

        next_input = x_scaled[-LOOKBACK:].reshape(
            1, LOOKBACK, len(FEATURE_COLUMNS)
        )

        next_scaled = model.predict(
            next_input,
            verbose=0
        )

        next_demand = y_scaler.inverse_transform(
            next_scaled
        )[0, 0]

    st.session_state["trained"] = True
    st.session_state["history"] = history.history
    st.session_state["actual"] = actual
    st.session_state["predicted"] = predicted
    st.session_state["mae"] = mae
    st.session_state["rmse"] = rmse
    st.session_state["r2"] = r2
    st.session_state["next_demand"] = next_demand
    st.session_state["model"] = model

    st.success("LSTM Model Training Completed!")

# ==========================================
# 9. MODEL RESULTS
# ==========================================

if st.session_state.get("trained", False):

    st.header("6. Model Performance")

    c1, c2, c3 = st.columns(3)

    c1.metric("MAE", f"{st.session_state['mae']:.2f} kWh")
    c2.metric("RMSE", f"{st.session_state['rmse']:.2f} kWh")
    c3.metric("R² Score", f"{st.session_state['r2']:.4f}")

    # Training loss
    st.subheader("Training vs Validation Loss")

    history = st.session_state["history"]

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(history["loss"], label="Training Loss")
    ax.plot(history["val_loss"], label="Validation Loss")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    # Actual vs predicted
    st.subheader("Actual vs Predicted Demand")

    actual = st.session_state["actual"]
    predicted = st.session_state["predicted"]

    count = min(200, len(actual))

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(actual[:count], label="Actual")
    ax.plot(predicted[:count], label="Predicted")

    ax.set_xlabel("Test Hour")
    ax.set_ylabel("Energy Demand (kWh)")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    # Prediction
    st.header("7. Next Hour Prediction")

    st.metric(
        "Predicted Energy Demand",
        f"{st.session_state['next_demand']:.2f} kWh"
    )

    st.caption(
        "Forecast uses the last 24 available feature rows. "
        "It does not independently forecast future weather or traffic."
    )

    # Results table
    st.subheader("Prediction Data")

    results = pd.DataFrame({
        "Actual Demand": actual,
        "Predicted Demand": predicted
    })

    st.dataframe(results.head(100), use_container_width=True)

    csv = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Prediction Results",
        csv,
        "ev_prediction_results.csv",
        "text/csv"
    )

    # Save model
    model_bytes = None

    import io

    model_buffer = io.BytesIO()

    st.session_state["model"].save(
        "ev_charging_lstm_attention.keras"
    )

    with open("ev_charging_lstm_attention.keras", "rb") as f:
        model_bytes = f.read()

    st.download_button(
        "Download Trained LSTM Model",
        model_bytes,
        "ev_charging_lstm_attention.keras"
    )

st.divider()

st.caption(
    "EV Charging Demand Prediction | LSTM + Attention | Deep Learning"
)
