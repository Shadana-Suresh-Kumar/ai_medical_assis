from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score, recall_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

TRAIN_PATH = Path("data/processed/train.csv")
VAL_PATH = Path("data/processed/val.csv")
TEST_PATH = Path("data/processed/test.csv")
MODEL_DIR = Path("models")
TARGET_COL = "Diabetes_012"


def build_model(input_dim: int, num_classes: int = 3) -> keras.Model:
    inputs = keras.Input(shape=(input_dim,))
    x = layers.Dense(128, activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_and_evaluate_keras():
    tf.keras.utils.set_random_seed(42)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)
    test_df = pd.read_csv(TEST_PATH)

    X_train = train_df.drop(columns=[TARGET_COL]).astype(np.float32)
    y_train = train_df[TARGET_COL].astype(int).to_numpy()

    X_val = val_df.drop(columns=[TARGET_COL]).astype(np.float32)
    y_val = val_df[TARGET_COL].astype(int).to_numpy()

    X_test = test_df.drop(columns=[TARGET_COL]).astype(np.float32)
    y_test = test_df[TARGET_COL].astype(int).to_numpy()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    classes = np.array([0, 1, 2])
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight_dict = {int(c): float(w) for c, w in zip(classes, weights)}

    model = build_model(input_dim=X_train_scaled.shape[1], num_classes=3)
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        )
    ]

    model.fit(
        X_train_scaled,
        y_train,
        validation_data=(X_val_scaled, y_val),
        epochs=20,
        batch_size=256,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1,
    )

    val_probs = model.predict(X_val_scaled, verbose=0)
    val_preds = np.argmax(val_probs, axis=1)

    test_probs = model.predict(X_test_scaled, verbose=0)
    test_preds = np.argmax(test_probs, axis=1)

    print("\n=== Keras Validation Results ===")
    print("Macro F1:", round(f1_score(y_val, val_preds, average="macro", zero_division=0), 4))
    print("Weighted F1:", round(f1_score(y_val, val_preds, average="weighted", zero_division=0), 4))
    print("\n=== Keras Held-Out Test Results ===")
    print("Macro F1:", round(f1_score(y_test, test_preds, average="macro", zero_division=0), 4))
    print("Weighted F1:", round(f1_score(y_test, test_preds, average="weighted", zero_division=0), 4))
    print(
        "Test Recall [Class 0, Class 1, Class 2]:",
        [round(float(r), 4) for r in recall_score(y_test, test_preds, average=None, zero_division=0)],
    )
    print("\nTest Classification Report:\n", classification_report(y_test, test_preds, digits=4, zero_division=0))

    model.save(MODEL_DIR / "keras_risk_model.keras")
    joblib.dump(scaler, MODEL_DIR / "keras_scaler.joblib")
    print(f"Saved Keras model to {MODEL_DIR / 'keras_risk_model.keras'}")


if __name__ == "__main__":
    train_and_evaluate_keras()