import argparse
import os
import pandas as pd
import numpy as np
import tensorflow as tf

def load_csv(folder):
    files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".csv")]
    dfs = [pd.read_csv(f) for f in files]
    return pd.concat(dfs, ignore_index=True)

def build_model(input_dim: int, model_type: str):
    model = tf.keras.Sequential()
    if model_type == "perceptron":
        model.add(tf.keras.layers.Input(shape=(input_dim,)))
        model.add(tf.keras.layers.Dense(1, activation="sigmoid"))
    elif model_type == "deep":
        model.add(tf.keras.layers.Input(shape=(input_dim,)))
        model.add(tf.keras.layers.Dense(128, activation="relu"))
        model.add(tf.keras.layers.Dropout(0.2))
        model.add(tf.keras.layers.Dense(64, activation="relu"))
        model.add(tf.keras.layers.Dropout(0.2))
        model.add(tf.keras.layers.Dense(1, activation="sigmoid"))
    else:
        raise ValueError("model_type deve ser 'perceptron' ou 'deep'.")

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label-col", type=str, default="converteu")
    parser.add_argument("--model-type", type=str, default="perceptron", choices=["perceptron","deep"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    train_path = os.path.join("/opt/ml/input/data/train")
    test_path  = os.path.join("/opt/ml/input/data/test")
    model_dir  = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")

    train = load_csv(train_path)
    test  = load_csv(test_path)

    y_train = train[args.label_col].astype(int).values
    X_train = train.drop(columns=[args.label_col]).astype(np.float32).values

    y_test = test[args.label_col].astype(int).values
    X_test = test.drop(columns=[args.label_col]).astype(np.float32).values

    model = build_model(X_train.shape[1], args.model_type)
    model.fit(X_train, y_train, validation_data=(X_test, y_test),
              epochs=args.epochs, batch_size=args.batch_size, verbose=2)

    os.makedirs(model_dir, exist_ok=True)
    model.save(model_dir)

if __name__ == "__main__":
    main()
