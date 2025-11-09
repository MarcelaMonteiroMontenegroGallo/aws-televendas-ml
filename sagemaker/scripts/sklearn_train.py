import argparse
import os
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from joblib import dump

def load_csv(folder):
    files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".csv")]
    dfs = [pd.read_csv(f) for f in files]
    return pd.concat(dfs, ignore_index=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label-col", type=str, default="converteu")
    args = parser.parse_args()

    train_path = os.path.join("/opt/ml/input/data/train")
    test_path  = os.path.join("/opt/ml/input/data/test")
    model_dir  = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")

    train = load_csv(train_path)
    test  = load_csv(test_path)

    y_train = train[args.label_col].astype(int)
    X_train = train.drop(columns=[args.label_col])

    y_test = test[args.label_col].astype(int)
    X_test = test.drop(columns=[args.label_col])

    clf = LogisticRegression(max_iter=1000, n_jobs=-1)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    print("ACCURACY:", accuracy_score(y_test, preds))
    print("RECALL:",   recall_score(y_test, preds))
    print("F1:",       f1_score(y_test, preds))

    os.makedirs(model_dir, exist_ok=True)
    dump(clf, os.path.join(model_dir, "model.joblib"))

if __name__ == "__main__":
    main()
