"""Train a logistic regression risk classifier on the synthetic indicator set.

For each player, six daily indicator series are reduced to two features each
(mean level, linear trend slope), then a logistic regression separates
risk-labelled from normal-labelled synthetic players on a held-out test
split. Trend features carry more separating signal than mean levels.
"""

import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from generator import INDICATORS


def featurize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pid, g in df.groupby("player_id"):
        g = g.sort_values("day")
        feat = {"player_id": pid, "risk_label": g["risk_label"].iloc[0]}
        t = g["day"].to_numpy()
        for name in INDICATORS:
            y = g[name].to_numpy()
            feat[f"{name}_mean"] = y.mean()
            slope = np.polyfit(t, y, 1)[0]
            feat[f"{name}_slope"] = slope
        rows.append(feat)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="synthetic_players.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=int, default=450)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    feats = featurize(df)

    X = feats.drop(columns=["player_id", "risk_label"])
    y = feats["risk_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=1000, random_state=args.seed)
    clf.fit(X_train_s, y_train)

    y_pred = clf.predict(X_test_s)
    y_prob = clf.predict_proba(X_test_s)[:, 1]

    print(f"Held-out test set: {len(y_test)} synthetic players")
    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.3f}")
    print(f"Precision: {precision_score(y_test, y_pred):.3f}")
    print(f"Recall:    {recall_score(y_test, y_pred):.3f}")
    print(f"F1:        {f1_score(y_test, y_pred):.3f}")
    print(f"ROC-AUC:   {roc_auc_score(y_test, y_prob):.3f}")


if __name__ == "__main__":
    main()
