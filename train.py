import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
IMG_DIR = "img"
RANDOM_STATE = 42

# Illustrative retention campaign economics (USD per customer)
OFFER_COST = 50.0
RETENTION_VALUE = 300.0  # expected value saved if a true churner is targeted


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # Customers with tenure == 0 have not been billed yet
    df.loc[(df["tenure"] == 0) & (df["TotalCharges"].isna()), "TotalCharges"] = 0.0
    df = df.drop(columns=["customerID"])
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df


def save_eda(df: pd.DataFrame) -> None:
    contract_rates = df.groupby("Contract")["Churn"].mean().sort_values(ascending=False)
    tenure_bins = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12m", "13-24m", "25-48m", "49-72m"],
    )
    tenure_rates = df.groupby(tenure_bins, observed=False)["Churn"].mean()

    print("=== EDA SUMMARY ===")
    print(f"Rows: {len(df)} | Churn rate: {df['Churn'].mean():.3f}")
    print("\nChurn rate by Contract:")
    for k, v in contract_rates.items():
        print(f"  {k}: {v:.3f}")
    print("\nChurn rate by Tenure:")
    for k, v in tenure_rates.items():
        print(f"  {k}: {v:.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    df["Churn"].value_counts().sort_index().plot(
        kind="bar", ax=axes[0], color=["#2ecc71", "#e74c3c"]
    )
    axes[0].set_xticklabels(["Stayed (0)", "Churned (1)"], rotation=0)
    axes[0].set_title("Churn Distribution")

    contract_rates.plot(kind="bar", ax=axes[1], color="#3498db")
    axes[1].set_title("Churn Rate by Contract")
    axes[1].tick_params(axis="x", rotation=15)

    df[df["Churn"] == 0]["tenure"].hist(
        ax=axes[2], bins=24, alpha=0.65, color="#2ecc71", label="Stayed"
    )
    df[df["Churn"] == 1]["tenure"].hist(
        ax=axes[2], bins=24, alpha=0.75, color="#e74c3c", label="Churned"
    )
    axes[2].set_title("Tenure Distribution (Months)")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "eda.png"), dpi=150)
    plt.close()


def make_preprocessor(num_cols, cat_cols, scale_num: bool) -> ColumnTransformer:
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_num:
        num_steps.append(("scaler", StandardScaler()))
    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", Pipeline(cat_steps), cat_cols),
        ]
    )


def calc_profit(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> float:
    pred = (y_prob >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    return tp * (RETENTION_VALUE - OFFER_COST) - fp * OFFER_COST


def main() -> None:
    os.makedirs(IMG_DIR, exist_ok=True)
    df = load_data(DATA_PATH)
    save_eda(df)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    num_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X_train.select_dtypes(exclude=["number"]).columns.tolist()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "log_loss": "neg_log_loss",
    }

    models = {
        "Dummy (prior)": Pipeline(
            [("model", DummyClassifier(strategy="prior"))]
        ),
        "LogisticRegression": Pipeline(
            [
                ("prep", make_preprocessor(num_cols, cat_cols, scale_num=True)),
                ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("prep", make_preprocessor(num_cols, cat_cols, scale_num=False)),
                (
                    "model",
                    xgb.XGBClassifier(
                        n_estimators=200,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        eval_metric="logloss",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }

    print("\n=== 5-FOLD STRATIFIED CV (TRAIN ONLY) ===")
    for name, pipe in models.items():
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        auc_m, auc_s = res["test_roc_auc"].mean(), res["test_roc_auc"].std()
        pr_m, pr_s = res["test_pr_auc"].mean(), res["test_pr_auc"].std()
        ll_m, ll_s = -res["test_log_loss"].mean(), res["test_log_loss"].std()
        print(
            f"{name:20s} | ROC-AUC: {auc_m:.4f} ± {auc_s:.4f} "
            f"| PR-AUC: {pr_m:.4f} ± {pr_s:.4f} "
            f"| LogLoss: {ll_m:.4f} ± {ll_s:.4f}"
        )

    # Select final model (XGBoost) and tune threshold on OOF predictions ONLY
    xgb_pipe = models["XGBoost"]
    y_train_arr = y_train.to_numpy()
    y_prob_oof = cross_val_predict(
        xgb_pipe, X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]

    thresholds = np.linspace(0.05, 0.90, 171)
    oof_profits = [calc_profit(y_train_arr, y_prob_oof, th) for th in thresholds]
    best_th = float(thresholds[int(np.argmax(oof_profits))])

    # Fit once on full train (no test set passed into fit)
    xgb_pipe.fit(X_train, y_train)
    y_prob_test = xgb_pipe.predict_proba(X_test)[:, 1]
    y_test_arr = y_test.to_numpy()

    k = max(1, int(len(y_test_arr) * 0.20))
    top_idx = np.argsort(y_prob_test)[::-1][:k]
    prec_at_20 = y_test_arr[top_idx].mean()
    lift_at_20 = prec_at_20 / y_test_arr.mean()

    print("\n=== HOLD-OUT TEST EVALUATION (XGBoost) ===")
    print(f"ROC-AUC : {roc_auc_score(y_test_arr, y_prob_test):.4f}")
    print(f"PR-AUC  : {average_precision_score(y_test_arr, y_prob_test):.4f}")
    print(f"LogLoss : {log_loss(y_test_arr, y_prob_test):.4f}")
    print(f"Precision@Top20% : {prec_at_20:.4f} (Lift: {lift_at_20:.2f}x)")

    for label, th in [("Default (0.50)", 0.50), (f"OOF-tuned ({best_th:.2f})", best_th)]:
        pred = (y_prob_test >= th).astype(int)
        profit = calc_profit(y_test_arr, y_prob_test, th)
        print(
            f"\n[{label}] Flagged: {pred.mean()*100:.1f}% "
            f"| Precision: {precision_score(y_test_arr, pred):.4f} "
            f"| Recall: {recall_score(y_test_arr, pred):.4f} "
            f"| F1: {f1_score(y_test_arr, pred):.4f} "
            f"| Est. Profit: ${profit:,.0f}"
        )
    print(f"[Flag everyone] Est. Profit: ${calc_profit(y_test_arr, y_prob_test, 0.0):,.0f}")

    # Plot PR curve + OOF business profit curve
    prec_curve, rec_curve, _ = precision_recall_curve(y_test_arr, y_prob_test)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(rec_curve, prec_curve, color="#3498db", lw=2)
    axes[0].axhline(y_test_arr.mean(), color="#888", ls="--", label="Random baseline")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_title("Test Precision-Recall Curve")
    axes[0].legend()

    axes[1].plot(thresholds, oof_profits, color="#2ecc71", lw=2)
    axes[1].axvline(best_th, color="#e74c3c", ls="--", label=f"Best OOF th={best_th:.2f}")
    axes[1].axvline(0.50, color="#888", ls=":", label="Default th=0.50")
    axes[1].set_xlabel("Probability Threshold")
    axes[1].set_ylabel("Estimated Campaign Profit (USD)")
    axes[1].set_title("OOF Threshold Optimization (Train)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "model_eval.png"), dpi=150)
    plt.close()

    # SHAP beeswarm + single customer waterfall
    preprocessor = xgb_pipe.named_steps["prep"]
    xgb_model = xgb_pipe.named_steps["model"]
    X_test_enc = preprocessor.transform(X_test)
    feature_names = [
        name.replace("num__", "").replace("cat__", "")
        for name in preprocessor.get_feature_names_out()
    ]
    X_test_df = pd.DataFrame(X_test_enc, columns=feature_names, index=X_test.index)

    explainer = shap.Explainer(xgb_model)
    shap_values = explainer(X_test_df)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test_df, max_display=12, show=False)
    plt.title("SHAP Summary — Drivers of Customer Churn")
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "shap_beeswarm.png"), dpi=150, bbox_inches="tight")
    plt.close()

    top_risk_pos = int(np.argmax(y_prob_test))
    plt.figure(figsize=(10, 5))
    shap.plots.waterfall(shap_values[top_risk_pos], max_display=10, show=False)
    plt.title(
        f"Top-Risk Test Customer (p={y_prob_test[top_risk_pos]:.2f}, actual={y_test_arr[top_risk_pos]})"
    )
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "shap_waterfall.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print("\nSaved plots to img/: eda.png, model_eval.png, shap_beeswarm.png, shap_waterfall.png")


if __name__ == "__main__":
    main()