import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings("ignore")


def load_data(path: str = "data/loan_applicants.csv") -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        rng = np.random.default_rng(42)
        n = 50000
        return pd.DataFrame({
            "applicant_id": range(n),
            "age": rng.integers(21, 70, n),
            "annual_income": rng.lognormal(10.8, 0.5, n).clip(15000, 500000),
            "loan_amount": rng.lognormal(9.8, 0.6, n).clip(1000, 200000),
            "credit_score": rng.integers(300, 850, n),
            "debt_to_income": rng.uniform(0, 1.8, n),
            "num_late_payments": rng.integers(0, 15, n),
            "employment_years": rng.uniform(0, 40, n),
            "num_open_accounts": rng.integers(1, 20, n),
        })


FEATURES = [
    "annual_income", "loan_amount", "credit_score",
    "debt_to_income", "num_late_payments", "employment_years",
]

CLUSTER_LABELS = {
    0: "Prime Borrower",
    1: "Near-Prime",
    2: "Subprime",
    3: "High-Risk",
}


def find_optimal_k(X_scaled: np.ndarray, k_range=range(2, 9)) -> int:
    inertias, silhouettes = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels, sample_size=5000))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(list(k_range), inertias, "bo-")
    axes[0].set(title="Elbow Method", xlabel="k", ylabel="Inertia")
    axes[1].plot(list(k_range), silhouettes, "ro-")
    axes[1].set(title="Silhouette Score", xlabel="k", ylabel="Score")
    plt.tight_layout()
    plt.savefig("outputs/elbow_silhouette.png", dpi=150)
    plt.close()

    optimal_k = list(k_range)[int(np.argmax(silhouettes))]
    print(f"Optimal k = {optimal_k} (silhouette = {max(silhouettes):.4f})")
    return optimal_k


def segment(df: pd.DataFrame):
    import os; os.makedirs("outputs", exist_ok=True)

    X = df[FEATURES].fillna(df[FEATURES].median())
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    k = find_optimal_k(X_scaled)
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    df = df.copy()
    df["cluster"] = km.fit_predict(X_scaled)

    # Sort clusters by credit_score desc to assign meaningful labels
    cluster_order = (
        df.groupby("cluster")["credit_score"].mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    rank_map = {old: new for new, old in enumerate(cluster_order)}
    df["risk_tier"] = df["cluster"].map(rank_map)
    df["risk_label"] = df["risk_tier"].map(CLUSTER_LABELS)

    summary = df.groupby("risk_label")[FEATURES + ["loan_amount"]].mean().round(1)
    counts = df["risk_label"].value_counts()
    summary["count"] = counts
    print("\nCluster Summary:")
    print(summary.to_string())
    summary.to_csv("outputs/cluster_summary.csv")
    df.to_csv("outputs/segmented_applicants.csv", index=False)
    print("\nOutputs saved to outputs/")
    return df


if __name__ == "__main__":
    df = load_data()
    segment(df)
