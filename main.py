import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans


def load_and_preprocess(path):
    df = pd.read_csv(path)
    # keep a copy of the label for a posteriori analysis
    labels = df.get("faulty")

    # categorical encoding for context columns
    cat = pd.get_dummies(df[["equipment", "location"]], drop_first=True)

    # numeric features
    num_cols = ["temperature", "pressure", "vibration", "humidity"]
    X_num = df[num_cols]

    X = pd.concat([X_num, cat], axis=1)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return df, X, X_scaled, labels


def run_pca(X_scaled, n_components=2):
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    return X_pca


def run_tsne(X_scaled, n_components=2):
    tsne = TSNE(n_components=n_components, random_state=42, init="pca", learning_rate="auto")
    X_tsne = tsne.fit_transform(X_scaled)
    return X_tsne


def cluster_kmeans(X_scaled, n_clusters=3):
    km = KMeans(n_clusters=n_clusters, random_state=42)
    labels = km.fit_predict(X_scaled)
    return labels


def plot_2d(coords, color_labels, title, filename, hue_labels=None, palette="tab10"):
    plt.figure(figsize=(8, 6))
    dfp = pd.DataFrame(coords, columns=["x", "y"])
    dfp["cluster"] = color_labels
    if hue_labels is not None:
        dfp["hue"] = hue_labels
        sns.scatterplot(data=dfp, x="x", y="y", hue="cluster", style="hue", palette=palette, s=60)
    else:
        sns.scatterplot(data=dfp, x="x", y="y", hue="cluster", palette=palette, s=60)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def summarize_clusters(cluster_labels, faulty):
    dfc = pd.DataFrame({"cluster": cluster_labels, "faulty": faulty})
    print("Cluster vs faulty counts:\n", pd.crosstab(dfc["cluster"], dfc["faulty"]))


def main(csv_path):
    df, X, X_scaled, faulty = load_and_preprocess(csv_path)

    # PCA projection
    X_pca = run_pca(X_scaled)

    # t-SNE projection (slower, but often reveals local structure)
    X_tsne = run_tsne(X_scaled)

    # clustering
    k_labels = cluster_kmeans(X_scaled, n_clusters=3)

    # plots
    plot_2d(X_pca, faulty, "PCA Projection", "pca.png")
    plot_2d(X_tsne, faulty, "t-SNE Projection", "tsne.png")
    plot_2d(X_pca, k_labels, "KMeans Clustering", "kmeans.png", hue_labels=faulty)

    # summaries
    print("Generated: pca.png, tsne.png, kmeans.png")
    print("Dataset shape:", df.shape)
    summarize_clusters(k_labels, faulty)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unsupervised analysis for equipment anomaly dataset")
    parser.add_argument("csv", nargs="?", default="equipment_anomaly_data.csv", help="Path to the CSV file")
    args = parser.parse_args()
    main(args.csv)
