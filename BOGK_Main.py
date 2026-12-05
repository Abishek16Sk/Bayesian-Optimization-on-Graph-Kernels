import argparse
import json
import os
import warnings
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from scipy.optimize import linear_sum_assignment
from scipy.stats import norm, qmc
from sklearn.cluster import SpectralClustering
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.metrics import normalized_mutual_info_score, silhouette_score
from sklearn.manifold import SpectralEmbedding

ROOT = Path(__file__).resolve().parent.parent
KERNEL_DIR = Path(os.environ.get("BOGK_KERNEL_DIR", ROOT / "BO_kernel_npy"))
DATA_DIR = Path(os.environ.get("BOGK_DATA_DIR", ROOT / "downloaded_datasets"))
OUTPUT_DIR = Path(os.environ.get("BOGK_OUTPUT_DIR", Path(__file__).resolve().parent / "results"))
KERNEL_ORDER = ("wl", "sp", "nh", "propa", "pm", "os", "sm", "vh")
CLUSTER_COUNTS = {"BZR_MD": 2, "COX2_MD": 2, "DHFR": 2, "MSRC_9": 8, "IMDB-MULTI": 3, "ENZYMES": 6, "KKI": 2, "OHSU": 2, "Synthie": 4, "tumblr_ct1": 2}
DEFAULT_FLAGS = {"BZR_MD": "F", "COX2_MD": "F", "DHFR": "F", "MSRC_9": "F", "IMDB-MULTI": "T", "ENZYMES": "F", "KKI": "T", "OHSU": "T", "Synthie": "T", "tumblr_ct1": "T"}


def read_labels(dataset):
    label_file = DATA_DIR / dataset / f"{dataset}_graph_labels.txt"
    if label_file.exists():
        raw = np.loadtxt(label_file, dtype=np.int64, delimiter=",").reshape(-1)
    else:
        graph_file = DATA_DIR / f"{dataset}.txt"
        lines = graph_file.read_text(encoding="utf-8").splitlines()
        graph_count = int(lines[0].strip())
        labels = []
        cursor = 1
        for _ in range(graph_count):
            node_count, graph_label = map(int, lines[cursor].split()[:2])
            labels.append(graph_label)
            cursor += node_count + 1
        raw = np.asarray(labels, dtype=np.int64)
    return np.unique(raw, return_inverse=True)[1]


def load_datasets():
    datasets = {}
    rejected = []
    for dataset, n_clusters in CLUSTER_COUNTS.items():
        flag = DEFAULT_FLAGS[dataset]
        kernels = {}
        for kernel_name in KERNEL_ORDER:
            path = KERNEL_DIR / f"{dataset}_{flag}_{kernel_name}.npy"
            if not path.exists():
                alternate = list(KERNEL_DIR.glob(f"{dataset}_*_{kernel_name}.npy"))
                if len(alternate) != 1:
                    continue
                path = alternate[0]
            try:
                matrix = np.load(path, allow_pickle=False)
            except (ValueError, OSError) as error:
                rejected.append((path.name, str(error).splitlines()[0]))
                continue
            labels = read_labels(dataset)
            if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] != len(labels) or not np.isfinite(matrix).all():
                rejected.append((path.name, f"invalid matrix shape or values: {matrix.shape}"))
                continue
            kernels[kernel_name] = np.asarray(matrix, dtype=np.float64)
        if kernels:
            datasets[dataset] = {"labels": read_labels(dataset), "kernels": kernels, "n_clusters": n_clusters}
    return datasets, rejected


def thresholding(kernel_matrix, threshold):
    result = np.array(kernel_matrix, dtype=np.float64, copy=True)
    n = result.shape[0]
    count = min(int(threshold) + 1, n)
    selected = np.argpartition(result, -count, axis=0)[-count:, :]
    columns = np.broadcast_to(np.arange(n), selected.shape)
    thresholded = np.zeros_like(result)
    thresholded[selected, columns] = 1.0
    np.fill_diagonal(thresholded, 1.0)
    return np.maximum(thresholded, thresholded.T)


def hungarian_accuracy(labels, predictions):
    contingency = pd.crosstab(labels, predictions).to_numpy()
    rows, cols = linear_sum_assignment(-contingency)
    return float(contingency[rows, cols].sum() / len(labels))


def score_affinity(affinity, labels, n_clusters, seed):
    affinity = np.asarray(affinity, dtype=np.float64)
    affinity = (affinity + affinity.T) / 2.0
    np.maximum(affinity, 0.0, out=affinity)
    np.fill_diagonal(affinity, 1.0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Graph is not fully connected")
        prediction = SpectralClustering(n_clusters=n_clusters, affinity="precomputed", assign_labels="kmeans", n_init=10, random_state=seed).fit_predict(affinity)
    unique_count = len(np.unique(prediction))
    if 1 < unique_count < len(labels):
        distance = np.maximum(float(affinity.max()) - affinity, 0.0)
        np.fill_diagonal(distance, 0.0)
        silhouette = float(silhouette_score(distance, prediction, metric="precomputed"))
    else:
        silhouette = float("nan")
    return {"silhouette": silhouette, "nmi": float(normalized_mutual_info_score(labels, prediction)), "acc": hungarian_accuracy(labels, prediction)}


def combine_affinity(kernels, weights, thresholds):
    names = list(kernels)
    total = float(np.sum(weights))
    if not np.isfinite(total) or total <= 1e-12:
        raise ValueError("Kernel weights must have a positive finite sum")
    combined = None
    for index, name in enumerate(names):
        component = (float(weights[index]) / total) * thresholding(kernels[name], thresholds[index])
        combined = component if combined is None else combined + component
    return combined


def evaluate_weights(kernels, labels, n_clusters, weights, thresholds, seed):
    try:
        combined = combine_affinity(kernels, weights, thresholds)
    except ValueError:
        return {"silhouette": -1.0, "nmi": 0.0, "acc": 0.0}
    return score_affinity(combined, labels, n_clusters, seed)


def latin_hypercube(count, dimensions, seed):
    return qmc.LatinHypercube(d=dimensions, seed=seed).random(n=count)


def decode_candidate(unit, kernel_count, threshold_upper):
    weights = 0.04 + unit[:kernel_count] * (0.95 - 0.04)
    thresholds = 3 + np.floor(unit[kernel_count:] * (threshold_upper - 2)).astype(int)
    thresholds = np.clip(thresholds, 3, threshold_upper)
    return weights, thresholds


def run_bo(dataset_name, data, args):
    names = list(data["kernels"])
    dimensions = 2 * len(names)
    init_count = min(args.init, args.max_evaluations)
    initial = latin_hypercube(init_count, dimensions, args.seed)
    x_seen = []
    y_seen = []
    trace = []
    best = -np.inf
    best_parameters = None
    best_metrics = None
    stale = 0
    started = perf_counter()
    rss_start = psutil.Process().memory_info().rss / 1024**2

    def objective(unit):
        weights, thresholds = decode_candidate(unit, len(names), args.threshold_upper)
        metric = evaluate_weights(data["kernels"], data["labels"], data["n_clusters"], weights, thresholds, args.seed)
        return metric["silhouette"], weights, thresholds, metric

    for iteration in range(args.max_evaluations):
        if iteration < init_count:
            candidate = initial[iteration]
        else:
            x_array = np.asarray(x_seen)
            y_array = np.asarray(y_seen, dtype=np.float64).reshape(-1, 1)
            model = GaussianProcessRegressor(kernel=ConstantKernel(1.0) * Matern(length_scale=np.ones(dimensions), nu=2.5) + WhiteKernel(noise_level=1e-5), normalize_y=True, random_state=args.seed, n_restarts_optimizer=0)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                model.fit(x_array, y_array)
            candidate_pool = qmc.Sobol(d=dimensions, scramble=True, seed=args.seed + iteration).random_base2(m=args.candidate_power)
            mean, std = model.predict(candidate_pool, return_std=True)
            improvement = mean.reshape(-1) - float(np.max(y_seen)) - args.xi
            z = improvement / np.maximum(std, 1e-12)
            expected_improvement = improvement * norm.cdf(z) + std * norm.pdf(z)
            expected_improvement[std < 1e-12] = 0.0
            expected_improvement[np.min(np.linalg.norm(candidate_pool[:, None, :] - x_array[None, :, :], axis=2), axis=1) < 1e-7] = -np.inf
            candidate = candidate_pool[int(np.argmax(expected_improvement))]
        objective_value, weights, thresholds, metrics = objective(candidate)
        if not np.isfinite(objective_value):
            objective_value = -1.0
        x_seen.append(candidate.tolist())
        y_seen.append(objective_value)
        improved = objective_value > best + args.tolerance
        if improved:
            best = objective_value
            best_parameters = {"weights": weights.tolist(), "thresholds": thresholds.tolist(), "kernels": names}
            best_metrics = metrics
            stale = 0
        else:
            stale += 1
        trace.append({"dataset": dataset_name, "iteration": iteration + 1, "objective_silhouette": objective_value, "best_silhouette": best, "nmi": metrics["nmi"], "acc": metrics["acc"], "improved": improved})
        print(f"{dataset_name} | iteration {iteration + 1}/{args.max_evaluations} | score={objective_value:.5f} | best={best:.5f} | patience={stale}/{args.patience}", flush=True)
        if iteration + 1 >= args.min_evaluations and stale >= args.patience:
            break
    runtime = perf_counter() - started
    rss_after = psutil.Process().memory_info().rss / 1024**2
    return {"parameters": best_parameters, "metrics": best_metrics, "trace": trace, "runtime_sec": runtime, "rss_start_mb": rss_start, "rss_end_mb": rss_after, "rss_delta_mb": rss_after - rss_start, "stop_reason": "patience" if len(trace) < args.max_evaluations else "maximum_evaluations"}


def baseline_rows(dataset_name, data, seed):
    results = []
    threshold = 7
    thresholded = {name: thresholding(matrix, threshold) for name, matrix in data["kernels"].items()}
    for name, affinity in thresholded.items():
        metrics = score_affinity(affinity, data["labels"], data["n_clusters"], seed)
        results.append({"dataset": dataset_name, "stage": "baseline", "method": f"kernel_{name}", "threshold": threshold, **metrics})
    uniform_affinity = np.mean(list(thresholded.values()), axis=0)
    metrics = score_affinity(uniform_affinity, data["labels"], data["n_clusters"], seed)
    results.append({"dataset": dataset_name, "stage": "baseline", "method": "uniform_combination", "threshold": threshold, **metrics})
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=list(CLUSTER_COUNTS), default=list(CLUSTER_COUNTS))
    parser.add_argument("--max-evaluations", type=int, default=100)
    parser.add_argument("--min-evaluations", type=int, default=20)
    parser.add_argument("--init", type=int, default=12)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--threshold-upper", type=int, default=15)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--candidate-power", type=int, default=8)
    parser.add_argument("--xi", type=float, default=0.01)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    args = parser.parse_args()
    if not 1 <= args.init <= args.max_evaluations or not 3 <= args.threshold_upper <= 100 or args.min_evaluations < args.init:
        parser.error("Require 1 <= init <= max_evaluations, 3 <= threshold-upper <= 100, and min-evaluations >= init")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    datasets, rejected = load_datasets()
    selected = {name: datasets[name] for name in args.datasets if name in datasets}
    if not selected:
        raise FileNotFoundError(f"No requested datasets loaded from {KERNEL_DIR} and {DATA_DIR}")
    print(f"Loaded {len(selected)} datasets: {', '.join(selected)}")
    print(f"Rejected malformed kernel files: {len(rejected)}")
    all_baseline = []
    all_final = []
    all_trace = []
    reports = {}
    cluster_assignments = []
    for name, data in selected.items():
        print(f"Starting {name}: n={len(data['labels'])}, kernels={len(data['kernels'])}, k={data['n_clusters']}", flush=True)
        all_baseline.extend(baseline_rows(name, data, args.seed))
        report = run_bo(name, data, args)
        reports[name] = {key: value for key, value in report.items() if key != "trace"}
        all_trace.extend(report["trace"])
        parameters = report["parameters"]
        final_affinity = combine_affinity(data["kernels"], parameters["weights"], parameters["thresholds"])
        final_affinity = (final_affinity + final_affinity.T) / 2.0
        np.maximum(final_affinity, 0.0, out=final_affinity)
        np.fill_diagonal(final_affinity, 1.0)
        predictions = SpectralClustering(n_clusters=data["n_clusters"], affinity="precomputed", assign_labels="kmeans", n_init=10, random_state=args.seed).fit_predict(final_affinity)
        cluster_assignments.extend({"dataset": name, "graph_index": index, "true_label": int(data["labels"][index]), "predicted_cluster": int(predictions[index])} for index in range(len(predictions)))
        embedding = SpectralEmbedding(n_components=2, affinity="precomputed", random_state=args.seed).fit_transform(final_affinity)
        figure, axis = plt.subplots(figsize=(7, 6))
        points = axis.scatter(embedding[:, 0], embedding[:, 1], c=predictions, cmap="tab20", s=24, alpha=0.85, linewidths=0)
        axis.set(xlabel="Spectral embedding 1", ylabel="Spectral embedding 2", title=f"Optimized BOGK clusters: {name}")
        figure.colorbar(points, ax=axis, label="Predicted cluster")
        figure.tight_layout()
        figure.savefig(OUTPUT_DIR / f"clusters_{name}.png", dpi=180)
        plt.close(figure)
        all_final.append({"dataset": name, "stage": "optimized", "method": "bayesian_combination", "threshold": None, **report["metrics"], "evaluations": len(report["trace"]), "runtime_sec": report["runtime_sec"], "rss_delta_mb": report["rss_delta_mb"], "stop_reason": report["stop_reason"], "weights": json.dumps(report["parameters"]["weights"]), "kernel_names": json.dumps(report["parameters"]["kernels"]), "thresholds": json.dumps(report["parameters"]["thresholds"])})
        print(f"Finished {name}: stopped after {len(report['trace'])} evaluations ({report['stop_reason']})", flush=True)
    results = pd.DataFrame(all_baseline + all_final)
    trace_frame = pd.DataFrame(all_trace)
    results.to_csv(OUTPUT_DIR / "metrics_baseline_vs_optimized.csv", index=False)
    trace_frame.to_csv(OUTPUT_DIR / "bayesian_optimization_trace.csv", index=False)
    pd.DataFrame(cluster_assignments).to_csv(OUTPUT_DIR / "final_cluster_assignments.csv", index=False)
    (OUTPUT_DIR / "run_profile.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "rejected_kernel_files.json").write_text(json.dumps(rejected, indent=2), encoding="utf-8")
    for name, group in trace_frame.groupby("dataset"):
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.plot(group["iteration"], group["best_silhouette"], marker=".")
        axis.set(xlabel="Bayesian optimization evaluation", ylabel="Best silhouette score", title=f"BOGK convergence: {name}")
        axis.grid(True, alpha=0.3)
        figure.tight_layout()
        figure.savefig(OUTPUT_DIR / f"convergence_{name}.png", dpi=160)
        plt.close(figure)
    print("\nBaseline vs optimized metrics")
    print(results[["dataset", "stage", "method", "silhouette", "nmi", "acc"]].to_string(index=False))
    print(f"\nResults saved under {OUTPUT_DIR}")


if __name__ == "__main__":
    main()


