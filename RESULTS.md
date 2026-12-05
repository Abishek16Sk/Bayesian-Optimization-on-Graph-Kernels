# BOGK Results

This page shows the saved output from the ten-dataset run. Tables and images display directly on GitHub; no notebook preview or code execution is needed.

## What is compared

For each dataset, the **uniform baseline** averages all available thresholded kernels with equal weights. The **optimized combination** uses the settings found by Bayesian Optimization. Silhouette Score is the search objective. NMI and ACC are reported for evaluation. Individual kernel results are in [`metrics_baseline_vs_optimized.csv`](results/metrics_baseline_vs_optimized.csv).

| Stage | Mean Silhouette | Mean NMI | Mean ACC |
|---|---:|---:|---:|
| Uniform baseline | 0.0893 | 0.1501 | 0.5256 |
| Optimized combination | 0.1585 | 0.1528 | 0.5332 |

These values average the ten datasets. Individual scores are below.

## Results by dataset

| Dataset | Baseline Silhouette | Optimized Silhouette | Baseline NMI | Optimized NMI | Baseline ACC | Optimized ACC | BO evaluations | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BZR_MD | 0.0477 | 0.0833 | 0.0047 | 0.0210 | 0.5163 | 0.5588 | 32 | 4.10 |
| COX2_MD | 0.0504 | 0.1064 | 0.0233 | 0.0179 | 0.5875 | 0.5776 | 64 | 9.67 |
| DHFR | 0.0205 | 0.0378 | 0.0033 | 0.0035 | 0.5331 | 0.5198 | 40 | 13.43 |
| MSRC_9 | 0.3100 | 0.5031 | 0.8400 | 0.8772 | 0.7873 | 0.8914 | 40 | 5.13 |
| IMDB-MULTI | 0.0237 | 0.0535 | 0.0177 | 0.0139 | 0.3760 | 0.3873 | 50 | 43.33 |
| ENZYMES | 0.0629 | 0.1239 | 0.0804 | 0.0682 | 0.2900 | 0.2600 | 43 | 11.48 |
| KKI | 0.1362 | 0.2345 | 0.0055 | 0.0012 | 0.5542 | 0.5181 | 28 | 2.26 |
| OHSU | 0.1405 | 0.2577 | 0.0219 | 0.0219 | 0.5823 | 0.5823 | 50 | 5.61 |
| Synthie | 0.0547 | 0.1088 | 0.5016 | 0.5024 | 0.5225 | 0.5275 | 35 | 6.39 |
| tumblr_ct1 | 0.0467 | 0.0761 | 0.0027 | 0.0007 | 0.5067 | 0.5094 | 46 | 8.48 |

## Optimization progress

The plot shows the best Silhouette Score found as the search proceeds for each dataset. The search stops after the configured patience period without improvement, subject to the 100-evaluation maximum.

![Bayesian Optimization progress for all datasets](results/bayesian_optimization_trace.png)

Individual saved convergence plots:

### BZR_MD
![Convergence for BZR_MD](results/convergence_BZR_MD.png)

### COX2_MD
![Convergence for COX2_MD](results/convergence_COX2_MD.png)

### DHFR
![Convergence for DHFR](results/convergence_DHFR.png)

### MSRC_9
![Convergence for MSRC_9](results/convergence_MSRC_9.png)

### IMDB-MULTI
![Convergence for IMDB-MULTI](results/convergence_IMDB-MULTI.png)

### ENZYMES
![Convergence for ENZYMES](results/convergence_ENZYMES.png)

### KKI
![Convergence for KKI](results/convergence_KKI.png)

### OHSU
![Convergence for OHSU](results/convergence_OHSU.png)

### Synthie
![Convergence for Synthie](results/convergence_Synthie.png)

### tumblr_ct1
![Convergence for tumblr_ct1](results/convergence_tumblr_ct1.png)

## Final clusters

Each point is one graph. Its plotted position comes from a two-dimensional spectral embedding of the optimized combined affinity matrix. Colors show predicted clusters. The CSV contains the predicted cluster for every graph.

### BZR_MD
![Final clusters for BZR_MD](results/clusters_BZR_MD.png)

### COX2_MD
![Final clusters for COX2_MD](results/clusters_COX2_MD.png)

### DHFR
![Final clusters for DHFR](results/clusters_DHFR.png)

### MSRC_9
![Final clusters for MSRC_9](results/clusters_MSRC_9.png)

### IMDB-MULTI
![Final clusters for IMDB-MULTI](results/clusters_IMDB-MULTI.png)

### ENZYMES
![Final clusters for ENZYMES](results/clusters_ENZYMES.png)

### KKI
![Final clusters for KKI](results/clusters_KKI.png)

### OHSU
![Final clusters for OHSU](results/clusters_OHSU.png)

### Synthie
![Final clusters for Synthie](results/clusters_Synthie.png)

### tumblr_ct1
![Final clusters for tumblr_ct1](results/clusters_tumblr_ct1.png)

## Search and profiling details

Runtime profile includes elapsed time, stopping reason, and process memory values. Full records are in [`run_profile.json`](results/run_profile.json).

| Dataset | Evaluations | Stop reason | Runtime (s) | Memory change (MB) |
|---|---:|---|---:|---:|
| BZR_MD | 32 | patience | 4.10 | 6.81 |
| COX2_MD | 64 | patience | 9.67 | 1.43 |
| DHFR | 40 | patience | 13.43 | 0.27 |
| MSRC_9 | 40 | patience | 5.13 | 1.08 |
| IMDB-MULTI | 50 | patience | 43.33 | 2.38 |
| ENZYMES | 43 | patience | 11.48 | 1.32 |
| KKI | 28 | patience | 2.26 | 1.15 |
| OHSU | 50 | patience | 5.61 | 2.20 |
| Synthie | 35 | patience | 6.39 | 2.56 |
| tumblr_ct1 | 46 | patience | 8.48 | -0.18 |

Input checks skipped two malformed kernel files. See [`rejected_kernel_files.json`](results/rejected_kernel_files.json). Final cluster labels are in [`final_cluster_assignments.csv`](results/final_cluster_assignments.csv).

## Open the runnable notebook

[Open BOGK.ipynb in Google Colab](https://colab.research.google.com/github/Abishek16Sk/Bayesian-Optimization-on-Graph-Kernels/blob/main/BOGK.ipynb) · [View notebook source](BOGK.ipynb).
