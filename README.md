# Bayesian Optimization on Graph Kernels

## About this project

This project is based on the BOGK method from Ouyang, Zhang, and Fan. BOGK combines graph similarity matrices and uses Bayesian Optimization to find useful combination settings for graph-level clustering.

We used the original project code as our starting point, then adapted it into a runnable, documented workflow. The notebook contains the saved results from a run on ten datasets. Tables and graphs are already visible when the notebook is opened.

## Why we used this method

Each graph kernel describes similarity between graphs in a different way. Choosing one kernel may miss useful patterns captured by another. BOGK combines multiple kernel similarity matrices and uses Bayesian Optimization to search for settings that produce better clusters. This helps reduce manual trial and error when selecting the kernel combination.

In our implementation, kernel matrices are thresholded and combined using weights. Spectral Clustering then assigns each graph to a cluster. The Bayesian Optimization objective is Silhouette Score. NMI and ACC are calculated to compare the resulting clusters with the provided dataset labels; they are reported as evaluation measures and are not used to guide the search.

## What we added

The following additions make the project easier to run, inspect, and present:

- **Adaptive stopping:** the search can stop after the minimum number of evaluations when the best Silhouette Score has not improved for a set number of tries. A maximum of 100 evaluations is kept as a safety limit.
- **Progress tracking:** each optimization evaluation and best-so-far score are saved in a trace file and shown in convergence plots.
- **Kernel-by-kernel baselines:** every available kernel is evaluated on its own, alongside a uniform combination and the optimized combination.
- **More evaluation results:** Silhouette Score, NMI, and ACC are reported for the baseline and optimized stages.
- **Runtime and memory profiling:** per-dataset runtime, memory use, evaluation count, and stopping reason are saved.
- **Visible final clusters:** cluster assignments are saved as a CSV, and a spectral embedding plot is generated for every dataset.
- **Input checks:** missing, malformed, or incorrectly shaped kernel files are recorded and skipped so valid inputs can still be processed.
- **Colab notebook:** explanations, result tables, optimization plots, cluster plots, and profiling details are collected in one notebook with saved outputs.

These additions support the experiment and its presentation. They should not be read as features claimed by the original paper.

## Paper and implementation note

This project is an implementation based on the paper below, with additional workflow and reporting features. The parameter search, data handling, and evaluation setup here may differ from the paper's exact experimental protocol, so the results should be described as results from this project implementation rather than an exact reproduction unless each paper setting has been independently matched.

> Chao Ouyang, Haijun Zhang, and Jicong Fan. “BOGK: Bayesian Optimization-Driven Graph Kernel Ensemble for Graph-Level Clustering.” *IEEE Transactions on Knowledge and Data Engineering*, 2026. [IEEE Xplore record](https://ieeexplore.ieee.org/document/11367284).

## Datasets and results

The saved run covers ten datasets: BZR_MD, COX2_MD, DHFR, MSRC_9, IMDB-MULTI, ENZYMES, KKI, OHSU, Synthie, and tumblr_ct1. The available kernel count differs by dataset. Two malformed kernel files were skipped and are listed in the results folder.

### View results directly on GitHub

Open [RESULTS.md](RESULTS.md) for readable score tables and plots directly on GitHub. It does not depend on GitHub's notebook preview.

Download the [project presentation](BOGK_Project_Presentation.pptx) for a short explanation of the paper, method, added features, and results.

### Open the runnable notebook

Open [BOGK.ipynb](BOGK.ipynb) in Google Colab to view the workflow and run it again:

- Per-kernel, uniform-combination, and optimized-combination scores
- Silhouette Score, NMI, and ACC
- Average scores across datasets
- Bayesian Optimization progress and per-dataset convergence plots
- Final cluster visualizations and graph-level assignments
- Runtime and memory information

## Run the notebook in Colab

The notebook's saved outputs can be viewed without running the experiment. To run it again:

1. Open `BOGK.ipynb` in Colab.
2. Upload `BOGK_Colab_Data.zip` when prompted. It should contain `BO_kernel_npy/` and `downloaded_datasets/` folders.
3. In the last code cell, set `RUN_FRESH_EXPERIMENT = True` and run it.
4. Run the results cells again to display the new outputs.

The data archive is about 87 MB and is not included in this repository.

## Run locally

Install the packages:

```bash
pip install -r requirements.txt
```

Place `BO_kernel_npy/` and `downloaded_datasets/` beside the project, then run:

```bash
python BOGK_Main.py
```

Results are saved in `results/`. If your data folders are in other locations, set `BOGK_KERNEL_DIR` and `BOGK_DATA_DIR` to those paths.

## Main files

- `BOGK_Main.py` — main experiment and result generation
- `BO_test5_more_kernels.py` — original supporting implementation
- `BOGK.ipynb` — Colab notebook and saved outputs
- `results/` — metric tables, plots, cluster assignments, and run details
- `README_original.md` — notes from the original project

Dataset and kernel files are not included. Use them according to their original terms. See [LICENSE](LICENSE) for license information.
