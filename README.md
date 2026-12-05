# Bayesian Optimization on Graph Kernels (BOGK)

BOGK evaluates graph kernels individually and learns a weighted, thresholded combination for spectral clustering. The repository includes a Colab notebook with the complete workflow and saved outputs embedded, so the results can be inspected without running the experiment.

## Open the notebook

Open [`BOGK.ipynb`](BOGK.ipynb) on GitHub, then choose **Open in Colab** (or in Colab select **File → Open notebook → GitHub** and enter this repository). The metrics, optimization progress, cluster plots, and profiling tables are saved in the notebook outputs.

## Method and stopping rule

For each dataset, the program reports individual-kernel baselines, a uniform combination, and a Bayesian-optimized combination. The search optimizes Silhouette Score using Gaussian-process Bayesian optimization with expected improvement and a Latin-hypercube warm start. It stops after a minimum number of evaluations when the best objective has not improved for the configured patience period, or at the 100-evaluation maximum. NMI and Hungarian-matched ACC are measured for comparison; they are not fed into the optimizer. Final labels are produced with spectral clustering.

The demonstration covers BZR_MD, COX2_MD, DHFR, MSRC_9, IMDB-MULTI, ENZYMES, KKI, OHSU, Synthie, and tumblr_ct1. The notebook shows the per-method metrics, cross-dataset averages, Bayesian optimization traces, individual convergence curves, final predicted-cluster embeddings, graph-level assignments, and runtime/memory measurements.

## Reproduce in Colab

1. Open the notebook in Colab and run its setup and results cells to inspect the embedded demonstration.
2. To run the experiment again, upload `BOGK_Colab_Data.zip` when prompted by the final cell, then set `RUN_FRESH_EXPERIMENT = True` and run it. The archive should contain `BO_kernel_npy/` and `downloaded_datasets/` directories. It is kept outside this source repository because it contains the project data.
3. Run the results cells again to display the newly generated tables and figures.

The archive is about 87 MB. Avoid committing it to GitHub. Malformed kernel files are reported and skipped by the loader; the notebook records the two rejected files for the demonstration.

## Run locally

Install dependencies with `pip install -r requirements.txt`. Place `BO_kernel_npy/` and `downloaded_datasets/` alongside the project directory, or set `BOGK_KERNEL_DIR`, `BOGK_DATA_DIR`, and `BOGK_OUTPUT_DIR` to their locations. Then run:

```bash
python BOGK_Main.py
```

Results are written to `results/`. The output includes metric CSVs, a Bayesian optimization trace, convergence figures, per-graph final cluster assignments, final cluster visualization for every dataset, runtime/memory profiles, and rejected-input diagnostics.

## Source and data

The implementation is based on the original project files supplied for this work. See [LICENSE](LICENSE) and [README_original.md](README_original.md). Dataset and kernel archives are intentionally excluded from this repository; obtain and use them according to their original terms.
