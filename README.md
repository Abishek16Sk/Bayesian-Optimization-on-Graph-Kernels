# Bayesian Optimization on Graph Kernels

## About the project

This project tests graph kernels for grouping similar graphs. It first checks each kernel on its own. Then Bayesian Optimization searches for a useful combination of kernels. Spectral Clustering uses that combination to create the final groups.

The project adds an automatic stopping rule, progress plots, runtime and memory information, and final cluster visualizations. The notebook includes the outputs from a completed run on ten datasets.

## View the results

Open [BOGK.ipynb](BOGK.ipynb) in Google Colab. The tables and graphs are already saved in the notebook, so they can be viewed without running the experiment again.

The notebook shows:

- Results for each graph kernel and the combined kernels
- Silhouette Score, NMI, and ACC
- Bayesian Optimization progress and convergence plots
- Final cluster plots for all ten datasets
- Runtime, memory, and final cluster assignments

## How the method works

Bayesian Optimization tries different kernel weights and thresholds. It uses Silhouette Score to decide which combination to try next. NMI and ACC are also reported to help compare the results.

The search stops when the score has not improved for a set number of tries, after the minimum number of tries has been reached. It also has a maximum of 100 tries as a safety limit. This means the search can stop early when it no longer finds better results.

The ten datasets are BZR_MD, COX2_MD, DHFR, MSRC_9, IMDB-MULTI, ENZYMES, KKI, OHSU, Synthie, and tumblr_ct1. The number of available kernels differs by dataset.

## Run it again in Colab

1. Open the notebook in Colab.
2. To run a new experiment, upload `BOGK_Colab_Data.zip` when asked. It should contain the `BO_kernel_npy/` and `downloaded_datasets/` folders.
3. In the last code cell, change `RUN_FRESH_EXPERIMENT` to `True` and run the cell.
4. Run the results cells again to show the new tables and graphs.

The data archive is about 87 MB and is not included in this repository. Two malformed kernel files were skipped in the saved run and are listed in the results folder.

## Run it on your computer

Install the required packages:

```bash
pip install -r requirements.txt
```

Put the `BO_kernel_npy/` and `downloaded_datasets/` folders beside the project, then run:

```bash
python BOGK_Main.py
```

The program saves its tables, plots, and other results in the `results/` folder. If your data folders are somewhere else, set `BOGK_KERNEL_DIR` and `BOGK_DATA_DIR` to their locations.

## Project files

- `BOGK_Main.py` — main program
- `BO_test5_more_kernels.py` — additional kernel implementation
- `BOGK.ipynb` — Colab notebook with explanations and saved results
- `results/` — metrics, plots, cluster assignments, and run details
- `README_original.md` — original project notes

The project uses the original implementation as its starting point. Dataset and kernel files are not included; use them according to their original terms. See [LICENSE](LICENSE) for license information.
