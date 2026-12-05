# BOGK
BOGK: Bayesian Optimization-Driven Graph Kernel Ensemble for Graph-level Clustering
<p>
<h3>Requirements:</h3>
botorch                   0.4.0 <br>
cython                    3.0.10<br>
emcee                     3.1.6<br>
emukit                    0.4.10<br>
gpy                       1.13.1<br>
gpytorch                  1.4.0<br>
grakel                    0.1.10<br>
matplotlib                3.3.4<br>
networkx                  3.2.1<br>
nextorch                  0.4.0<br>
numpy                     1.26.4<br>
pandas                    2.2.2<br>
pytorch                   1.11.0              py3.9_cpu_0<br>
scikit-learn              1.4.2<br>
scipy                     1.10.0<br>
Note that one should add this line <code>self.maps_ = maps</code> in <code>sklearn/cluster/_spectral.py/fit(self, X, y=None)</code> before <code>return self</code>.
</p>
<h3>Usage:</h3>
We present two datasets and their usage as examples. For ENZYMES, run <code>python BO_test5_more_kernels.py --DS ENZYMES --n_clusters 6</code> under 10 different seeds (one can change the seed in <code>args.seed</code>). For OHSU, run <code>python BO_test5_more_kernels.py --DS OHSU --n_clusters 2 --flag</code> under 10 different seeds. For other datasets, follow <strong>Experimental Settings-Implementation Details</strong> in our paper and <code>arg_parse()</code> in our code. One can calculate the similarity matrix via <code>GraKeL</code> library and save it as <code>.npy</code> to folder <code>BO_kernel_npy</code> (one can refer to <code>compute_kernels()</code> to utilize <code>GraKeL</code>). Meanwhile, one can obtain the optimal ACC and NMI in <code>args.save_file</code> using the optimal value of objective function.
The flag for each dataset is listed as follows:


| Dataset      | flag | n_clusters |
| ----------- | ----------- | ----------- |
| BZR_MD      | False       | 2|
| COX2   |    False     | 2|
| DHFR      | False       | 2|
| MSRC_9   |    False     | 8|
| IMDB-MULTI      | True    | 3|
| ENZYMES   |    False     | 6|
| KKI      | True       | 2|
| OHSU   |    True     |2|
| Synthie      | True       | 4|
| tumblr_ct1   |    True     |2|
