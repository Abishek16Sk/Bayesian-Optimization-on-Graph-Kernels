import numpy as np
from nextorch import plotting, bo, doe, utils, io
from nextorch.parameter import Parameter, ParameterSpace
from util_grakel import load_data_
from util import load_data
import numpy as np
import networkx as nx
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import SpectralClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, normalized_mutual_info_score
from grakel import Graph
from grakel.kernels import WeisfeilerLehman, VertexHistogram, ShortestPath, GraphletSampling, NeighborhoodHash, Propagation, PyramidMatch, MultiscaleLaplacian, RandomWalk, OddSth
from grakel.kernels import SvmTheta, SubgraphMatching, NeighborhoodSubgraphPairwiseDistance, HadamardCode, EdgeHistogram
import copy
import argparse
import warnings
warnings.filterwarnings('ignore')

def acc_hungarian(y_true, y_pred):
    """
    Calculate clustering accuracy. Require scikit-learn installed
    """
    y_true = y_true.astype(np.int64)
    assert y_pred.size == y_true.size
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    ind = linear_sum_assignment(w.max() - w)
    ind = np.asarray(ind)
    ind = np.transpose(ind)
    return sum([w[i, j] for i, j in ind]) * 1.0 / y_pred.size

def thresholding(kernel_matrix, thr):
    for j in range(kernel_matrix.shape[0]):
        indices = kernel_matrix[:, j].argsort()[-(thr+1):].tolist()
        other_indices = list(set(list(range(kernel_matrix.shape[0]))).difference(set(indices)))
        for ind in indices:
            kernel_matrix[ind][j] = 1.0
        for oi in other_indices:
            kernel_matrix[oi][j] = 0.0
        kernel_matrix[j][j] = 1.0
    kernel_matrix = kernel_matrix + np.multiply(kernel_matrix.T, (kernel_matrix.T > kernel_matrix)) - np.multiply(kernel_matrix, (kernel_matrix.T > kernel_matrix)) 
    return kernel_matrix

def compute_kernels(g_list, dataset_name_, flag_):
    '''
    g_grakel_list = []
    for g in g_list:
        node_label_dict = {}
        for i in range(len(g.g.nodes())):
            node_label_dict[i] = g.node_tags[i]
        edge_label_dict = {}
        for edge in g.g.edges:
            ####g.edge_tags[edge] g.edge_tags[(edge[1], edge[0])]
            edge_label_dict[edge] = 1
            edge_label_dict[(edge[1], edge[0])] = 1
        G = Graph(g.adj_mat_numpy_array, node_labels=node_label_dict, edge_labels=edge_label_dict)
        g_grakel_list.append(G)
    '''
    '''
    WL = WeisfeilerLehman(n_iter=4, normalize=True)
    kernel_matrix_wl = WL.fit_transform(g_grakel_list)
    #kernel_matrix_wl = WL.transform(g_grakel_list)
    
    SP = ShortestPath(normalize=True)
    kernel_matrix_sp = SP.fit_transform(g_grakel_list)
    #kernel_matrix_sp = SP.transform(g_grakel_list)
    
    NH = NeighborhoodHash(normalize=True, random_state=0)
    kernel_matrix_nh = NH.fit_transform(g_grakel_list)
    #kernel_matrix_nh = NH.transform(g_grakel_list)
    
    Propa = Propagation(normalize=True, random_state=0)
    kernel_matrix_propa = Propa.fit_transform(g_grakel_list)
    #kernel_matrix_propa = Propa.transform(g_grakel_list)
    
    PM = PyramidMatch(normalize=True)
    kernel_matrix_pm = PM.fit_transform(g_grakel_list)
    #kernel_matrix_pm = PM.transform(g_grakel_list)
    
    OS = OddSth(normalize=True)
    kernel_matrix_os = OS.fit_transform(g_grakel_list)
    #kernel_matrix_os = OS.transform(g_grakel_list)
    
    SM = SubgraphMatching(normalize=True)
    kernel_matrix_sm = SM.fit_transform(g_grakel_list)
    #kernel_matrix_sm = SM.transform(g_grakel_list)
    
    VH = VertexHistogram(normalize=True)
    kernel_matrix_vh = VH.fit_transform(g_grakel_list)
    #kernel_matrix_vh = VH.transform(g_grakel_list)
    '''
    dir_ = 'BO_kernel_npy/'
    #Note that in BZR_MD, COX2_MD and IMDB-MULTI, we do not apply 'sm'(Subgraph Matching kernel). Please edit the code correspondingly if you want to run on these datasets.
    kernel_name = ['wl', 'sp', 'nh', 'propa', 'pm', 'os', 'sm', 'vh']
    load_name = [dir_ + dataset_name_ + '_' + str(flag_)[0] + '_' + kernel_name[i] + '.npy' for i in range(len(kernel_name))]
    kernel_matrix_wl, kernel_matrix_sp, kernel_matrix_nh, kernel_matrix_propa, kernel_matrix_pm, kernel_matrix_os, kernel_matrix_sm, kernel_matrix_vh = np.load(load_name[0]), np.load(load_name[1]), np.load(load_name[2]), np.load(load_name[3]), np.load(load_name[4]), np.load(load_name[5]), np.load(load_name[6]), np.load(load_name[7])
    #Note that in BZR_MD, COX2_MD and IMDB-MULTI, we do not apply 'sm'(Subgraph Matching kernel). Please edit the code correspondingly if you want to run on these datasets.
    return kernel_matrix_wl, kernel_matrix_sp, kernel_matrix_nh, kernel_matrix_propa, kernel_matrix_pm, kernel_matrix_os, kernel_matrix_sm, kernel_matrix_vh

def arg_parse():
    parser = argparse.ArgumentParser(description='BOGK')
    parser.add_argument('--DS', type=str, default='OHSU', help='Dataset')
    parser.add_argument('--flag', action='store_true', help='If using this argument, the flag will be set True')
    parser.add_argument('--epoch', type=int, default=2400)
    parser.add_argument('--init', type=int, default=20, help='Initial points for Latin Hypercube')
    parser.add_argument('--obj_func', type=str, help='Objective Function', choices=['SC', 'CH'], default='SC')
    parser.add_argument('--seed', type=int, default=10, help='You should perform 10 runs under different seeds and calculate the mean ACC and the mean NMI')
    parser.add_argument('--threshold_upper', type=int, default=15, help='The range of threshold is [3-15] by default')
    parser.add_argument('--n_clusters', type=int, default=2, help='Please refer to Table 6 in Appendix A to check n_clusters')
    parser.add_argument('--save_file', type=str, default='default/EI-OHSU-8kernels-thresholding-T-CH-2400-seed10-thr3`15.txt', help='Train_Log')

    return parser.parse_args()

if __name__ == '__main__':
    args = arg_parse()
    dataset_name = args.DS
    flag = args.flag
    if dataset_name not in ['COX2_MD', 'BZR_MD', 'DHFR', 'MSRC_9', 'IMDB-MULTI', 'tumblr_ct1', 'OHSU', 'KKI']:
        g_list, num_graph_classes, num_node_classes = load_data(dataset_name, degree_as_tag=flag, use_one_hot=True, feature_length=5, walk_length=5)
    else:
        g_list, num_graph_classes, num_node_classes = load_data_(dataset_name, degree_as_tag=flag)
    #Note that in BZR_MD, COX2_MD and IMDB-MULTI, we do not apply 'sm'(Subgraph Matching kernel). Please edit the code correspondingly if you want to run on these datasets.
    k_wl, k_sp, k_nh, k_propa, k_pm, k_os, k_sm, k_vh = compute_kernels(g_list, dataset_name, flag)
    ground_truth = np.array([g.label for g in g_list])
    x_intermediate = []
    y_intermediate = []

    def black_box_function(x):
        """Function with unknown internals we wish to MAXIMIZE.
        """
        res = []
        for i in range(len(x)):
            #Note that in BZR_MD, COX2_MD and IMDB-MULTI, we do not apply 'sm'(Subgraph Matching kernel). Please edit the code correspondingly if you want to run on these datasets.
            k_wl_copy, k_sp_copy, k_nh_copy, k_propa_copy, k_pm_copy, k_os_copy, k_sm_copy, k_vh_copy = copy.deepcopy(k_wl), copy.deepcopy(k_sp), copy.deepcopy(k_nh), copy.deepcopy(k_propa), copy.deepcopy(k_pm), copy.deepcopy(k_os), copy.deepcopy(k_sm), copy.deepcopy(k_vh)
            k_wl_, k_sp_, k_nh_, k_propa_, k_pm_, k_os_, k_sm_, k_vh_ = thresholding(k_wl_copy, int(x[i, :][8])), thresholding(k_sp_copy, int(x[i, :][9])), thresholding(k_nh_copy, int(x[i, :][10])), thresholding(k_propa_copy, int(x[i, :][11])), thresholding(k_pm_copy, int(x[i, :][12])), thresholding(k_os_copy, int(x[i, :][13])), thresholding(k_sm_copy, int(x[i, :][14])), thresholding(k_vh_copy, int(x[i, :][15]))
            s = x[i, :][0] + x[i, :][1] + x[i, :][2] + x[i, :][3] + x[i, :][4] + x[i, :][5] + x[i, :][6] + x[i, :][7]
            if s <= 1e-8:
                res.append([-10000])
                continue
            total_k_matrix = (x[i, :][0]/s) * k_wl_ + (x[i, :][1]/s) * k_sp_ + (x[i, :][2]/s) * k_nh_ + (x[i, :][3]/s) * k_propa_ + (x[i, :][4]/s) * k_pm_ + (x[i, :][5]/s) * k_os_ + (x[i, :][6]/s) * k_sm_ + (x[i, :][7]/s) * k_vh_
            sc = SpectralClustering(n_clusters=args.n_clusters, affinity='precomputed', n_init=10)
            sc_pred = sc.fit(total_k_matrix)
            feature_matrix = sc_pred.maps_
            y_pred = sc_pred.labels_
            unique_elements, unique_indices = np.unique(y_pred, return_inverse=True)
            num_unique_elements = len(unique_elements)
            if num_unique_elements == 1:
                continue
            silhouette_avg = silhouette_score(feature_matrix, y_pred, metric="euclidean")
            CH = calinski_harabasz_score(feature_matrix, y_pred)
            nmi = normalized_mutual_info_score(ground_truth, y_pred)
            acc = acc_hungarian(ground_truth, y_pred)
            x_intermediate.append(x.tolist()[0])
            if args.obj_func == 'CH':
                y_intermediate.append([CH, nmi, acc])
                res.append([CH])
            elif args.obj_func == 'SC':
                y_intermediate.append([silhouette_avg, nmi, acc])
                res.append([silhouette_avg])
        return np.array(res)
    
    parameters = [Parameter(x_type = 'continuous', x_range=[0.04, 0.95]) for i in range(8)]
    parameters_thres = [Parameter(x_type = 'ordinal', x_range=[3, args.threshold_upper], interval = 1) for i in range(8)]
    parameters.extend(parameters_thres)
    parameter_space = ParameterSpace(parameters)
    
    n_dim = 8 * 2 # the dimension of inputs
    n_objective = 1 # the dimension of outputs

    n_total = args.epoch
    random_seed = args.seed
    objective_func = black_box_function
    
    # Latin hypercube design with 20 initial points
    n_init_lhc = args.init
    X_init_lhc_orginal = doe.latin_hypercube(n_dim=n_dim, n_points=n_init_lhc, seed=random_seed)
    # Encode X to the discrete space
    X_init_lhc = utils.unit_to_encode_ParameterSpace(X_init_lhc_orginal, parameter_space)
    # Get the initial responses
    Y_init_lhc = bo.eval_objective_func_encoding(X_init_lhc, parameter_space, objective_func)

    Exp_lhc = bo.Experiment('Kernel_Cluster')
    Exp_lhc.define_space(parameters)
    Exp_lhc.input_data(X_init_lhc, Y_init_lhc, unit_flag = True)
    Exp_lhc.set_optim_specs(objective_func = objective_func, maximize = True)

    n_trials_lhc = n_total - n_init_lhc
    for i in range(n_trials_lhc):
        # Generate the next experiment point
        X_new, X_new_real, acq_func = Exp_lhc.generate_next_point(acq_func_name='EI')
        # Get the reponse at this point
        Y_new_real = objective_func(X_new_real)
        Exp_lhc.run_trial(X_new, X_new_real, Y_new_real)
        
    y_opt_lhc, X_opt_lhc, index_opt_lhc = Exp_lhc.get_optim()
    print(X_opt_lhc, y_opt_lhc)

    f = open(args.save_file, 'a+', encoding='utf-8')
    for k in range(len(y_intermediate)):
        f.write(str(x_intermediate[k]))
        f.write(' ')
        f.write(str(y_intermediate[k]))
        f.write('\n')
    f.write('\n')
    f.write(str(X_opt_lhc) + ' ' +  str(y_opt_lhc))
