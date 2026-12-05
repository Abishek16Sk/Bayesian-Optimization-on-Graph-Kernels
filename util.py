import networkx as nx
import numpy as np
import random
import torch
import torch.nn.functional as F
import scipy.sparse as sp

class S2VGraph(object):
    def __init__(self, g, label, node_tags):
        '''
            g: a networkx graph
            label: an integer graph label
            node_tags: a list of integer node tags
            node_features: a torch float tensor, one-hot representation of the tag that is used as input to neural nets
            #edge_mat: a torch long tensor, contain edge list, will be used to create torch sparse tensor
            #neighbors: list of neighbors (without self-loop)
        '''
        self.label = label
        self.g = g
        self.node_tags = node_tags
        self.node_tags_bkup = node_tags
        self.neighbors = {}
        self.node_features = 0
        self.adj_mat_numpy_array = 0
        self.max_neighbor = 0
        self.adjacency_matrix = 0
        self.degree_list = 0
        self.edge_tags = 0

def load_data(dataset, degree_as_tag=False, use_one_hot=False, feature_length=3, walk_length=5):
    '''
        dataset: name of dataset
        test_proportion: ratio of test train split
        seed: random seed for random splitting of dataset
    '''
    print('loading data')
    g_list = []
    label_dict = {}
    feat_dict = {}
    max_node_number = 0

    with open('downloaded_datasets/%s.txt' % (dataset), 'r') as f:
        n_g = int(f.readline().strip())
        for i in range(n_g):
            row = f.readline().strip().split()
            #n: node_number l: label_of_graph
            n, l = [int(w) for w in row]
            if n > max_node_number:
                max_node_number = n
            if not l in label_dict:
                mapped = len(label_dict)
                label_dict[l] = mapped
            g = nx.Graph()
            node_tags = []
            node_features = []
            n_edges = 0
            for j in range(n):
                g.add_node(j)
                row = f.readline().strip().split()
                tmp = int(row[1]) + 2
                if tmp == len(row):
                    # no node attributes
                    row = [int(w) for w in row]
                    attr = None
                else:
                    row, attr = [int(w) for w in row[:tmp]], np.array([float(w) for w in row[tmp:]])
                if not row[0] in feat_dict:
                    mapped = len(feat_dict)
                    feat_dict[row[0]] = mapped
                node_tags.append(feat_dict[row[0]])
                #row[0]: node_tag; row[1]: number_of_neighbors; row[2]~...：tag_of_neighbor
                if tmp > len(row):
                    node_features.append(attr)
                else:
                    pass
                g.nodes[j]['label'] = feat_dict[row[0]]
                n_edges += row[1]
                for k in range(2, len(row)):
                    g.add_edge(j, row[k])

            if node_features != []:
                node_features = np.stack(node_features)
                node_feature_flag = True
            else:
                node_features = None
                node_feature_flag = False
            assert len(g) == n
            g_list.append(S2VGraph(g, l, node_tags))
    #print(max_node_number) = 28
    #add labels and adjacency matrix   
    for g in g_list:
        #print(len(list(g.g[0])))
        g.label = label_dict[g.label]
        g.degree_list = [len(list(g.g[i])) for i in sorted(g.g.nodes())]
        #for j in range(len(g.g.nodes())):
            #g.g.nodes[j]['label'] = g.degree_list[j]
        for i, j in g.g.edges():
            if i not in g.neighbors:
                g.neighbors[i] = set([j, i])
            else:
                g.neighbors[i].add(j)
                g.neighbors[i].add(i)
            if j not in g.neighbors:
                g.neighbors[j] = set([i, j])
            else:
                g.neighbors[j].add(i)
                g.neighbors[j].add(j)
        
        #new_empty_matrix = np.mat(np.zeros((max_node_number, max_node_number)))
        tmp_adjacency_matrix = nx.adjacency_matrix(g.g, nodelist=[i for i in range(len(g.g.nodes()))]).todense()
        if np.__version__ >= '1.24':
            g.adj_mat_numpy_array = tmp_adjacency_matrix
        else:
            g.adj_mat_numpy_array = tmp_adjacency_matrix.A
        #tmp_adjacency_matrix = sp.coo_matrix(tmp_adjacency_matrix, dtype=np.float32)
        #tmp_adjacency_matrix = tmp_adjacency_matrix + tmp_adjacency_matrix.T.multiply(tmp_adjacency_matrix.T > tmp_adjacency_matrix) - tmp_adjacency_matrix.multiply(tmp_adjacency_matrix.T > tmp_adjacency_matrix) 
        #tmp_adjacency_matrix = normalize(tmp_adjacency_matrix + sp.eye(tmp_adjacency_matrix.shape[0]))
        #tmp_adjacency_matrix = sparse_mx_to_torch_sparse_tensor(tmp_adjacency_matrix)
        g.adjacency_matrix = tmp_adjacency_matrix
        
    if degree_as_tag:
        for g in g_list:
            g.node_tags = g.degree_list
        
    #Extracting unique tag labels   
    tagset = set([])
    for g in g_list:
        tagset = tagset.union(set(g.node_tags))

    tagset = list(tagset)
    tag2index = {tagset[i]:i for i in range(len(tagset))}
    for g in g_list:
        if use_one_hot is True:
            g.node_features = torch.zeros(len(g.node_tags), len(tagset))
            g.node_features[range(len(g.node_tags)), [tag2index[tag] for tag in g.node_tags]] = 1
            g.node_features = g.node_features.to(torch.float32)
        else:
            pass

    print('# classes: %d' % len(label_dict))
    print('# maximum node tag: %d' % len(tagset))
    print("# data: %d" % len(g_list))
    
    return g_list, len(label_dict), len(tagset)
