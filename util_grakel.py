import networkx as nx
import numpy as np
import random
import torch
import scipy.sparse as sp
import copy
import warnings
warnings.filterwarnings('ignore')

class S2VGraph(object):
    def __init__(self, g, label, node_tags, node_features, adjacency_matrix, adj_array, edge_tags):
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
        self.node_features = node_features
        self.adjacency_matrix = adjacency_matrix
        self.adj_mat_numpy_array = adj_array
        self.edge_tags = edge_tags
        self.degree_list = 0

def load_data_(dataset, degree_as_tag=False):
    mutag_edges = open('downloaded_datasets/%s/%s_A.txt' %(dataset, dataset), 'r')
    #mutag_edge_labels = open('downloaded_datasets/%s/%s_edge_labels.txt' %(dataset, dataset), 'r')
    mutag_graph_indicator = open('downloaded_datasets/%s/%s_graph_indicator.txt' %(dataset, dataset), 'r')
    mutag_graph_labels = open('downloaded_datasets/%s/%s_graph_labels.txt' %(dataset, dataset), 'r')
    #mutag_node_labels = open('downloaded_datasets/%s/%s_node_labels.txt' %(dataset, dataset), 'r')
    
    graph_length = []
    edges_for_each_graph = []
    raw_indicator = mutag_graph_indicator.readlines()
    number_of_graphs = len(list(set(raw_indicator)))
    for nu in range(number_of_graphs):
        graph_length.append(raw_indicator.count(str(nu + 1) + '\n'))
    #print(graph_length)
    raw_edges = mutag_edges.readlines()
    raw_graph_labels = mutag_graph_labels.readlines()
    #raw_node_labels = mutag_node_labels.readlines()
    #raw_edge_labels = mutag_edge_labels.readlines()
    base_edges = 0
    base_ind = 0
    base_edges_index = []
    for index, gl in enumerate(graph_length):
        for ind, r in enumerate(raw_edges):
            if ind + base_edges < len(raw_edges) and max(int(raw_edges[ind + base_edges].split(',')[0].strip()), int(raw_edges[ind + base_edges].split(',')[1].strip())) > graph_length[index] + base_ind:
                base_edges_index.append(ind)
                base_edges += (ind)
                base_ind += graph_length[index]
                break
    base_edges_index.append(len(raw_edges) - sum(base_edges_index))            
    
    G_list = []
    tmp_G_list = []
    adj_matrices = []
    adj_arrays = []
    graph_labels_mapping = {}
    graph_labels = []
    node_labels = []
    edge_labels = []
    node_features = []
    one_hot_node_features = []
    base = 0
    base1 = 0
    tag_set = set([])
    for i in range(len(graph_length)):
        tmp_node_label = {}
        tmp_node_tag = []
        tmp_edge_label = {}
        tmp_adj_matrix = np.zeros((graph_length[i], graph_length[i]), dtype=np.float32)
        G = nx.Graph()
        #print(base_edges_index[i])
        for m in range(base, base + base_edges_index[i]):
            nodes = raw_edges[m].split(',')
            node1, node2 = int(nodes[0].strip()), int(nodes[1].strip())
            if node1 - 1 - base1 not in G.nodes():
                G.add_node(node1 - 1 - base1)
            if node2 - 1 - base1 not in G.nodes():
                G.add_node(node2 - 1 - base1)
            G.add_edge(node1 - 1 - base1, node2 - 1 - base1)
            tmp_adj_matrix[node1 - 1 - base1][node2 - 1 - base1] = 1.0
            tmp_adj_matrix[node2 - 1 - base1][node1 - 1 - base1] = 1.0
            if (node1 - 1 - base1, node2 - 1 - base1) not in tmp_edge_label:
                #tmp_edge_label[(node1 - 1 - base1, node2 - 1 - base1)] = int(raw_edge_labels[m].strip())
                #tmp_edge_label[(node2 - 1 - base1, node1 - 1 - base1)] = int(raw_edge_labels[m].strip())
                tmp_edge_label[(node1 - 1 - base1, node2 - 1 - base1)] = 0
                
        adj_arrays.append(tmp_adj_matrix)
        #tmp_adj_matrix = np.asmatrix(tmp_adj_matrix)
        #tmp_adj_matrix = sp.coo_matrix(tmp_adj_matrix, dtype=np.float32)
        #tmp_adj_matrix = tmp_adj_matrix + tmp_adj_matrix.T.multiply(tmp_adj_matrix.T > tmp_adj_matrix) - tmp_adj_matrix.multiply(tmp_adj_matrix.T > tmp_adj_matrix) 
        #tmp_adj_matrix = normalize(tmp_adj_matrix)
        #tmp_adj_matrix = sparse_mx_to_torch_sparse_tensor(tmp_adj_matrix)
        adj_matrices.append(tmp_adj_matrix)
        
        if not int(raw_graph_labels[i].strip()) in graph_labels_mapping:
            mapped = len(graph_labels_mapping)
            graph_labels_mapping[int(raw_graph_labels[i].strip())] = mapped 
        graph_labels.append(graph_labels_mapping[int(raw_graph_labels[i].strip())])
        
        for n in range(base1, base1 + graph_length[i]):
            if n - base1 in G.nodes:
                #G.nodes[n - base1]['label'] = int(raw_node_labels[n].strip())
                G.nodes[n - base1]['label'] = 0
            if n not in tmp_node_label:      
                #tmp_node_label[n - base1] = int(raw_node_labels[n].strip())
                #tmp_node_tag.append(int(raw_node_labels[n].strip()))
                tmp_node_label[n - base1] = 0
                tmp_node_tag.append(0)
        node_labels.append(tmp_node_label)
        edge_labels.append(tmp_edge_label)
        
        tag_set = tag_set.union(set(tmp_node_tag))
        node_features.append(tmp_node_tag)
        
        base += base_edges_index[i]
        base1 += graph_length[i]
        tmp_G_list.append(G)
     
    #print(edge_labels)
    tag_set = list(tag_set)
    tag2index = {tag_set[i]:i for i in range(len(tag_set))}
    for ind, nf in enumerate(node_features):
        one_hot_feat = torch.zeros(len(nf), len(tag_set))
        one_hot_feat[range(len(nf)), [tag2index[tag] for tag in nf]] = 1
        one_hot_feat = one_hot_feat.to(torch.float32)
        one_hot_node_features.append(one_hot_feat)
       
    for i in range(len(graph_length)):
        G_list.append(S2VGraph(tmp_G_list[i], label=graph_labels[i], node_tags=node_labels[i], node_features=one_hot_node_features[i], adjacency_matrix=adj_matrices[i], adj_array=adj_arrays[i], edge_tags=edge_labels[i])) 
    
    if degree_as_tag:
        for g in G_list:
            g.degree_list = np.sum(g.adj_mat_numpy_array, axis=1)  
            #g.degree_list = [len(list(g.g[i])) for i in sorted(g.g.nodes())]
            g.node_tags = g.degree_list
            
        tag_set = set([])
        for g in G_list:
            tag_set = tag_set.union(set(g.node_tags))
            
        tag_set = list(tag_set)
        tag2index = {tag_set[i]:i for i in range(len(tag_set))}
        
        for g in G_list:
            g.node_features = torch.zeros(len(g.node_tags), len(tag_set))
            g.node_features[range(len(g.node_tags)), [tag2index[tag] for tag in g.node_tags]] = 1
            g.node_features = g.node_features.to(torch.float32)
            #for node_ in list(g.g):
                #g.g.nodes[node_]['label'] = g.degree_list[node_]
                #g.g.nodes[node_]['label'] = 0
                
    #print(G_list[2].node_features)
    #print(len(tag_set))
    print(len(G_list), max(graph_labels) + 1, len(tag_set))
    return G_list, max(graph_labels) + 1, len(tag_set)
