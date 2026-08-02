import numpy as np
import torch
import json
from rdkit import Chem
import dgl
from dgllife.utils.featurizers import ConcatFeaturizer, bond_type_one_hot, bond_is_conjugated, bond_is_in_ring, bond_stereo_one_hot, atomic_number_one_hot, atom_degree_one_hot, atom_formal_charge, atom_num_radical_electrons_one_hot, atom_hybridization_one_hot, atom_is_aromatic, atom_total_num_H_one_hot, atom_is_chiral_center, atom_chirality_type_one_hot, atom_mass
from functools import partial
from itertools import permutations
import networkx as nx
from KGGraph.KGGChem.hybridization import HybridizationFeaturize
from KGGraph.KGGChem.atom_features import get_period_group_from_json
from .period_group_config import PG_MAP, N_ATOM_TYPES, PERIOD_GROUP_DATA
INF = 1e6
VIRTUAL_ATOM_INDICATOR = -1
VIRTUAL_ATOM_FEATURE_PLACEHOLDER = -1
VIRTUAL_BOND_FEATURE_PLACEHOLDER = -1
VIRTUAL_PATH_INDICATOR = -INF



N_BOND_TYPES = 5 # Số chiều của vector one-hot cho loại liên kết

bond_featurizer_all = ConcatFeaturizer([ # 14
    partial(bond_type_one_hot, encode_unknown=True), # 5
    bond_is_conjugated, # 1
    bond_is_in_ring, # 1
    partial(bond_stereo_one_hot,encode_unknown=True) # 7
    ])
atom_featurizer_all = ConcatFeaturizer([   
    partial(atom_degree_one_hot, encode_unknown=True), # 12
    atom_formal_charge, # 1
    partial(atom_num_radical_electrons_one_hot, encode_unknown=True), # 6
    atom_is_aromatic, # 1
    partial(atom_total_num_H_one_hot, encode_unknown=True), # 6
    atom_is_chiral_center, # 1
    atom_chirality_type_one_hot, # 2
    atom_mass, # 1
])

# atom_featurizer_all = ConcatFeaturizer([ # 137
#     # partial(atomic_number_one_hot, encode_unknown=True), #101
#     partial(atom_degree_one_hot, encode_unknown=True), # 12
#     atom_formal_charge, # 1
#     partial(atom_num_radical_electrons_one_hot, encode_unknown=True), # 6
#     # partial(atom_hybridization_one_hot, encode_unknown=True), # 6
#     atom_is_aromatic, # 1
#     partial(atom_total_num_H_one_hot, encode_unknown=True), # 6
#     atom_is_chiral_center, # 1
#     atom_chirality_type_one_hot, # 2
#     atom_mass, # 1
#     ])


class Vocab(object):
    def __init__(self, n_atom_types, n_bond_types):
        self.n_atom_types = n_atom_types
        self.n_bond_types = n_bond_types
        self.vocab = self.construct()
    def construct(self):
        vocab = {}
        # bonded Triplets
        atom_ids = list(range(self.n_atom_types))
        bond_ids = list(range(self.n_bond_types))
        id = 0
        for atom_id_1 in atom_ids:
            vocab[atom_id_1] = {}
            for bond_id in bond_ids:
                vocab[atom_id_1][bond_id] = {}
                for atom_id_2 in atom_ids:
                    if atom_id_2 >= atom_id_1:
                        vocab[atom_id_1][bond_id][atom_id_2]=id
                        id+=1
        for atom_id in atom_ids:
            vocab[atom_id][999] = {}
            vocab[atom_id][999][999] = id
            id+=1
        vocab[999] = {}
        vocab[999][999] = {}
        vocab[999][999][999] = id
        self.vocab_size = id
        return vocab
    def index(self, atom_type1, atom_type2, bond_type):
        atom_type1, atom_type2 = np.sort([atom_type1, atom_type2])
        try:
            return self.vocab[atom_type1][bond_type][atom_type2]
        except Exception as e:
            print(e)
            return self.vocab_size
    def one_hot_feature_index(self, atom_type_one_hot1, atom_type_one_hot2, bond_type_one_hot):
        atom_type1, atom_type2 = np.sort([atom_type_one_hot1.index(1),atom_type_one_hot2.index(1)]).tolist()
        bond_type = bond_type_one_hot.index(1)
        return self.index([atom_type1, bond_type, atom_type2])

def smiles_to_graph(smiles, vocab, max_length=5, n_virtual_nodes=8, add_self_loop=True):
    d_atom_feats = 37
    d_bond_feats = 14
    # Canonicalize
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    new_order = Chem.rdmolfiles.CanonicalRankAtoms(mol)     #Chuẩn hóa nguyên tử theo thứ tự
    mol = Chem.rdmolops.RenumberAtoms(mol, new_order)
    # Featurize Atoms
    n_atoms = mol.GetNumAtoms()                             #Lấy số lượng nguyên tử trong phân tử
    atom_features = []
    
    for atom_id in range(n_atoms):
        atom = mol.GetAtomWithIdx(atom_id)
        _,_,hybri = HybridizationFeaturize.feature(atom)
        period, group = get_period_group_from_json(atom, PERIOD_GROUP_DATA)
        period_processed = period if period is not None else 0 
        group_proceesed = group if group is not None else 0
        atom_featurizer_vector = atom_featurizer_all(atom) + hybri + [period_processed, group_proceesed] 
        atom_features.append(atom_featurizer_vector)
        if len(atom_featurizer_vector) != d_atom_feats:
            print(f"CẢNH BÁO NGHIÊM TRỌNG: Độ dài feature không khớp! Expected {d_atom_feats}, Got {len(atom_featurizer_vector)} for atom {atom_id} in {smiles}. Kiểm tra lại BASE_FEATURE_LEN và HYBRI_FEATURE_LEN.")
    atomIDPair_to_tripletId = np.ones(shape=(n_atoms,n_atoms))*np.nan
            
    # Construct and Featurize Triplet Nodes
    ## bonded atoms
    triplet_labels = []
    virtual_atom_and_virtual_node_labels = []
    
    atom_pairs_features_in_triplets = []
    bond_features_in_triplets = []
    
    bonded_atoms = set()
    triplet_id = 0
    for bond in mol.GetBonds():
        begin_atom_id, end_atom_id = np.sort([bond.GetBeginAtom().GetIdx(), bond.GetEndAtom().GetIdx()])
        atom_pairs_features_in_triplets.append([atom_features[begin_atom_id], atom_features[end_atom_id]])
        bond_feature = bond_featurizer_all(bond)
        bond_features_in_triplets.append(bond_feature)
        bonded_atoms.add(begin_atom_id)
        bonded_atoms.add(end_atom_id)
        try: 
            # Lấy chu kỳ/nhóm từ cuối vector feature
            begin_period = int(atom_features[begin_atom_id][-2])
            end_period = int(atom_features[end_atom_id][-2])
            begin_group = int(atom_features[begin_atom_id][-1])
            end_group = int(atom_features[end_atom_id][-1])
            #Tra cuu ID trong map
            begin_atom_pg_id = PG_MAP.get((begin_period, begin_group), -1)
            end_atom_pg_id = PG_MAP.get((end_period, end_group), -1)
            # Lấy ID liên kết
            bond_id = bond_feature[:N_BOND_TYPES].index(1)
            # Kiểm tra nếu tra cứu ID thất bại
            if begin_atom_pg_id == -1 or end_atom_pg_id == -1:
                print(f"Cảnh báo: Không tìm thấy ID PG cho ({begin_period},{begin_group}) hoặc ({end_period},{end_group}) trong liên kết {begin_atom_id}-{end_atom_id} của {smiles}. Bỏ qua triplet.")            
                continue
            #Gọi vocab.index với các ID số nguyên
            triplet_labels.append(vocab.index(begin_atom_pg_id, end_atom_pg_id, bond_id))
            
        except IndexError:
            print(f"Lỗi IndexError khi truy cập chu kỳ/nhóm cho liên kết {begin_atom_id}-{end_atom_id} của {smiles}. Kiểm tra độ dài D_ATOM_FEATS và cách tạo atom_features.")
            continue # Bỏ qua triplet này
        except ValueError: # Lỗi từ .index(1) của bond_feature
            print(f"Lỗi ValueError khi tìm bond_id cho liên kết {begin_atom_id}-{end_atom_id} của {smiles}. Kiểm tra bond_feature.")
            continue # Bỏ qua triplet này
        except Exception as e: # Bắt các lỗi khác
            print(f"Lỗi không xác định khi xử lý liên kết {begin_atom_id}-{end_atom_id} của {smiles}: {e}")
            continue
        virtual_atom_and_virtual_node_labels.append(0)
        atomIDPair_to_tripletId[begin_atom_id,end_atom_id] = atomIDPair_to_tripletId[end_atom_id,begin_atom_id] = triplet_id   #Dung der cap nhan tham so vao triplet 
        triplet_id += 1
    ## unbonded atoms 
    for atom_id in range(n_atoms):
        if atom_id not in bonded_atoms:
            atom_pairs_features_in_triplets.append([atom_features[atom_id], [VIRTUAL_ATOM_FEATURE_PLACEHOLDER]*d_atom_feats])
            bond_features_in_triplets.append([VIRTUAL_BOND_FEATURE_PLACEHOLDER]*d_bond_feats)
            try:
                period = int(atom_features[atom_id][-2])
                group = int(atom_features[atom_id][-1])
                atom_pg_id = PG_MAP.get((period, group), -1)
                
                if atom_pg_id == -1:
                    print(f"Cảnh báo: Không tìm thấy ID PG cho nguyên tử đơn lẻ {atom_id} ({period},{group}) của {smiles}. Bỏ qua triplet.")
                    continue
                
                # Gọi vocab.index với ID nguyên tử và placeholder cho nguyên tử/liên kết ảo
                triplet_labels.append(vocab.index(atom_pg_id,999,999))
            except IndexError:
                print(f"Lỗi IndexError khi truy cập chu kỳ/nhóm cho nguyên tử đơn lẻ {atom_id} của {smiles}.")
                continue
            except Exception as e:
                print(f"Lỗi không xác định khi xử lý nguyên tử đơn lẻ {atom_id} của {smiles}: {e}")
                continue
            virtual_atom_and_virtual_node_labels.append(VIRTUAL_ATOM_INDICATOR)
    # Construct and Featurize Paths between Triplets 
    ## line graph paths
    edges = []
    paths = []
    line_graph_path_labels = []      
    mol_graph_path_labels = []
    virtual_path_labels = []
    self_loop_labels = []
    for i in range(n_atoms):
        node_ids = atomIDPair_to_tripletId[i]
        node_ids = node_ids[~np.isnan(node_ids)]
        if len(node_ids) >= 2:
            new_edges = list(permutations(node_ids,2))
            edges.extend(new_edges)    # Thêm các cạnh từ line graph    
            new_paths = [[new_edge[0]]+[VIRTUAL_PATH_INDICATOR]*(max_length-2)+[new_edge[1]] for new_edge in new_edges]
            paths.extend(new_paths)
            n_new_edges = len(new_edges)
            line_graph_path_labels.extend([1]*n_new_edges)
            mol_graph_path_labels.extend([0]*n_new_edges)
            virtual_path_labels.extend([0]*n_new_edges)
            self_loop_labels.extend([0]*n_new_edges)
    # # molecule graph paths
    adj_matrix = np.array(Chem.rdmolops.GetAdjacencyMatrix(mol))
    nx_g = nx.from_numpy_array(adj_matrix)
    paths_dict = dict(nx.algorithms.all_pairs_shortest_path(nx_g,max_length+1))
    for i in paths_dict.keys():
        for j in paths_dict[i]:
            path = paths_dict[i][j]
            path_length = len(path)
            if 3 < path_length <= max_length+1:
                triplet_ids = [atomIDPair_to_tripletId[path[pi], path[pi+1]] for pi in range(len(path)-1)]
                path_start_triplet_id = triplet_ids[0]
                path_end_triplet_id = triplet_ids[-1]
                triplet_path = triplet_ids[1:-1]
                triplet_path = [path_start_triplet_id]+triplet_path+[VIRTUAL_PATH_INDICATOR]*(max_length-len(triplet_path)-2)+[path_end_triplet_id]
                paths.append(triplet_path)
                edges.append([path_start_triplet_id, path_end_triplet_id])   # Thêm cạnh từ molecule graph
                line_graph_path_labels.append(0)
                mol_graph_path_labels.append(1)
                virtual_path_labels.append(0)
                self_loop_labels.append(0)
    for n in range(n_virtual_nodes):
        for i in range(len(atom_pairs_features_in_triplets)-n):
            edges.append([len(atom_pairs_features_in_triplets), i])    # Thêm cạnh nối nút ảo   
            edges.append([i, len(atom_pairs_features_in_triplets)])
            paths.append([len(atom_pairs_features_in_triplets)]+[VIRTUAL_PATH_INDICATOR]*(max_length-2)+[i])
            paths.append([i]+[VIRTUAL_PATH_INDICATOR]*(max_length-2)+[len(atom_pairs_features_in_triplets)])
            line_graph_path_labels.extend([0,0])
            mol_graph_path_labels.extend([0,0])
            virtual_path_labels.extend([n+1,n+1])
            self_loop_labels.extend([0,0])
        atom_pairs_features_in_triplets.append([[VIRTUAL_ATOM_FEATURE_PLACEHOLDER]*d_atom_feats, [VIRTUAL_ATOM_FEATURE_PLACEHOLDER]*d_atom_feats])
        bond_features_in_triplets.append([VIRTUAL_BOND_FEATURE_PLACEHOLDER]*d_bond_feats)
        triplet_labels.append(vocab.index(999,999,999))
        virtual_atom_and_virtual_node_labels.append(n+1)
    if add_self_loop:
        for i in range(len(atom_pairs_features_in_triplets)):
            edges.append([i, i])    
            paths.append([i]+[VIRTUAL_PATH_INDICATOR]*(max_length-2)+[i])
            line_graph_path_labels.append(0)
            mol_graph_path_labels.append(0)
            virtual_path_labels.append(0)
            self_loop_labels.append(1)
    edges = np.array(edges, dtype=np.int64)
    data = (edges[:,0], edges[:,1])
    g = dgl.graph(data)
    g.ndata['begin_end'] = torch.FloatTensor(atom_pairs_features_in_triplets)
    g.ndata['edge'] = torch.FloatTensor(bond_features_in_triplets)
    g.ndata['label'] = torch.LongTensor(triplet_labels)
    g.ndata['vavn'] = torch.LongTensor(virtual_atom_and_virtual_node_labels)
    g.edata['path'] = torch.LongTensor(paths)
    g.edata['lgp'] = torch.BoolTensor(line_graph_path_labels)
    g.edata['mgp'] = torch.BoolTensor(mol_graph_path_labels)
    g.edata['vp'] = torch.BoolTensor(virtual_path_labels)
    g.edata['sl'] = torch.BoolTensor(self_loop_labels)
    return g


def smiles_to_graph_tune(smiles, max_length=5, n_virtual_nodes=8, add_self_loop=True):
    d_atom_feats = 37
    d_bond_feats = 14
    # Canonicalize
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    new_order = Chem.rdmolfiles.CanonicalRankAtoms(mol)
    mol = Chem.rdmolops.RenumberAtoms(mol, new_order)
    # Featurize Atoms
    n_atoms = mol.GetNumAtoms()
    atom_features = []
    
    for atom_id in range(n_atoms):
        atom = mol.GetAtomWithIdx(atom_id)
        _,_,hybri = HybridizationFeaturize.feature(atom)
        period, group = get_period_group_from_json(atom, PERIOD_GROUP_DATA)
        period_processed = period if period is not None else 0 
        group_proceesed = group if group is not None else 0
        atom_featurizer_vector = atom_featurizer_all(atom) + hybri + [period_processed, group_proceesed] 
        atom_features.append(atom_featurizer_vector)
        if len(atom_featurizer_vector) != d_atom_feats:
            print(f"CẢNH BÁO NGHIÊM TRỌNG: Độ dài feature không khớp! Expected {d_atom_feats}, Got {len(atom_featurizer_vector)} for atom {atom_id} in {smiles}. Kiểm tra lại BASE_FEATURE_LEN và HYBRI_FEATURE_LEN.")
    atomIDPair_to_tripletId = np.ones(shape=(n_atoms,n_atoms))*np.nan
    # Construct and Featurize Triplet Nodes
    ## bonded atoms
    virtual_atom_and_virtual_node_labels = []
    
    atom_pairs_features_in_triplets = []
    bond_features_in_triplets = []
    
    bonded_atoms = set()
    triplet_id = 0
    for bond in mol.GetBonds():
        begin_atom_id, end_atom_id = np.sort([bond.GetBeginAtom().GetIdx(), bond.GetEndAtom().GetIdx()])
        atom_pairs_features_in_triplets.append([atom_features[begin_atom_id], atom_features[end_atom_id]])
        bond_feature = bond_featurizer_all(bond)
        bond_features_in_triplets.append(bond_feature)
        bonded_atoms.add(begin_atom_id)
        bonded_atoms.add(end_atom_id)
        virtual_atom_and_virtual_node_labels.append(0)
        atomIDPair_to_tripletId[begin_atom_id,end_atom_id] = atomIDPair_to_tripletId[end_atom_id,begin_atom_id] = triplet_id   #Dung der cap nhan tham so vao triplet 
        triplet_id += 1
    ## unbonded atoms 
    for atom_id in range(n_atoms):
        if atom_id not in bonded_atoms:
            atom_pairs_features_in_triplets.append([atom_features[atom_id], [VIRTUAL_ATOM_FEATURE_PLACEHOLDER]*d_atom_feats])
            bond_features_in_triplets.append([VIRTUAL_BOND_FEATURE_PLACEHOLDER]*d_bond_feats)
            virtual_atom_and_virtual_node_labels.append(VIRTUAL_ATOM_INDICATOR)

    ## line graph paths
    edges = []
    paths = []
    line_graph_path_labels = []
    mol_graph_path_labels = []
    virtual_path_labels = []
    self_loop_labels = []
    for i in range(n_atoms):
        node_ids = atomIDPair_to_tripletId[i]
        node_ids = node_ids[~np.isnan(node_ids)]
        if len(node_ids) >= 2:
            new_edges = list(permutations(node_ids,2))
            edges.extend(new_edges)
            new_paths = [[new_edge[0]]+[VIRTUAL_PATH_INDICATOR]*(max_length-2)+[new_edge[1]] for new_edge in new_edges]
            paths.extend(new_paths)
            n_new_edges = len(new_edges)
            line_graph_path_labels.extend([1]*n_new_edges)
            mol_graph_path_labels.extend([0]*n_new_edges)
            virtual_path_labels.extend([0]*n_new_edges)
            self_loop_labels.extend([0]*n_new_edges)
    # # molecule graph paths
    adj_matrix = np.array(Chem.rdmolops.GetAdjacencyMatrix(mol))
    nx_g = nx.from_numpy_array(adj_matrix)
    paths_dict = dict(nx.algorithms.all_pairs_shortest_path(nx_g,max_length+1))
    for i in paths_dict.keys():
        for j in paths_dict[i]:
            path = paths_dict[i][j]
            path_length = len(path)
            if 3 < path_length <= max_length+1:
                triplet_ids = [atomIDPair_to_tripletId[path[pi], path[pi+1]] for pi in range(len(path)-1)]
                path_start_triplet_id = triplet_ids[0]
                path_end_triplet_id = triplet_ids[-1]
                triplet_path = triplet_ids[1:-1]
                # assert [path_start_triplet_id,path_end_triplet_id] not in edges
                triplet_path = [path_start_triplet_id]+triplet_path+[VIRTUAL_PATH_INDICATOR]*(max_length-len(triplet_path)-2)+[path_end_triplet_id]
                paths.append(triplet_path)
                edges.append([path_start_triplet_id, path_end_triplet_id])
                line_graph_path_labels.append(0)
                mol_graph_path_labels.append(1)
                virtual_path_labels.append(0)
                self_loop_labels.append(0)
    for n in range(n_virtual_nodes):
        for i in range(len(atom_pairs_features_in_triplets)-n):
            edges.append([len(atom_pairs_features_in_triplets), i])
            edges.append([i, len(atom_pairs_features_in_triplets)])
            paths.append([len(atom_pairs_features_in_triplets)]+[VIRTUAL_PATH_INDICATOR]*(max_length-2)+[i])
            paths.append([i]+[VIRTUAL_PATH_INDICATOR]*(max_length-2)+[len(atom_pairs_features_in_triplets)])
            line_graph_path_labels.extend([0,0])
            mol_graph_path_labels.extend([0,0])
            virtual_path_labels.extend([n+1,n+1])
            self_loop_labels.extend([0,0])
        atom_pairs_features_in_triplets.append([[VIRTUAL_ATOM_FEATURE_PLACEHOLDER]*d_atom_feats, [VIRTUAL_ATOM_FEATURE_PLACEHOLDER]*d_atom_feats])
        bond_features_in_triplets.append([VIRTUAL_BOND_FEATURE_PLACEHOLDER]*d_bond_feats)
        virtual_atom_and_virtual_node_labels.append(n+1)
    if add_self_loop:
        for i in range(len(atom_pairs_features_in_triplets)):
            edges.append([i, i])
            paths.append([i]+[VIRTUAL_PATH_INDICATOR]*(max_length-2)+[i])
            line_graph_path_labels.append(0)
            mol_graph_path_labels.append(0)
            virtual_path_labels.append(0)
            self_loop_labels.append(1)
    edges = np.array(edges, dtype=np.int64)
    data = (edges[:,0], edges[:,1])
    g = dgl.graph(data)
    g.ndata['begin_end'] = torch.FloatTensor(atom_pairs_features_in_triplets)
    g.ndata['edge'] = torch.FloatTensor(bond_features_in_triplets)
    g.ndata['vavn'] = torch.LongTensor(virtual_atom_and_virtual_node_labels)
    g.edata['path'] = torch.LongTensor(paths)
    g.edata['lgp'] = torch.BoolTensor(line_graph_path_labels)
    g.edata['mgp'] = torch.BoolTensor(mol_graph_path_labels)
    g.edata['vp'] = torch.BoolTensor(virtual_path_labels)
    g.edata['sl'] = torch.BoolTensor(self_loop_labels)
    return g