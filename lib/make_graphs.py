import pandas as pd
import numpy as np

from pymatgen.core import Structure
from jarvis.core.atoms import Atoms as JAtoms
from pymatgen.analysis.graphs import StructureGraph
from pymatgen.analysis.bond_valence import BVAnalyzer
from pymatgen.analysis.local_env import CrystalNN
from pymatgen.io.ase import AseAtomsAdaptor

import os,sys
sys.path.append(os.path.realpath('/home/matthew/src/FGW/lib'))
from graph import Graph
from ot_distances import Fused_Gromov_Wasserstein_distance
import ot
from ase import Atoms
from ase import io
from scipy.spatial.distance import cdist
from joblib import Parallel, delayed, cpu_count
import pickle
import json
import time


def geometry_cost(atoms:Atoms):
    cell = atoms.get_cell()
    pbc = [False, True, True]
    s_pos = atoms.get_scaled_positions()
    ds = s_pos[:, None, :] - s_pos[None, :, :]
    for ax in range(3):
        if pbc[ax]:
            ds[:, :, ax] -= np.round(ds[:, :, ax])
    dd = np.tensordot(ds, cell, axes=([2],[0]))
    c = np.linalg.norm(dd, axis=2)
    return c

def convert_single_structure(structure, label, feature_lookup,C=None):
    g = Graph()
    bv = BVAnalyzer()
    try:
        structure = bv.get_oxi_state_decorated_structure(structure)
    except Exception as e:
        print(f"Warning: failed to get OS - {e}")
    struct_graph = StructureGraph.from_local_env_strategy(structure, CrystalNN())
    atom_names = [site.label for site in struct_graph.structure.sites]
    
    if label in ['skip', 'xeno', 'rand', 'mat2', 'crys', 'cgnf','magp','mats','megn','oliy','onehot'] and feature_lookup is not None:
        node_dict = {i: feature_lookup.get(atom_name, np.array([])).tolist() for i, atom_name in enumerate(atom_names)}
    else:
        node_dict = {}

    g.add_attributes(node_dict)

    for edge in struct_graph.graph.edges():
        g.add_edge(edge)
    if C is not None:
        g.C = C
    return g

def batch_convert_structures_parallel(structures, label='skip', feature_data=None, n_jobs=None,Cs=None):
    if n_jobs is None:
        n_jobs = cpu_count() - 1 # to leave one CPU for general use

    # Precompute feature_lookup once
    feature_lookup=None
    if label in ['skip', 'xeno','rand', 'mat2', 'crys','cgnf','magp','mat2','magn','oliy','onehot'] and feature_data is not None:
        feature_lookup = {i:feature_data.loc[i] for i in feature_data.index}


    print(f"Converting {len(structures)} structure graphs using {n_jobs} parallel workers...")

    graphs = Parallel(n_jobs=n_jobs)(
        delayed(convert_single_structure)(struc, label, feature_lookup,C) for struc,C in zip(structures,Cs)
    )

    return graphs

def make_graphs(struc_file, embedding,n_jobs,output_folder='output_graphs'):
    start_time = time.time()
    with open(struc_file, 'r') as f:
        data = json.load(f)
    mpids,struc_dicts = zip(*data.items())
    structures = [Structure.from_dict(struc) for struc in struc_dicts]
    ad = AseAtomsAdaptor()
    Cs = [geometry_cost(ad.get_atoms(s)) for s in structures]
    feature_data = pd.read_csv(f'all_embeddings/{embedding}.csv',index_col=0)
    graphs_i = batch_convert_structures_parallel(structures=structures, label=embedding, feature_data = feature_data,Cs=Cs,n_jobs=n_jobs)
    graph_dict = {mpid: graph for mpid, graph in zip(mpids,graphs_i)}
    file_name = f'graph_{embedding}.pkl'
    file_path = os.path.join(output_folder, file_name)
    with open(file_path, 'wb+') as f:
        pickle.dump(graph_dict, f)
    end_time = time.time()
    print(f"Total running time: {end_time - start_time:.4f} seconds")


