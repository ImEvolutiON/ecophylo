# -*- coding: utf-8 -*-
"""
Created on Mon Oct 19 23:51:00 2026

@author : Théo Driancourt <imevolutionmodding@gmail.com>

Functions : 
    toPhylo
    

References :



"""

import numpy as np

def toPhylo(G,
            speciation_model,
            speciation_initiation,
            speciation_completion = 0,
            species_definition = None,
            age_convention = "event",
            force_ultrametric = True,
            seed = None,
            debug = False):
    """
    TBD
    """
    print("phylogeny")
    
    # INPUT CHECKS
    
    if not isinstance(G, TreeNode):
        raise ValueError(f'Input genealogy G must have a TreeNode class, here '
                         + f'is provided an object of class {type(G).__name__}.')
        
    if not isinstance(speciation_initiation, (int, float)) or not (0 <= speciation_initiation <= 1):
        raise ValueError(f'speciation_initiation must be a float between 0 and 1'
                         + f' being the rate at which speciation initiate in a'
                         + f' lineage in "number of initiation per generation".')
        
    if not isinstance(speciation_completion, (int, float)) or not (0 <= speciation_completion <= 1):
        raise ValueError(f'To Be Done Later')
        
    if speciation_model not in {"point", "protracted"}:
        raise ValueError(f'speciation_model = {speciation_model} is invalid.')
        
    if species_definition not in {"loose", "lacy", "phylosample"}:
        raise ValueError(f'species_definition = {species_definition} is invalid.'
                         + f' species_definition must be either "loose", "lacy",'
                         + f' "phylosample" or ...........')
        
    if age_convention not in {"nearest", "oldest", "event"}:
        raise ValueError(f'age_convention = {age_convention} is invalid.'
                         + f' age_convention must be either "event", "nearest",'
                         + f'or "oldest".')
        
    if not isinstance(force_ultrametric, bool):
        raise ValueError("force_ultrametric must be a boolean.")
    
    if not isinstance(debug, bool):
        raise ValueError("debug must be a boolean.")
        
    if seed is not None and not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
        
    if seed is not None:
        np.random.seed(seed)
    
    # PREPARATION DE G
    G_prepared = G
    
    # G -> G_labeled
    G_labeled = apply_speciation_model(G_prepared=G_prepared,
                                     speciation_model=speciation_model,
                                     speciation_initiation=speciation_initiation,
                                     speciation_completion=speciation_completion,
                                     seed=seed)
    
    # G_labeled -> G_species_id
    G_species_id = apply_species_definition(G_labeled,
                                            species_definition=species_definition)
    
    # G_species_id -> Phylo
    Phylo = build_phylogeny(G_species_id=G_species_id,
                            speciation_model=speciation_model,
                            age_convention=age_convention)
    
    return Phylo



def apply_speciation_model(G_prepared,
                           speciation_model,
                           speciation_initiation,
                           speciation_completion,
                           seed=None):
    """
    Description
    ----------
    Apply speciation events on the genealogy
    """
    
    if speciation_model == "point":
        for node in G_prepared.traverse("preorder"):
            Tmut = np.random.exponential(scale = 1 / speciation_initiation)
            if Tmut < node.dist:
                node.sp
            else:
                pas node.sp
        print("point")
    
    elif speciation_model == "protracted":
        print("protracted")

    elif speciation_model == "random_fission":
        print("random_fission")
        
    elif speciation_model == "genetic_incompatibility":
        print("")
            
    elif speciation_model == "genetic_differenciation":
        print("")
    
    G_labeled = G_prepared
        
    return G_labeled


def apply_species_definition(G_labeled,
                             species_definition=None):
    """
    Description
    ----------
    Applied to non monophyletic species when speciation model allows
    paraphyletic lineages (budding) via a phylogenetic partition of species
    or another thing
    """
    
    if species_definition is None:
        return G_species_id
    
    if species_definition == "time_threshold":
        print("time threshold")
    
    if species_definition == "loose":
        print("loose")
        
    if species_definition == "lacy":
        print("lacy")
        
    if species_definition == "gmyc":
        print("gmyc")
        
    if species_definition == "phylosample"
        
    # il existe aussi PTP mPTP treeClustering
        
    return G_species_id
    
    
def build_phylogeny(G_species_id,
                    speciation_model="point",
                    age_convention="event"):
    
    if speciation_model == "point ou autre modèle paraphyletic":
        if age_convention == "event":
            print("event")
        if age_convention == "nearest":
            print("nearest")
        if age_convention == "oldest":
            print("oldest")

    elif speciation_model == "autre_chose":
        print("phylo")
        
    return Phylo

if __name__ == "__main__":
        import doctest
        doctest.testmod()