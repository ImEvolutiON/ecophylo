# -*- coding: utf-8 -*-
"""
Created on Mon Oct 19 23:51:00 2026

@author : Théo Driancourt <imevolutionmodding@gmail.com>

Functions : 
    toPhylo
    

References :



"""

import numpy as np
from ete3 import TreeNode, Tree
import tskit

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
    
    # INPUT CHECKS
    
    if not isinstance(G, (TreeNode, tskit.Tree)):
        raise ValueError('Input genealogy G must have a TreeNode class, or a tskit.Tree here '
                         + f'is provided an object of class {type(G).__name__}.')
        
    if not isinstance(speciation_initiation, (int, float)) or not (0 <= speciation_initiation <= 1):
        raise ValueError('speciation_initiation must be a float between 0 and 1'
                         + ' being the rate at which speciation initiate in a'
                         + ' lineage in "number of initiation per generation".')
        
    if not isinstance(speciation_completion, (int, float)) or not (0 <= speciation_completion <= 1):
        raise ValueError('To Be Done Later')
        
    if speciation_model not in ("point", "protracted"):
        raise ValueError(f'speciation_model = {speciation_model} is invalid.')
    if speciation_model == "protracted":
        raise NotImplementedError("not yet")
        
    if species_definition not in ("loose", "lacy", "phylosample"):
        raise ValueError(f'species_definition = {species_definition} is invalid.'
                         + ' species_definition must be either "loose", "lacy",'
                         + ' "phylosample" or ...........')
    if species_definition not in ("loose", "lacy"):
        raise NotImplementedError("not yet")
        
    if age_convention not in {"nearest", "oldest", "event"}:
        raise ValueError(f'age_convention = {age_convention} is invalid.'
                         + ' age_convention must be either "event", "nearest",'
                         + 'or "oldest".')
        
    if not isinstance(force_ultrametric, bool):
        raise ValueError("force_ultrametric must be a boolean.")
    
    if not isinstance(debug, bool):
        raise ValueError("debug must be a boolean.")
        
    if seed is not None and not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
        
    if seed is not None:
        np.random.seed(seed)
    
    # PREPARATION DE G
    
    if isinstance(G, tskit.Tree):
        if G.num_roots != 1:
            raise ValueError("the genealogy must have a single root")
        node_labels = {u: str(u)+'_'+str(G.population(u)) for u in G.samples()}
        G_prepared = Tree(G.newick(node_labels = node_labels))
        del node_labels
    else:
        G_prepared = G
    for node in G_prepared.traverse("preorder"):
        node.add_feature("label", None)
        if node.is_leaf():
            node.add_feature("indID", node.name)
    G_prepared.label = 0 # Ancestral label for root
    
    # G -> G_labeled
    G_labeled = apply_speciation_model(G_prepared=G_prepared,
                                     speciation_model=speciation_model,
                                     speciation_initiation=speciation_initiation,
                                     speciation_completion=speciation_completion,
                                     debug=debug,
                                     seed=seed)
    
    # G_labeled -> Phylo
    Phylo = build_phylogeny(G_labeled,
                            species_definition=species_definition,
                            debug=debug,
                            seed=seed)
    
    return Phylo



def apply_speciation_model(G_prepared,
                           speciation_model,
                           speciation_initiation,
                           speciation_completion,
                           debug=False,
                           seed=None):
    """
    Description
    ----------
    Apply speciation events on the genealogy.
    """
    
    if speciation_model == "point":
        rng = np.random.default_rng(seed)
        next_label = G_prepared.label # Infinite-label theory : we can incremente labels

        for node in G_prepared.traverse("preorder"):
            if node is G_prepared:
                continue # Skip root
                
            label = node.up.label # Inherit parent label
            if speciation_initiation > 0 and node.dist > 0:
                mean_events = speciation_initiation * node.dist
                p_mut = -np.expm1(-mean_events)
                if rng.random() < p_mut:
                    if debug:
                        node.add_feature("mut", "*")
                    next_label += 1 # Incremente label in infinite-allele model
                    label = next_label
            
            node.label = label
    
    elif speciation_model == "protracted":
        print("protracted")

    elif speciation_model == "random_fission":
        print("random_fission")
        
    elif speciation_model == "genetic_incompatibility":
        print("")
            
    elif speciation_model == "genetic_differenciation":
        print("")
    
    if debug:
        print(G_prepared.get_ascii(attributes=["indID", "mut"]))
    G_labeled = G_prepared    
    G_labeled.add_feature("speciation_model", speciation_model)    
    
    return G_labeled



    
    
def build_phylogeny(G_labeled,
                    species_definition,
                    debug=False,
                    seed=None):
        
    if any(getattr(node, "label", None) is None for node in G_labeled.traverse()):
        raise ValueError("The speciation model must assign a label to every node")
    
    if species_definition == "loose":
        label_survives = {} # {parent : }
        merge_at = {} # {label : id of the node where to merge that label}
        
        for node in G_labeled.traverse("postorder"):
            if node.is_leaf():
                continue
            child_labels = [child.label if child.is_leaf() else label_survives.pop(child, None)
                            for child in node.children]
            # On node, if children are leaves : directly get their labels
            # else, if children are nodes, retrieve their surviving_label
            # (defined later)
            # output is [A, B] and triggers merging only when both
            # labels are the same
            
            matching_children = child_labels.count(node.label)
            # Counts how many "node.label" are retrieved inside
            # child_labels
            
            if matching_children:
                label_survives[node] = node.label
            # If matching_children != 0 ; then at least one leaf
            # has node.label as a label --> we can store it in
            # surviving labels when the next node above will scan
            # the current node as it is not a leaf
            
            if matching_children >= 2:
                merge_at[node.label] = id(node)
            # If matching_children = 2 ; then we can merge the
            # current node
            
        label_survives.clear()
        
        merge_at = {node_id: label for label, node_id in merge_at.items()}
        # Reverse the dictionary, each node to merge now gives its label
        
        for node in G_labeled.traverse("preorder"):
            if id(node) not in merge_at:
                continue
            # Descend the tree, check if node is the merge trigger
            
            ind_list = [tip.indID for tip in node.iter_leaves()]
            # When trigger node hit, retrieve indID for every of its
            # descending leaves
            
            if node.up is not None:
                node.dist += node.get_farthest_leaf()[1]
                # Add node branch lenght and branch lengh down to leaf
            else:
                node.dist = 0.0 # root
                
            while node.children:
                node.children.pop().up = None # Remove children
                
            merge_at.pop(id(node)) # Remove node merge trigger
            node.add_feature("ind", ind_list) # Assign to node its collapsed ind list
        
    elif species_definition == "lacy":
        merge_at = {}
        
        for node in G_labeled.traverse("postorder"):
            if node.is_leaf():
                continue
            
            child_labels = {child.label if child.is_leaf() else merge_at.get(id(child))
                            for child in node.children}
            
            if len(child_labels) != 1 or None in child_labels:
                continue
            
            for child in node.children:
                merge_at.pop(id(child), None)
            merge_at[id(node)] = child_labels.pop()
        
        for node in G_labeled.traverse("preorder"):
            if id(node) not in merge_at:
                continue
            # Descend the tree, check if node is the merge trigger
            
            ind_list = [tip.indID for tip in node.iter_leaves()]
            # When trigger node hit, retrieve indID for every of its
            # descending leaves
            
            if node.up is not None:
                node.dist += node.get_farthest_leaf()[1]
                # Add node branch lenght and branch lengh down to leaf
            else:
                node.dist = 0.0 # root
                
            while node.children:
                node.children.pop().up = None # Remove children
                
            merge_at.pop(id(node)) # Remove node merge trigger
            node.add_feature("ind", ind_list) # Assign to node its collapsed ind list
        


    if species_definition == "time_threshold":
        print("time threshold")

    if species_definition == "gmyc":
        print("gmyc")
        
    if species_definition == "phylosample":
        print("phylosample")
    # il existe aussi PTP mPTP treeClustering
    
    
    
    for spID, tip in enumerate(G_labeled.iter_leaves(), start=1):
        if not hasattr(tip, "ind"):
            tip.add_feature("ind", [tip.indID]) # Leaves that didn't merged = singleton ; give them ind feature too
        tip.name = f'sp{spID}' # Rename every tip --> at this point they must be all different species
    Phylo = G_labeled
    Phylo.add_feature("species_definition", species_definition)
    
    if debug:
        print(Phylo.get_ascii(attributes=["name", "ind"]))
    
    return Phylo
















if __name__ == "__main__":
        import doctest
        doctest.testmod()
        # aventure humaine