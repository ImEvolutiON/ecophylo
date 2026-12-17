# -*- coding: utf-8 -*-
"""

Created on Wed May 13 11:42:50 2020

@author : Maxime Jaunatre <maxime.jaunatre@yahoo.fr>
@author : Elizabeth Bathelemy <barthelemy.elizabeth@gmail.com>
@author : Théo Driancourt <imevolutionmodding@gmail.com>

Functions :
    getLTT
    getSAD
    getAbund
    getDeme

"""
from collections import Counter

import numpy as np
from ete3 import TreeNode

def getSAD(tree, method="rad", base=1.1, species_definition=None):
    if method not in ("rad", "exact", "binned"):
        raise ValueError("method must be 'rad', 'exact' or 'binned'.")
    if method == "binned" and base <=1:
        raise ValueError("base muste be greater than 1.")
        if species_definition is None:
            species_definition = getattr(tree, "species_definition", None)
        if species_definition not in ("loose", "lacy"):
            raise ValueError("species_definition must be 'loose' or 'lacy'")
        
    abund = getAbund(tree, species_definition=species_definition)

    if method == "rad":
        return np.sort(abund)[::-1]
    
    if method == "exact":
        return np.bincount(abund, minlength=sum(abund)+1)[1:]
    
    if method == "binned":
        raise NotImplementedError("method='binned' is not implemented")

def getLTT(tree, species_definition = None, graph = False):
    if not isinstance(tree, TreeNode):
        raise ValueError("tree must be an ETE3 TreeNode")
    if species_definition is None:
        species_definition = getattr(tree, "species_definition", None)
    if species_definition not in ("loose", "lacy"):
        raise ValueError("species_definition must be 'loose' or 'lacy'")
    if not isinstance(graph, bool):
        raise ValueError("graph must be a boolean")
        
        
    node_depth = {tree: 0.0}
    min_tip_depth = float("inf")
    tree_height = 0.0
    
    for node in tree.traverse("preorder"):
        if node is not tree:
            node_depth[node] = node_depth[node.up] + float(node.dist)
        if node.is_leaf():
            depth = node_depth[node]
            min_tip_depth = min(min_tip_depth, depth)
            tree_height = max(tree_height, depth)
            
    if tree_height and (tree_height - min_tip_depth) / tree_height > 1e-8:
        print("Tree is not ultrametric")
    
    events = {tree_height: 0}
    for node, depth in node_depth.items():
        n_children = len(node.children)
        if n_children >= 2:
            age = max(0.0, tree_height-depth)
            events[age] = events.get(age, 0) + n_children-1
            
    ages = sorted(events, reverse=True)
    lineages = []
    current_lineages = 1
    for age in ages:
        current_lineages += events[age]
        lineages.append(current_lineages)

    if not np.isclose(ages[-1], 0.0, atol=1e-12):
        ages.append(0.0)
        lineages.append(current_lineages)

    times = [ages[0] - age for age in ages]
    result = {"time": times,
        "age": ages,
        "lineages": lineages,
        "species_definition": species_definition,
        "age_type": "phylogenetic"}

    if graph:
        try:
            import pandas as pd
            import plotnine as p9
        except ImportError as exc:
            raise ImportError("graph=True requires pandas and plotnine") from exc

        data = pd.DataFrame({"time": times, "age": ages, "lineages": lineages})
        result["plot"] = (
            p9.ggplot(data, p9.aes(x="time", y="lineages"))
            + p9.geom_step()
            + p9.theme_classic()
            + p9.labs(
                x="time from oldest retained event to present",
                y="Number of lineages",
                title="Through-Time Curve")
            )
    return result

    
            
def getAbund(tree, samples=None, species_definition=None):
    if not isinstance(tree, TreeNode):
        raise ValueError("tree must be an ETE3 TreeNode")
    if species_definition is None:
        species_definition = getattr(tree, "species_definition", None)
    if species_definition not in ("loose", "lacy"):
        raise ValueError("species_definition must be 'loose' or 'lacy'")
    if samples is not None and not isinstance(samples, int):
        raise ValueError("samples must be an integer")

    abund = [len(tip.ind) for tip in tree.iter_leaves()]

    if samples is not None and sum(abund) != samples:
        raise ValueError("The sum of species abundances must equal samples")
    return abund

def getDeme(tree, div=False, species_definition=None):
    if not isinstance(tree, TreeNode):
        raise ValueError("tree must be an ETE3 TreeNode")
    if species_definition is None:
        species_definition = getattr(tree, "species_definition", None)
    if species_definition not in ("loose", "lacy"):
        raise ValueError("species_definition must be 'loose' or 'lacy'")
    rows = []
    diversity = Counter()
    n_demes = 1

    for tip in tree.iter_leaves():
        counts = Counter()
        for individual in tip.ind:
            _, separator, suffix = individual.rpartition("_")
            deme = int(suffix) if separator and suffix.isdecimal() else 0
            counts[deme] += 1
        if counts:
            n_demes = max(n_demes, max(counts) + 1)

        if div:
            diversity.update(counts.keys())
        else:
            rows.append(counts)

    if div:
        return [diversity[deme] for deme in range(n_demes)]

    return [[counts.get(deme, 0) for deme in range(n_demes)] for counts in rows]
