#!/usr/bin/env python3
"""
compute_robustness.py

Complete script to:
- load a directed Enron graph from edges_mapped.txt (edge list, integer node ids)
- compute PageRank
- compute LCC size series after sequential removal of top-K PageRank nodes (targeted)
- compute random baseline averaged over NUM_RANDOM_TRIALS (10)
- save robustness_plot.png, robustness_numbers.json, robustness_series.csv
- reproducible via fixed seeds

Requirements:
pip install networkx pandas numpy matplotlib tqdm
"""

import json
import random
import argparse
from pathlib import Path
from collections import deque

import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

# -------------------------
# Configuration
# -------------------------
EDGE_LIST_FILE = "edges_mapped.txt"   # one edge per line: "u v"
OUTPUT_DIR = Path(".")
ROBUSTNESS_PLOT = OUTPUT_DIR / "robustness_plot.png"
ROBUSTNESS_SERIES_CSV = OUTPUT_DIR / "robustness_series.csv"
ROBUSTNESS_NUMBERS_JSON = OUTPUT_DIR / "robustness_numbers.json"

NUM_TARGETED_REMOVALS = 50
NUM_RANDOM_TRIALS = 10
RANDOM_BASELINE_SEED = 42
PAGERANK_DAMPING = 0.85
PAGERANK_TOL = 1e-6
PAGE_RANK_MAX_ITER = 1000

# -------------------------
# Utility functions
# -------------------------
def load_graph_from_edgelist(path: Path) -> nx.DiGraph:
    """
    Load a directed graph from an edge list file.
    Each line: u v
    """
    print(f"Loading graph from {path} ...")
    G = nx.read_edgelist(str(path), create_using=nx.DiGraph(), nodetype=int, data=False)
    print(f"Loaded graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G

def largest_weakly_connected_component_size(G: nx.DiGraph) -> int:
    """
    Return size of largest weakly connected component for directed graph G.
    """
    if G.number_of_nodes() == 0:
        return 0
    # Convert to undirected view for weak connectivity
    und = G.to_undirected()
    # networkx.connected_components works on undirected graphs
    largest = max((len(c) for c in nx.connected_components(und)), default=0)
    return largest

def sequential_removal_lcc_series(G_orig: nx.DiGraph, removal_order: list, max_removals: int) -> list:
    """
    Given an original graph and a removal_order (list of nodes),
    remove nodes sequentially up to max_removals and record LCC size after each removal.
    Returns list L where L[0] is initial LCC size (before removals), L[1] after first removal, etc.
    """
    G = G_orig.copy()
    series = [largest_weakly_connected_component_size(G)]
    removals = min(max_removals, len(removal_order))
    for i in range(removals):
        node = removal_order[i]
        if node in G:
            G.remove_node(node)
        series.append(largest_weakly_connected_component_size(G))
    # If fewer removals than max_removals, pad with last value
    while len(series) <= max_removals:
        series.append(series[-1])
    return series

def compute_random_removal_series(G_orig: nx.DiGraph, max_removals: int, rng: random.Random) -> list:
    """
    Compute one trial of random sequential removals and return LCC series.
    """
    nodes = list(G_orig.nodes())
    rng.shuffle(nodes)
    return sequential_removal_lcc_series(G_orig, nodes, max_removals)

# -------------------------
# Main pipeline
# -------------------------
def main():
    parser = argparse.ArgumentParser(description="Compute robustness (targeted vs random) for Enron graph.")
    parser.add_argument("--edges", type=str, default=EDGE_LIST_FILE, help="Edge list file (u v per line)")
    parser.add_argument("--outdir", type=str, default=".", help="Output directory")
    parser.add_argument("--num_targeted", type=int, default=NUM_TARGETED_REMOVALS, help="Number of targeted removals")
    parser.add_argument("--num_random_trials", type=int, default=NUM_RANDOM_TRIALS, help="Number of random trials to average")
    parser.add_argument("--seed", type=int, default=RANDOM_BASELINE_SEED, help="Base random seed")
    args = parser.parse_args()

    edges_path = Path(args.edges)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Load graph
    G = load_graph_from_edgelist(edges_path)

    # Compute PageRank on directed graph
    print("Computing PageRank ...")
    pagerank = nx.pagerank(G, alpha=PAGERANK_DAMPING, tol=PAGERANK_TOL, max_iter=PAGE_RANK_MAX_ITER)
    # Sort nodes by PageRank descending
    sorted_by_pr = sorted(pagerank.items(), key=lambda x: x[1], reverse=True)
    top_nodes_by_pr = [n for n, _ in sorted_by_pr]
    print(f"Top PageRank node: {top_nodes_by_pr[0]} (score {pagerank[top_nodes_by_pr[0]]:.6f})")

    # Targeted removal series (top NUM_TARGETED_REMOVALS by PageRank)
    print(f"Computing targeted removal series for top {args.num_targeted} PageRank nodes ...")
    targeted_order = top_nodes_by_pr  # already sorted descending
    targeted_series = sequential_removal_lcc_series(G, targeted_order, args.num_targeted)

    # Random baseline: average over args.num_random_trials trials
    print(f"Computing random baseline averaged over {args.num_random_trials} trials ...")
    random_trials = []
    for t in range(args.num_random_trials):
        seed = args.seed + t
        rng = random.Random(seed)
        trial_series = compute_random_removal_series(G, args.num_targeted, rng)
        random_trials.append(trial_series)
        print(f"  Trial {t+1}/{args.num_random_trials} done (seed={seed})")

    random_trials_np = np.array(random_trials)  # shape (num_trials, num_targeted+1)
    random_mean = list(np.mean(random_trials_np, axis=0))
    random_std = list(np.std(random_trials_np, axis=0, ddof=0))
    random_sem = list(np.std(random_trials_np, axis=0, ddof=0) / np.sqrt(args.num_random_trials))

    # Save numeric outputs
    print("Saving numeric outputs ...")
    # Save series CSV: columns: r, targeted, random_mean, random_std
    df = pd.DataFrame({
        "r": list(range(0, args.num_targeted + 1)),
        "targeted_lcc": targeted_series,
        "random_mean_lcc": random_mean,
        "random_std_lcc": random_std
    })
    df.to_csv(outdir / ROBUSTNESS_SERIES_CSV.name, index=False)
    print(f"Saved series CSV to {outdir / ROBUSTNESS_SERIES_CSV.name}")

    # Save summary JSON
    summary = {
        "initial_lcc_size": int(targeted_series[0]),
        "lcc_after_10_targeted_removals": int(targeted_series[10]) if len(targeted_series) > 10 else None,
        "lcc_after_25_targeted_removals": int(targeted_series[25]) if len(targeted_series) > 25 else None,
        "lcc_after_50_targeted_removals": int(targeted_series[50]) if len(targeted_series) > 50 else None,
        "num_targeted_removals": args.num_targeted,
        "num_random_trials": args.num_random_trials,
        "random_baseline_mean_first_values": [int(x) for x in random_mean[:5]],
        "random_baseline_std_first_values": [float(x) for x in random_std[:5]],
        "pagerank_top_10": [{ "node": int(n), "score": float(pagerank[n]) } for n in top_nodes_by_pr[:10]]
    }
    with open(outdir / ROBUSTNESS_NUMBERS_JSON.name, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary JSON to {outdir / ROBUSTNESS_NUMBERS_JSON.name}")

    # Plotting
    print("Plotting robustness figure ...")
    r_vals = list(range(0, args.num_targeted + 1))
    plt.figure(figsize=(10, 5))
    plt.plot(r_vals, targeted_series, color="red", lw=2, label=f"Targeted (top {args.num_targeted} PageRank)")
    plt.plot(r_vals, random_mean, color="blue", lw=2, label=f"Random (avg over {args.num_random_trials} trials)")
    # Add shaded area for +/- 1 std (optional)
    lower = np.array(random_mean) - np.array(random_std)
    upper = np.array(random_mean) + np.array(random_std)
    plt.fill_between(r_vals, lower, upper, color="blue", alpha=0.15, label="Random ±1 std")
    plt.xlabel("Number of nodes removed")
    plt.ylabel("Largest weakly connected component size")
    plt.title("Network robustness: targeted vs random node removal")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(outdir / ROBUSTNESS_PLOT.name, dpi=300)
    plt.close()
    print(f"Saved robustness plot to {outdir / ROBUSTNESS_PLOT.name}")

    print("Done.")

if __name__ == "__main__":
    main()
