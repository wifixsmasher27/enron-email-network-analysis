#!/usr/bin/env python3
"""
enron_analysis.py
Optimized analysis for the Enron email network.
Outputs:
 - node_metrics.csv
 - community_summary.csv
 - robustness_plot.png
"""

import os
import time
import random
from collections import Counter, defaultdict

import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

# Try to import python-louvain (community). If not available, instruct user.
try:
    import community as community_louvain
except Exception as e:
    community_louvain = None

# -------------------------
# Config
# -------------------------
RAW_EDGEFILE = "Email-Enron.txt"      # original file from SNAP
CLEAN_EDGEFILE = "edges_cleaned.txt" # streaming-cleaned edges (src dst)
MAPPED_EDGEFILE = "edges_mapped.txt" # integer-mapped edges
NODE_METRICS_CSV = "node_metrics.csv"
COMM_SUMMARY_CSV = "community_summary.csv"
ROBUSTNESS_PNG = "robustness_plot.png"

BETWEENNESS_K = 100   # samples for approximate betweenness
TOP_K_HUBS = 50       # number of top PageRank nodes to remove in targeted attack
RANDOM_TRIALS = 5     # number of random-removal trials to average

# -------------------------
# Helpers
# -------------------------
def stream_clean_edges(raw_path, out_path):
    """Stream the raw file and write cleaned edges as 'src dst' per line."""
    if os.path.exists(out_path):
        print(f"{out_path} already exists — skipping cleaning.")
        return
    print("Cleaning raw edge file (streaming)...")
    with open(raw_path, "r", errors="ignore") as fin, open(out_path, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                fout.write(f"{parts[0]} {parts[1]}\n")
    print("Cleaning complete.")

def map_nodes_to_ints(in_path, out_path):
    """Map arbitrary node IDs to compact integers to save memory."""
    if os.path.exists(out_path):
        print(f"{out_path} already exists — skipping mapping.")
        return
    print("Mapping node IDs to integers (streaming)...")
    id_map = {}
    next_id = 0
    with open(in_path, "r") as fin, open(out_path, "w") as fout:
        for line in fin:
            u, v = line.split()
            if u not in id_map:
                id_map[u] = str(next_id); next_id += 1
            if v not in id_map:
                id_map[v] = str(next_id); next_id += 1
            fout.write(f"{id_map[u]} {id_map[v]}\n")
    print(f"Mapping complete. {next_id} unique nodes mapped.")

def load_graph_mapped(path):
    """Load a directed graph from a mapped edge list (integer node ids)."""
    print("Loading mapped graph into NetworkX DiGraph...")
    start = time.time()
    G = nx.read_edgelist(path, create_using=nx.DiGraph(), nodetype=int)
    print(f"Loaded graph: nodes={G.number_of_nodes()}, edges={G.number_of_edges()} in {time.time()-start:.2f}s")
    return G

def compute_pagerank(G):
    print("Computing PageRank...")
    start = time.time()
    pr = nx.pagerank(G, tol=1e-6)
    print(f"PageRank computed in {time.time()-start:.2f}s")
    return pr

def compute_approx_betweenness(G, k=BETWEENNESS_K, seed=42):
    print(f"Computing approximate betweenness centrality (k={k})...")
    start = time.time()
    # Use approximation API
    bc = nx.betweenness_centrality(G, k=k, normalized=True, seed=seed)
    print(f"Betweenness computed in {time.time()-start:.2f}s")
    return bc

def detect_communities(G_undirected):
    if community_louvain is None:
        raise RuntimeError("python-louvain (community) not installed. Install with: py -m pip install python-louvain")
    print("Detecting communities with Louvain method...")
    start = time.time()
    partition = community_louvain.best_partition(G_undirected)
    print(f"Communities detected in {time.time()-start:.2f}s")
    return partition

def largest_wcc_size(G):
    return len(max(nx.weakly_connected_components(G), key=len))

def simulate_targeted_removal(G_orig, top_nodes):
    G = G_orig.copy()
    sizes = [largest_wcc_size(G)]
    for node in top_nodes:
        if node in G:
            G.remove_node(node)
        sizes.append(largest_wcc_size(G))
    return sizes

def simulate_random_removal(G_orig, num_remove, trials=RANDOM_TRIALS):
    n = G_orig.number_of_nodes()
    sizes_avg = [0] * (num_remove + 1)
    for t in range(trials):
        G = G_orig.copy()
        sizes = [largest_wcc_size(G)]
        nodes = list(G.nodes())
        random.shuffle(nodes)
        for i in range(num_remove):
            G.remove_node(nodes[i])
            sizes.append(largest_wcc_size(G))
        sizes_avg = [a + b for a, b in zip(sizes_avg, sizes)]
    sizes_avg = [s / trials for s in sizes_avg]
    return sizes_avg

# -------------------------
# Main workflow
# -------------------------
def main():
    # 1. Clean and map files (streaming)
    if not os.path.exists(CLEAN_EDGEFILE):
        if not os.path.exists(RAW_EDGEFILE):
            raise FileNotFoundError(f"Raw edge file not found: {RAW_EDGEFILE}")
        stream_clean_edges(RAW_EDGEFILE, CLEAN_EDGEFILE)
    else:
        print(f"Found cleaned edges: {CLEAN_EDGEFILE}")

    if not os.path.exists(MAPPED_EDGEFILE):
        map_nodes_to_ints(CLEAN_EDGEFILE, MAPPED_EDGEFILE)
    else:
        print(f"Found mapped edges: {MAPPED_EDGEFILE}")

    # 2. Load graph
    G = load_graph_mapped(MAPPED_EDGEFILE)

    # 3. Compute PageRank
    pr = compute_pagerank(G)
    # Top nodes by PageRank
    top_by_pr = sorted(pr.items(), key=lambda x: x[1], reverse=True)
    top_nodes_pr = [n for n, _ in top_by_pr[:TOP_K_HUBS]]

    # 4. Approximate betweenness
    bc = compute_approx_betweenness(G, k=BETWEENNESS_K, seed=42)
    top_by_bc = sorted(bc.items(), key=lambda x: x[1], reverse=True)

    # 5. Community detection (on undirected graph)
    Gu = G.to_undirected()
    Gu.remove_nodes_from(list(nx.isolates(Gu)))
    partition = detect_communities(Gu)
    comm_sizes = Counter(partition.values())
    largest_comm_id, largest_comm_size = comm_sizes.most_common(1)[0]

    # 6. Save node metrics
    print("Saving node metrics to CSV...")
    nodes = list(pr.keys())
    df = pd.DataFrame({
        "node": nodes,
        "pagerank": [pr[n] for n in nodes],
        "betweenness": [bc.get(n, 0.0) for n in nodes],
        "community": [partition.get(n, -1) for n in nodes]
    })
    df.to_csv(NODE_METRICS_CSV, index=False)
    print(f"Wrote {NODE_METRICS_CSV} ({len(df)} rows)")

    # 7. Save community summary
    comm_df = pd.DataFrame(comm_sizes.items(), columns=["community_id", "size"]).sort_values("size", ascending=False)
    comm_df.to_csv(COMM_SUMMARY_CSV, index=False)
    print(f"Wrote {COMM_SUMMARY_CSV} ({len(comm_df)} communities)")

    # 8. Robustness: targeted vs random
    print("Simulating targeted removal (top PageRank nodes)...")
    targeted_sizes = simulate_targeted_removal(G, top_nodes_pr[:TOP_K_HUBS])

    print("Simulating random removal baseline...")
    random_sizes = simulate_random_removal(G, TOP_K_HUBS, trials=RANDOM_TRIALS)

    # 9. Plot results
    print("Plotting robustness results...")
    x = list(range(0, TOP_K_HUBS + 1))
    plt.figure(figsize=(8, 5))
    plt.plot(x, targeted_sizes, marker='o', color='red', label='Targeted (top PageRank)')
    plt.plot(x, random_sizes, marker='o', color='blue', label=f'Random (avg over {RANDOM_TRIALS} trials)')
    plt.xlabel("Number of nodes removed")
    plt.ylabel("Size of largest weakly connected component")
    plt.title("Network Robustness: Targeted vs Random Removal")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(ROBUSTNESS_PNG, dpi=300)
    print(f"Saved robustness plot to {ROBUSTNESS_PNG}")

    # 10. Print top results for quick copy-paste into report
    print("\n--- TOP RESULTS ---")
    print("Top 10 by PageRank (node: score):")
    for n, s in top_by_pr[:10]:
        print(f"{n}: {s:.6e}")
    print("\nTop 10 by Betweenness (node: score):")
    for n, s in top_by_bc[:10]:
        print(f"{n}: {s:.6e}")
    print(f"\nNumber of communities detected: {len(comm_df)}")
    print(f"Largest community id: {largest_comm_id}, size: {largest_comm_size}")

if __name__ == "__main__":
    start_all = time.time()
    main()
    print(f"\nAll done in {time.time() - start_all:.2f} seconds.")
