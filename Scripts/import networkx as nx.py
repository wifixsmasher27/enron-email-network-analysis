import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
import random
import time
from tqdm import tqdm
import community as community_louvain # python-louvain

print("1. Loading Enron dataset...")
start_time = time.time()
# Load graph, ignoring comments. Using str for nodes prevents parsing errors.
G = nx.read_edgelist('Email-Enron.txt', create_using=nx.DiGraph(), nodetype=str, comments='#')
print(f"Graph loaded in {time.time() - start_time:.2f} seconds.")
print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")

print("\n2. Calculating PageRank (Influence)...")
pr = nx.pagerank(G, alpha=0.85)
top_pr_nodes = sorted(pr, key=pr.get, reverse=True)

print("\n3. Calculating Approximate Betweenness Centrality (Bottlenecks)...")
# k=100 makes this run in seconds/minutes instead of hours
bc = nx.betweenness_centrality(G, k=100, normalized=True, endpoints=False, seed=42)
top_bc_nodes = sorted(bc, key=bc.get, reverse=True)

print("\n4. Detecting Communities (Louvain Method)...")
# Louvain requires an undirected graph
G_undirected = G.to_undirected()
# Partition the graph
partition = community_louvain.best_partition(G_undirected)
num_communities = len(set(partition.values()))
community_sizes = pd.Series(list(partition.values())).value_counts()
largest_community_size = community_sizes.iloc[0]
print(f"Found {num_communities} communities. Largest has {largest_community_size} nodes.")

print("\n5. Saving Node Metrics to CSV...")
df = pd.DataFrame({
    'Node': list(pr.keys()),
    'PageRank': list(pr.values()),
    'Betweenness': [bc.get(n, 0) for n in pr.keys()],
    'Community': [partition.get(n, -1) for n in pr.keys()]
})
df.to_csv('enron_node_metrics.csv', index=False)
print("Saved to 'enron_node_metrics.csv'.")

print("\n6. Simulating Robustness (Targeted vs Random Attack)...")
def get_lcc_size(graph):
    """Returns the size of the largest weakly connected component."""
    if len(graph) == 0: return 0
    return len(max(nx.weakly_connected_components(graph), key=len))

# Copy graphs for simulation
G_targeted = G.copy()
G_random = G.copy()

targeted_sizes = [get_lcc_size(G_targeted)]
random_sizes = [targeted_sizes[0]]

# Get top 50 hubs and 50 random nodes
top_50_hubs = top_pr_nodes[:50]
random_50_nodes = random.sample(list(G.nodes()), 50)

print("Removing nodes...")
for target_node, rand_node in tqdm(zip(top_50_hubs, random_50_nodes), total=50):
    if G_targeted.has_node(target_node):
        G_targeted.remove_node(target_node)
    if G_random.has_node(rand_node):
        G_random.remove_node(rand_node)
        
    targeted_sizes.append(get_lcc_size(G_targeted))
    random_sizes.append(get_lcc_size(G_random))

print("\n7. Plotting Robustness Results...")
plt.figure(figsize=(8, 5))
plt.plot(range(51), targeted_sizes, marker='o', color='red', label='Targeted Attack (Top Hubs)')
plt.plot(range(51), random_sizes, marker='s', color='blue', label='Random Failure')
plt.title("Network Robustness: Enron Email Corpus")
plt.xlabel("Number of Nodes Removed")
plt.ylabel("Size of Largest Connected Component")
plt.legend()
plt.grid(True)
plt.savefig("robustness_plot.png", dpi=300, bbox_inches='tight')
print("Plot saved as 'robustness_plot.png'.")
print("\nAnalysis Complete! You can now fill out your report.")