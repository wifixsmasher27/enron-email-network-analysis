import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

print("Loading graph for degree distribution...")
# Load the mapped edges
G = nx.read_edgelist('edges_mapped.txt', create_using=nx.DiGraph(), nodetype=int)

in_degrees = [d for n, d in G.in_degree() if d > 0]
out_degrees = [d for n, d in G.out_degree() if d > 0]

# 1. Generate Degree Distribution Plot (Log-Log Scale)
plt.figure(figsize=(8, 6))
plt.hist(in_degrees, bins=np.logspace(0, np.log10(max(in_degrees)), 50), alpha=0.6, color='blue', label='In-Degree')
plt.hist(out_degrees, bins=np.logspace(0, np.log10(max(out_degrees)), 50), alpha=0.6, color='red', label='Out-Degree')
plt.gca().set_xscale("log")
plt.gca().set_yscale("log")
plt.xlabel('Degree (Log Scale)', fontsize=12)
plt.ylabel('Frequency (Log Scale)', fontsize=12)
plt.title('In-Degree and Out-Degree Distribution of Enron Network', fontsize=14)
plt.legend()
plt.grid(True, which="both", ls="--", alpha=0.3)
plt.savefig('degree_plot.png', dpi=300, bbox_inches='tight')
print("Saved degree_plot.png")

# 2. Generate Community Size Bar Chart
print("Loading community data...")
comm_df = pd.read_csv('community_summary.csv')
top_20_comms = comm_df.head(20)

plt.figure(figsize=(10, 6))
plt.bar(range(len(top_20_comms)), top_20_comms['size'], color='indigo', alpha=0.8)
plt.xticks(range(len(top_20_comms)), top_20_comms['community_id'], rotation=45)
plt.xlabel('Community ID', fontsize=12)
plt.ylabel('Number of Nodes', fontsize=12)
plt.title('Top 20 Largest Communities in Enron Network', fontsize=14)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.savefig('community_plot.png', dpi=300, bbox_inches='tight')
print("Saved community_plot.png")