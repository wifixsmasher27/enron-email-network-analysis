# show_top.py
import pandas as pd

df = pd.read_csv("node_metrics_with_originals.csv", dtype=str)
df['pagerank'] = df['pagerank'].astype(float)
print("Top 10 by PageRank:")
print(df.sort_values('pagerank', ascending=False).head(10)[['original_id','node','pagerank']].to_string(index=False))
print("\nTop 10 by Betweenness:")
df['betweenness'] = df['betweenness'].astype(float)
print(df.sort_values('betweenness', ascending=False).head(10)[['original_id','node','betweenness']].to_string(index=False))
print("\nTop 10 communities by size:")
comm = pd.read_csv("community_summary.csv")
print(comm.sort_values('size', ascending=False).head(10).to_string(index=False))
