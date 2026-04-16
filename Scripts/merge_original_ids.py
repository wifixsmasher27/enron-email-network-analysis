# merge_original_ids.py
import json
import pandas as pd

NODE_METRICS = "node_metrics.csv"
ID_MAP_FILE = "id_map.json"
OUT_FILE = "node_metrics_with_originals.csv"

# Load node metrics
df = pd.read_csv(NODE_METRICS, dtype={"node": str})

# Load id_map and invert
with open(ID_MAP_FILE, "r", encoding="utf-8") as f:
    id_map = json.load(f)
inv_map = {v: k for k, v in id_map.items()}

# Map integer node -> original id
df["original_id"] = df["node"].map(inv_map)

# Optional: reorder columns for readability
cols = ["original_id", "node"] + [c for c in df.columns if c not in ("original_id", "node")]
df = df[cols]

df.to_csv(OUT_FILE, index=False)
print(f"Wrote {OUT_FILE} ({len(df)} rows).")
