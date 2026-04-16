# save_id_map.py
import os
import json

CLEAN_EDGEFILE = "edges_cleaned.txt"
MAPPED_EDGEFILE = "edges_mapped.txt"
ID_MAP_FILE = "id_map.json"

def map_nodes_to_ints(in_path, out_path, id_map_path):
    id_map = {}
    next_id = 0
    with open(in_path, "r", errors="ignore") as fin, open(out_path, "w") as fout:
        for line in fin:
            parts = line.split()
            if len(parts) < 2:
                continue
            u, v = parts[0], parts[1]
            if u not in id_map:
                id_map[u] = str(next_id); next_id += 1
            if v not in id_map:
                id_map[v] = str(next_id); next_id += 1
            fout.write(f"{id_map[u]} {id_map[v]}\n")
    with open(id_map_path, "w", encoding="utf-8") as f:
        json.dump(id_map, f)
    print(f"Mapping complete. {next_id} unique nodes mapped. Saved {id_map_path} and {out_path}.")

if __name__ == "__main__":
    if not os.path.exists(CLEAN_EDGEFILE):
        raise SystemExit(f"Missing {CLEAN_EDGEFILE}. Run the cleaning step first.")
    map_nodes_to_ints(CLEAN_EDGEFILE, MAPPED_EDGEFILE, ID_MAP_FILE)
