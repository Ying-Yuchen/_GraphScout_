import json
import os
import argparse
import csv
import re
from typing import Any, Dict, List, Set, Tuple
from tqdm import tqdm



def infer_amazon_node_type_from_relation(relation: str) -> str:
    """
    Infer node_type for dangling amazon nodes from relation name.
    Rules (case-insensitive):
      - contains 'item'  -> 'item'
      - contains 'brand' -> 'brand'
      - else -> 'unknown'
    """
    s = (relation or "").lower()
    if "item" in s:
        return "item"
    if "brand" in s:
        return "brand"
    return "unknown"



# -----------------------------
# Helpers
# -----------------------------
def normalize_rel_type(label: str) -> str:
    """Neo4j relationship TYPE normalization."""
    s = (label or "UNKNOWN").strip().upper()
    s = s.replace("-", "_").replace(" ", "_")
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "UNKNOWN"


def normalize_prop_key(k: str) -> str:
    """
    Neo4j property key (CSV header) normalization:
    - letters/digits/underscore only
    - spaces/dashes -> underscore
    - collapse underscores
    """
    s = (k or "").strip()
    s = s.replace("-", "_").replace(" ", "_")
    s = re.sub(r"[^A-Za-z0-9_]", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "UNKNOWN_KEY"


def normalize_node_label(label: str) -> str:
    """Neo4j node label normalization (for :LABEL column)."""
    s = (label or "UNKNOWN").strip()
    s = s.replace("-", "_").replace(" ", "_")
    s = re.sub(r"[^A-Za-z0-9_]", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    if not s:
        s = "UNKNOWN"
    if not re.match(r"^[A-Za-z]", s):
        s = "L_" + s
    return s


def clean_text(v: Any) -> str:
    if v is None:
        return ""
    if not isinstance(v, str):
        v = str(v)
    v = v.replace("\n", " ").replace("\r", " ")
    QUOTE_CHARS = ['"', "“", "”", "„", "‟", "＂"]
    for q in QUOTE_CHARS:
        v = v.replace(q, "'")
    return v.strip()


def to_csv_cell(v: Any) -> str:
    """
    Convert a value to a CSV-safe cell string.
    - scalar -> string
    - dict/list -> JSON string
    - None -> empty
    """
    if v is None:
        return ""
    if isinstance(v, (str, int, float, bool)):
        return clean_text(v)[:1024]
    try:
        return clean_text(json.dumps(v, ensure_ascii=False))[:1024]
    except Exception:
        return clean_text(str(v))[:1024]


def canonical_node_type(raw_node_type_key: str, features: Dict[str, Any]) -> str:
    """
    Determine node_type:
    - prefer features["node_type"]
    - else derive from json key by stripping '_nodes' suffix
    """
    node_t_alter = raw_node_type_key[:-6] if raw_node_type_key.endswith("_nodes") else raw_node_type_key
    return str(features.get("node_type", node_t_alter))


def normalize_dataset_key(path: str) -> str:
    """
    Dataset key derived from folder name, normalized to match NODE_TEXT_KEYS keys.
    e.g. 'materials-science' -> 'materials_science'
    """
    base = os.path.basename(os.path.abspath(path)).lower()
    base = base.replace("-", "_").replace(" ", "_")
    base = re.sub(r"_+", "_", base).strip("_")
    return base


def write_count_dict_txt(path: str, dataset_key: str, counts: Dict[str, int]) -> None:
    """
    Write as:
    {dataset_key: {k1: v1, k2: v2, ...}}
    Using JSON for easy downstream parsing.
    """
    obj = {dataset_key: dict(sorted(counts.items(), key=lambda x: (-x[1], x[0])))}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_all_node_type_txt(path: str, type_to_keys: Dict[str, Set[str]]) -> None:
    """
    Write as:
    {"paper": ["title", ...], "author": ["name", "organization", ...], ...}
    """
    obj = {t: sorted(list(keys)) for t, keys in sorted(type_to_keys.items(), key=lambda x: x[0])}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# -----------------------------
# Main
# -----------------------------
def main():
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--path", type=str, required=True, help="Dataset folder containing graph.json")
    argparser.add_argument("--out", type=str, default=None, help="Output folder (default: same as --path)")
    argparser.add_argument(
        "--keep_original_prop_keys",
        action="store_true",
        help="Do NOT normalize property keys in CSV header; use them as-is (riskier).",
    )
    argparser.add_argument(
        "--include_unlisted_node_types",
        action="store_true",
        help="(Deprecated/no-op in 'all props' mode) Kept for backward compatibility.",
    )
    args = argparser.parse_args()

    dataset_key = normalize_dataset_key(args.path)
    out_dir = args.out or args.path
    os.makedirs(out_dir, exist_ok=True)

    graph_path = os.path.join(args.path, "graph.json")
    if not os.path.exists(graph_path):
        raise FileNotFoundError(f"graph.json not found at: {graph_path}")

    with open(graph_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("graph.json root must be a dict")

    # Quick stats
    for k, v in data.items():
        print(k, len(v) if isinstance(v, dict) else "(non-dict)")

    # 1) Collect nodes + node type counts + ALL property keys + per-node_type keys
    node_set: Set[str] = set()
    node_records: List[Tuple[str, str, Dict[str, Any]]] = []
    node_type_counts: Dict[str, int] = {}

    all_prop_keys: Set[str] = set()
    node_type_to_prop_keys: Dict[str, Set[str]] = {}

    for raw_node_type_key, nodes_dict in data.items():
        if not isinstance(nodes_dict, dict):
            continue

        for node_id, payload in nodes_dict.items():
            if node_id in node_set:
                continue
            if not isinstance(payload, dict):
                continue

            features = payload.get("features", {})
            if not isinstance(features, dict):
                features = {}

            node_t = canonical_node_type(raw_node_type_key, features)

            node_set.add(node_id)
            node_records.append((node_id, node_t, features))
            node_type_counts[node_t] = node_type_counts.get(node_t, 0) + 1

            # collect prop keys (ALL)
            for k in features.keys():
                if k is None:
                    continue
                ks = str(k)
                all_prop_keys.add(ks)
                if ks != "node_type":
                    node_type_to_prop_keys.setdefault(node_t, set()).add(ks)


    # -----------------------------
    # (Amazon only) Add dangling nodes found in edges but missing in node list
    # -----------------------------
    if dataset_key == "amazon":
        added = 0
        for raw_node_type_key, nodes_dict in data.items():
            if not isinstance(nodes_dict, dict):
                continue
            for src, payload in nodes_dict.items():
                if not isinstance(payload, dict):
                    continue
                neighbors_map = payload.get("neighbors", {})
                if not isinstance(neighbors_map, dict):
                    continue

                for relation, neighbors in neighbors_map.items():
                    if not isinstance(neighbors, list):
                        continue

                    inferred_tgt_type = infer_amazon_node_type_from_relation(relation)

                    for tgt in neighbors:
                        if tgt in node_set:
                            continue

                        node_set.add(tgt)
                        node_records.append((tgt, inferred_tgt_type, {}))
                        node_type_counts[inferred_tgt_type] = node_type_counts.get(inferred_tgt_type, 0) + 1
                        node_type_to_prop_keys.setdefault(inferred_tgt_type, set())
                        added += 1

        print(f"[OK] amazon: added {added} dangling nodes inferred from edges")

    all_prop_keys.discard("id")
    all_prop_keys.discard("node_type")

    header_props = sorted(all_prop_keys)

    # 2) Header property mapping (optionally normalize)
    if args.keep_original_prop_keys:
        prop_key_map = {k: k for k in header_props}
        header_cols = header_props[:]
    else:
        used: Set[str] = set()
        prop_key_map: Dict[str, str] = {}
        header_cols = []
        for raw_k in header_props:
            nk = normalize_prop_key(raw_k)
            base = nk
            i = 2
            while nk in used:
                nk = f"{base}_{i}"
                i += 1
            used.add(nk)
            prop_key_map[raw_k] = nk
            header_cols.append(nk)

    # 3) Write nodes.csv (ALL props as columns)
    nodes_header = [f"id:ID({dataset_key})", "node_type"]
    nodes_header += header_cols
    nodes_header += [":LABEL"]

    nodes_path = os.path.join(out_dir, "nodes.csv")
    with open(nodes_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        writer.writerow(nodes_header)

        for node_id, node_t, features in tqdm(node_records):
            row = [node_id, node_t]
            for raw_k in header_props:
                row.append(to_csv_cell(features.get(raw_k)))
            row.append(";".join([normalize_node_label(dataset_key), normalize_node_label(node_t)]))
            writer.writerow(row)

    print(f"[OK] wrote {nodes_path} ({len(node_records)} nodes, {len(header_props)} props columns)")

    # 4) Write edges.csv (dedup) + edge type counts (based on dedup edges)
    edges_header = [f":START_ID({dataset_key})", f":END_ID({dataset_key})", "relation:TYPE"]
    edge_set: Set[Tuple[str, str, str]] = set()
    edge_type_counts: Dict[str, int] = {}
    edges_path = os.path.join(out_dir, "edges.csv")

    with open(edges_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        writer.writerow(edges_header)

        for raw_node_type_key, nodes_dict in data.items():
            if not isinstance(nodes_dict, dict):
                continue

            for src, payload in tqdm(nodes_dict.items()):
                if src not in node_set:
                    continue
                if not isinstance(payload, dict):
                    continue

                neighbors_map = payload.get("neighbors", {})
                if not isinstance(neighbors_map, dict):
                    continue

                for relation, neighbors in neighbors_map.items():
                    rel = normalize_rel_type(relation)
                    if not isinstance(neighbors, list):
                        continue

                    for tgt in neighbors:
                        if tgt not in node_set:
                            if dataset_key == "amazon":
                                inferred_tgt_type = infer_amazon_node_type_from_relation(relation)
                                node_set.add(tgt)
                                node_records.append((tgt, inferred_tgt_type, {}))
                                node_type_counts[inferred_tgt_type] = node_type_counts.get(inferred_tgt_type, 0) + 1
                                node_type_to_prop_keys.setdefault(inferred_tgt_type, set())
                            else:
                                print(f"[WARN] missing node: {tgt}")
                                continue

                        trip = (src, tgt, rel)
                        if trip in edge_set:
                            continue
                        edge_set.add(trip)
                        writer.writerow([src, tgt, rel])
                        edge_type_counts[rel] = edge_type_counts.get(rel, 0) + 1

    print(f"[OK] wrote {edges_path} ({len(edge_set)} relationships)")

    # 5) Write node_num.txt / edge_num.txt
    node_num_path = os.path.join(out_dir, "node_num.txt")
    edge_num_path = os.path.join(out_dir, "edge_num.txt")
    write_count_dict_txt(node_num_path, dataset_key, node_type_counts)
    write_count_dict_txt(edge_num_path, dataset_key, edge_type_counts)
    print(f"[OK] wrote {node_num_path} ({len(node_type_counts)} node types)")
    print(f"[OK] wrote {edge_num_path} ({len(edge_type_counts)} edge types)")

    # 6) Write all_node_type.txt in ORIGINAL folder (--path)
    all_node_type_path = os.path.join(args.path, "all_node_type.txt")
    write_all_node_type_txt(all_node_type_path, node_type_to_prop_keys)
    print(f"[OK] wrote {all_node_type_path} ({len(node_type_to_prop_keys)} node types)")


if __name__ == "__main__":
    main()
