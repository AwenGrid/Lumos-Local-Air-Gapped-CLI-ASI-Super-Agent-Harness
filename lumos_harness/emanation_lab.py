"""
emanation_lab.py — v1.7 Comparative Cosmology DAG Lab (WP 1.6 Emanation Topology).

Loads all 25 scholarly cosmological emanation schemas (`data/emanation_schemas/*.json`)
into labelled NetworkX DAGs and runs deterministic graph-theoretic comparisons:
  - Exact structural & role-labelled VF2 isomorphism checks
  - Weisfeiler-Leman (WL) graph hash & subtree kernel similarity
  - WP 1.6 Graduated 9x9 Role-Similarity Matrix & timeout-bounded Graph Edit Distance (GED)
  - Zero-contact structural convergence cluster detection (reproducing the 5-way convergence
    across Tibetan, Greek, Chinese, Vedic, and Orphic depth-4 chains)
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import networkx as nx  # type: ignore
except ImportError:
    nx = None


ROLE_ORDER = [
    "source",
    "first_emanation",
    "intellect",
    "soul",
    "intermediary",
    "fallen",
    "demiurge",
    "matter",
    "process",
]

ROLE_INDEX = {role: i for i, role in enumerate(ROLE_ORDER)}

# Verified WP 1.6 Symmetric 9x9 Graduated Role-Similarity Cost Matrix (0.0 = identical, 1.0 = max distant)
ROLE_SIMILARITY_MATRIX = np.array(
    [
        # src   fem   int   soul  intr  fall  demi  matt  proc
        [0.0, 0.2, 0.5, 0.7, 0.8, 1.0, 0.9, 1.0, 0.8],  # source
        [0.2, 0.0, 0.3, 0.5, 0.6, 0.9, 0.8, 1.0, 0.7],  # first_emanation
        [0.5, 0.3, 0.0, 0.3, 0.5, 0.8, 0.6, 1.0, 0.6],  # intellect
        [0.7, 0.5, 0.3, 0.0, 0.3, 0.6, 0.5, 0.8, 0.5],  # soul
        [0.8, 0.6, 0.5, 0.3, 0.0, 0.4, 0.4, 0.6, 0.4],  # intermediary
        [1.0, 0.9, 0.8, 0.6, 0.4, 0.0, 0.5, 0.5, 0.6],  # fallen
        [0.9, 0.8, 0.6, 0.5, 0.4, 0.5, 0.0, 0.4, 0.5],  # demiurge
        [1.0, 1.0, 1.0, 0.8, 0.6, 0.5, 0.4, 0.0, 0.7],  # matter
        [0.8, 0.7, 0.6, 0.5, 0.4, 0.6, 0.5, 0.7, 0.0],  # process
    ],
    dtype=np.float64,
)


def role_substitution_cost(role_a: str, role_b: str, graduated: bool = True) -> float:
    if role_a == role_b:
        return 0.0
    if not graduated:
        return 1.0
    i = ROLE_INDEX.get(role_a)
    j = ROLE_INDEX.get(role_b)
    if i is None or j is None:
        return 1.0
    return float(ROLE_SIMILARITY_MATRIX[i, j])


class EmanationTopologyLab:
    """Deterministic DAG comparative cosmology analyzer over the 25 WP 1.6 traditions."""

    def __init__(self, schemas_dir: str | Path):
        self.schemas_dir = Path(schemas_dir)
        self._schemas: Dict[str, Dict[str, Any]] = {}
        self._graphs: Dict[str, Any] = {}
        self._load_all()

    def _load_all(self) -> None:
        if not self.schemas_dir.exists():
            return
        for jp in sorted(self.schemas_dir.glob("*.json")):
            try:
                raw = json.loads(jp.read_text(encoding="utf-8"))
            except Exception:
                continue
            slug = jp.stem.lower()
            self._schemas[slug] = raw
            if nx is not None:
                g = nx.DiGraph(tradition=raw.get("tradition", slug))
                for n in raw.get("nodes", []):
                    nid = str(n.get("id", ""))
                    if nid:
                        g.add_node(
                            nid,
                            name=str(n.get("name", nid)),
                            functional_role=str(n.get("functional_role", "")),
                            level=int(n.get("level", 0) or 0),
                        )
                for e in raw.get("edges", []):
                    src = str(e.get("source", ""))
                    dst = str(e.get("target", ""))
                    if src and dst:
                        g.add_edge(src, dst, relationship=str(e.get("relationship", "emanation")))
                self._graphs[slug] = g

    def _resolve_slug(self, query: str) -> Optional[str]:
        q = query.strip().lower().replace(" ", "_").replace("-", "_")
        if q in self._schemas:
            return q
        for slug, raw in self._schemas.items():
            if q in slug or q in str(raw.get("tradition", "")).lower():
                return slug
        return None

    def list_traditions(self) -> Dict[str, Any]:
        items: List[Dict[str, Any]] = []
        for slug, raw in sorted(self._schemas.items()):
            nodes = raw.get("nodes", [])
            edges = raw.get("edges", [])
            items.append(
                {
                    "slug": slug,
                    "tradition": raw.get("tradition", slug),
                    "primary_source": raw.get("primary_source", ""),
                    "nodes": len(nodes),
                    "edges": len(edges),
                    "roles": sorted({str(n.get("functional_role", "")) for n in nodes if n.get("functional_role")}),
                }
            )
        return {"ok": True, "count": len(items), "traditions": items}

    def graph_invariants(self, tradition_query: str) -> Dict[str, Any]:
        if nx is None:
            return {"ok": False, "error": "networkx not installed."}
        slug = self._resolve_slug(tradition_query)
        if not slug:
            return {"ok": False, "error": f"Unknown tradition: {tradition_query!r}", "available": sorted(self._schemas.keys())}
        g = self._graphs[slug]
        raw = self._schemas[slug]
        is_dag = nx.is_directed_acyclic_graph(g)
        depth = nx.dag_longest_path_length(g) if (is_dag and g.number_of_nodes() > 0) else -1
        out_degs = [d for _, d in g.out_degree()]
        in_degs = [d for _, d in g.in_degree()]
        is_chain = is_dag and max(out_degs or [0]) <= 1 and max(in_degs or [0]) <= 1 and g.number_of_edges() == max(0, g.number_of_nodes() - 1)
        role_counts = dict(Counter(nx.get_node_attributes(g, "functional_role").values()))
        wl_struct = nx.weisfeiler_lehman_graph_hash(g, iterations=3)
        wl_role = nx.weisfeiler_lehman_graph_hash(g, node_attr="functional_role", iterations=3)
        return {
            "ok": True,
            "slug": slug,
            "tradition": raw.get("tradition", slug),
            "primary_source": raw.get("primary_source", ""),
            "node_count": g.number_of_nodes(),
            "edge_count": g.number_of_edges(),
            "is_dag": is_dag,
            "longest_path_depth": depth,
            "topology_family": "linear_chain" if is_chain else "branching_dag",
            "max_out_degree": max(out_degs or [0]),
            "role_distribution": role_counts,
            "wl_hash_structural": wl_struct,
            "wl_hash_role_labelled": wl_role,
        }

    def compare_traditions(self, trad_a: str, trad_b: str, ged_timeout_s: float = 2.0) -> Dict[str, Any]:
        """Compares two cosmology DAGs via VF2 isomorphism, WL kernel, and WP 1.6 graduated GED."""
        if nx is None:
            return {"ok": False, "error": "networkx not installed."}
        slug_a = self._resolve_slug(trad_a)
        slug_b = self._resolve_slug(trad_b)
        if not slug_a or not slug_b:
            return {
                "ok": False,
                "error": f"Could not resolve traditions ({trad_a!r} -> {slug_a}, {trad_b!r} -> {slug_b}).",
                "available": sorted(self._schemas.keys()),
            }
        ga = self._graphs[slug_a]
        gb = self._graphs[slug_b]

        # 1. Exact VF2 structural & role-labelled isomorphism
        gm_struct = nx.algorithms.isomorphism.DiGraphMatcher(ga, gb)
        struct_iso = gm_struct.is_isomorphic()
        gm_role = nx.algorithms.isomorphism.DiGraphMatcher(
            ga, gb, node_match=lambda a, b: a.get("functional_role") == b.get("functional_role")
        )
        role_iso = gm_role.is_isomorphic()

        # 2. Weisfeiler-Leman subtree multiset cosine similarity
        h_a = nx.weisfeiler_lehman_subgraph_hashes(ga, node_attr="functional_role", iterations=2)
        h_b = nx.weisfeiler_lehman_subgraph_hashes(gb, node_attr="functional_role", iterations=2)
        c_a = Counter(h for hs in h_a.values() for h in hs)
        c_b = Counter(h for hs in h_b.values() for h in hs)
        shared_keys = set(c_a) & set(c_b)
        dot = sum(c_a[k] * c_b[k] for k in shared_keys)
        na = sum(v * v for v in c_a.values()) ** 0.5
        nb = sum(v * v for v in c_b.values()) ** 0.5
        wl_cosine = round(dot / (na * nb), 4) if (na > 0 and nb > 0) else 0.0

        # 3. WP 1.6 Graduated Role-Similarity GED (timeout-bounded for snappy CLI)
        def _node_cost(n1: Dict[str, Any], n2: Dict[str, Any]) -> float:
            return role_substitution_cost(
                str(n1.get("functional_role", "")),
                str(n2.get("functional_role", "")),
                graduated=True,
            )

        ged_val: Optional[float] = None
        if struct_iso and role_iso:
            ged_val = 0.0
        else:
            try:
                raw_ged = nx.graph_edit_distance(ga, gb, node_subst_cost=_node_cost, timeout=ged_timeout_s)
                ged_val = round(float(raw_ged), 4) if raw_ged is not None else None
            except Exception:
                ged_val = None

        return {
            "ok": True,
            "tradition_a": slug_a,
            "tradition_b": slug_b,
            "nodes_a": ga.number_of_nodes(),
            "nodes_b": gb.number_of_nodes(),
            "edges_a": ga.number_of_edges(),
            "edges_b": gb.number_of_edges(),
            "vf2_structural_isomorphic": struct_iso,
            "vf2_role_isomorphic": role_iso,
            "wl_role_kernel_cosine": wl_cosine,
            "graduated_role_ged": ged_val,
        }

    def find_zero_contact_convergences(self) -> Dict[str, Any]:
        """Groups all 25 traditions by exact VF2 structural isomorphism classes."""
        if nx is None:
            return {"ok": False, "error": "networkx not installed."}
        # Group quickly by (nodes, edges, wl_structural_hash) then verify exact VF2
        buckets: Dict[Tuple[int, int, str], List[str]] = defaultdict(list)
        for slug, g in sorted(self._graphs.items()):
            sig = (g.number_of_nodes(), g.number_of_edges(), nx.weisfeiler_lehman_graph_hash(g, iterations=3))
            buckets[sig].append(slug)

        clusters: List[Dict[str, Any]] = []
        for (n_nodes, n_edges, _wl), slugs in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
            if len(slugs) < 2:
                continue
            # Exact VF2 confirmation against cluster representative
            rep = self._graphs[slugs[0]]
            verified = [slugs[0]]
            for cand in slugs[1:]:
                if nx.algorithms.isomorphism.DiGraphMatcher(rep, self._graphs[cand]).is_isomorphic():
                    verified.append(cand)
            if len(verified) >= 2:
                is_dag = nx.is_directed_acyclic_graph(rep)
                depth = nx.dag_longest_path_length(rep) if is_dag else -1
                clusters.append(
                    {
                        "cluster_size": len(verified),
                        "nodes": n_nodes,
                        "edges": n_edges,
                        "depth": depth,
                        "traditions": verified,
                    }
                )
        return {
            "ok": True,
            "total_traditions": len(self._graphs),
            "isomorphic_clusters_found": len(clusters),
            "clusters": clusters,
        }
