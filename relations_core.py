# relations_core.py
# Core utilities for a Streamlit app to explore Relations in Discrete Math.
# Comments are English only.

from __future__ import annotations
from typing import Any, Iterable, List, Tuple, Set
import numpy as np
import pandas as pd
import networkx as nx
import re

Tuple2 = Tuple[Any, Any]

# ------------------------ Parsing and conversion ------------------------

def normalize_universe_from_relation(R: Iterable[Tuple2]) -> List[Any]:
    """Return a sorted list of all distinct elements that appear in R (as strings)."""
    U: Set[Any] = set()
    for a, b in R:
        U.add(a); U.add(b)
    U = set(map(str, U))
    return sorted(U, key=str)

def from_tuples(text: str) -> List[Tuple2]:
    """
    Parse relation from text. Accepted forms:
      {(a,b),(b,c)}, (a,b), a b, a,b; b,c
    Whitespace and parentheses are lenient; output is list of string pairs.
    """
    if not text or not text.strip():
        return []
    t = text.strip().replace("{", "").replace("}", "").replace(";", ",")
    parts = [p.strip() for p in t.split(",") if p.strip()]
    pairs: List[Tuple2] = []
    pair_pattern = re.compile(r"\(?\s*([^,\s\(\)]+)\s*[, ]\s*([^,\s\(\)]+)\s*\)?")
    token_buffer: List[str] = []

    for raw in parts:
        m = pair_pattern.match(raw)
        if m:
            a, b = m.group(1), m.group(2)
            pairs.append((str(a), str(b)))
        else:
            toks = raw.replace("(", " ").replace(")", " ").split()
            token_buffer.extend(toks)

    for i in range(0, len(token_buffer) - 1, 2):
        pairs.append((str(token_buffer[i]), str(token_buffer[i + 1])))
    return pairs

def from_table(df: pd.DataFrame) -> List[Tuple2]:
    """Parse relation from the first two columns of a DataFrame."""
    if df.shape[1] < 2:
        return []
    return [(str(row[0]), str(row[1])) for _, row in df.iloc[:, :2].iterrows()]

def from_adj_matrix(matrix: np.ndarray, universe: List[Any]) -> List[Tuple2]:
    """Convert adjacency matrix (0/1) to list of (a,b) pairs using universe order."""
    R: List[Tuple2] = []
    for i, a in enumerate(universe):
        for j, b in enumerate(universe):
            if int(matrix[i, j]) == 1:
                R.append((str(a), str(b)))
    return R

def to_adj_matrix(R: List[Tuple2], universe: List[Any]) -> np.ndarray:
    """Convert relation list to an adjacency matrix w.r.t. universe order."""
    n = len(universe)
    idx = {str(u): i for i, u in enumerate(universe)}
    mat = np.zeros((n, n), dtype=int)
    for a, b in R:
        if str(a) in idx and str(b) in idx:
            mat[idx[str(a)], idx[str(b)]] = 1
    return mat

def to_dataframe(R: List[Tuple2]) -> pd.DataFrame:
    """Return a 2-column DataFrame of the relation."""
    return pd.DataFrame(R, columns=["x", "y"])

# ------------------------ Property checks ------------------------

def is_reflexive(R: List[Tuple2], U: List[Any]) -> bool:
    S = set(R)
    return all((u, u) in S for u in U)

def is_symmetric(R: List[Tuple2]) -> bool:
    S = set(R)
    return all((b, a) in S for (a, b) in S)

def is_antisymmetric(R: List[Tuple2]) -> bool:
    S = set(R)
    for a, b in S:
        if a != b and (b, a) in S:
            return False
    return True

def is_transitive(R: List[Tuple2]) -> bool:
    S = set(R)
    for a, b in S:
        for c, d in S:
            if b == c and (a, d) not in S:
                return False
    return True

def is_equivalence(R: List[Tuple2], U: List[Any]) -> bool:
    return is_reflexive(R, U) and is_symmetric(R) and is_transitive(R)

def is_partial_order(R: List[Tuple2], U: List[Any]) -> bool:
    return is_reflexive(R, U) and is_antisymmetric(R) and is_transitive(R)

# ------------------------ Witnesses / counterexamples ------------------------

def missing_reflexive_pairs(R: List[Tuple2], U: List[Any]) -> List[Tuple2]:
    S = set(R)
    return [(u, u) for u in U if (u, u) not in S]

def symmetry_violations(R: List[Tuple2]) -> List[Tuple2]:
    S = set(R)
    return [(a, b) for (a, b) in S if (b, a) not in S]

def antisymmetry_violations(R: List[Tuple2]) -> List[Tuple2]:
    S = set(R)
    return [(a, b) for (a, b) in S if a != b and (b, a) in S]

def transitivity_violations(R: List[Tuple2]) -> List[Tuple2]:
    """
    Return triples (a,b,d) that witness missing (a,d).
    If (a,b) and (b,d) are in R but (a,d) is not, we return (a,b,d).
    """
    S = set(R)
    vio = []
    for a, b in S:
        for c, d in S:
            if b == c and (a, d) not in S:
                vio.append((a, b, d))
    seen = set()
    out = []
    for t in vio:
        if t not in seen:
            out.append(t); seen.add(t)
    return out

# ------------------------ Graph utilities ------------------------

def to_digraph(R: List[Tuple2]) -> nx.DiGraph:
    """Convert relation list to a directed graph."""
    G = nx.DiGraph()
    for a, b in R:
        G.add_node(str(a))
        G.add_node(str(b))
        G.add_edge(str(a), str(b))
    return G

def hasse_edges_for_poset(R: List[Tuple2], U: List[Any]) -> List[Tuple2]:
    """
    Compute Hasse diagram edges (cover relations) for a partial order.
    We remove reflexive and transitive edges using transitive closure.
    """
    U = [str(u) for u in U]
    idx = {u: i for i, u in enumerate(U)}
    n = len(U)
    reach = np.zeros((n, n), dtype=int)
    for a, b in R:
        ai, bi = idx[str(a)], idx[str(b)]
        reach[ai, bi] = 1
    # Transitive closure
    for k in range(n):
        for i in range(n):
            if reach[i, k] == 1:
                reach[i] = np.maximum(reach[i], reach[k])
    # Hasse edges: a<b and no c with a<c<b
    edges: List[Tuple2] = []
    for i, a in enumerate(U):
        for j, b in enumerate(U):
            if a == b:
                continue
            if reach[i, j] == 1:
                covered = False
                for k, c in enumerate(U):
                    if c == a or c == b:
                        continue
                    if reach[i, k] == 1 and reach[k, j] == 1:
                        covered = True; break
                if not covered:
                    edges.append((a, b))
    return edges

# ------------------------ Generators / presets ------------------------

def gen_less_than(n: int) -> Tuple[List[Tuple2], List[str]]:
    """Generate R = {(i,j)|1<=i<j<=n} on universe {1..n} (as strings)."""
    U = [str(i) for i in range(1, n + 1)]
    R: List[Tuple2] = []
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            R.append((str(i), str(j)))
    return R, U

def gen_divides(n: int) -> Tuple[List[Tuple2], List[str]]:
    """Generate divisibility partial order on {1..n}: i|j."""
    U = [str(i) for i in range(1, n + 1)]
    R: List[Tuple2] = []
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            if j % i == 0:
                R.append((str(i), str(j)))
    return R, U

def preset_examples(name: str) -> Tuple[List[Tuple2], List[str]]:
    """Return (R,U) for common presets."""
    name = (name or "").lower()
    if name == "equivalence (mod 2) on {0,1,2,3}":
        U = ["0", "1", "2", "3"]
        R = []
        for a in U:
            for b in U:
                if (int(a) % 2) == (int(b) % 2):
                    R.append((a, b))
        return R, U
    if name == "partial order (divides) on {1..6}":
        return gen_divides(6)
    if name == "strict order (<) on {1..5}":
        return gen_less_than(5)
    if name == "custom small example":
        R = [("a", "a"), ("b", "b"), ("a", "b"), ("b", "c")]
        U = normalize_universe_from_relation(R)
        return R, U
    return [], []
