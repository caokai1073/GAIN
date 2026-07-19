"""Real MechanismEvidenceStore backed by Reactome / STRING / DoRothEA(CollecTRI).

Copied from src/mechanism_store.py with _pw_index inlined (no cross-package dependency).
"""
from __future__ import annotations
import gzip
import io
import zipfile
from collections import defaultdict, deque
from pathlib import Path
import numpy as np


def _open_text(path):
    path = str(path)
    if path.endswith(".gz"):
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def _norm(sym: str) -> str:
    return sym.strip().upper()


def _pw_index(pw, n: int) -> int:
    """Deterministic bucket for a pathway id (crc32, process-stable)."""
    try:
        return int(pw) % n
    except (ValueError, TypeError):
        import zlib
        return zlib.crc32(str(pw).encode()) % n


class MechanismEvidenceStore:
    def __init__(self, gene_pathways: dict[str, set], ppi: dict[str, dict],
                 grn: dict[str, set], pathway_index: dict[str, int],
                 embeddings: dict[str, np.ndarray] | None = None,
                 embed_dim: int = 2048):
        self._gp = gene_pathways
        self._ppi = ppi
        self._grn = grn
        self._pw_index = pathway_index
        self._emb = embeddings or {}
        self.n_pathways = embed_dim

    def pathways(self, gene) -> set:
        return self._gp.get(_norm(gene), set())

    def ppi_neighbors(self, gene) -> dict:
        return self._ppi.get(_norm(gene), {})

    def ppi_distance(self, g1, g2, max_hops: int = 3) -> float:
        g1, g2 = _norm(g1), _norm(g2)
        if g1 == g2:
            return 1.0
        seen = {g1}
        frontier = deque([(g1, 0)])
        while frontier:
            node, d = frontier.popleft()
            if d >= max_hops:
                continue
            for nb in self._ppi.get(node, {}):
                if nb == g2:
                    return 1.0 / (1.0 + d + 1)
                if nb not in seen:
                    seen.add(nb)
                    frontier.append((nb, d + 1))
        return 0.0

    def grn_targets(self, tf) -> set:
        return self._grn.get(_norm(tf), set())

    def shares_grn(self, g1, g2) -> bool:
        g1, g2 = _norm(g1), _norm(g2)
        return (g2 in self._grn.get(g1, set())) or (g1 in self._grn.get(g2, set()))

    def gene_embedding(self, gene):
        gene = _norm(gene)
        if gene in self._emb:
            return self._emb[gene]
        pw = self._gp.get(gene)
        if not pw:
            return None
        v = np.zeros(self.n_pathways, dtype=np.float32)
        for p in pw:
            v[_pw_index(p, self.n_pathways)] = 1.0
        return v

    @classmethod
    def from_files(cls, reactome_gmt: str | None = None, string_links: str | None = None,
                   string_info: str | None = None, grn_tsv: str | None = None,
                   go_gaf: str | None = None, restrict_to: set[str] | None = None,
                   string_score_min: int = 700, embedding_npz: str | None = None,
                   min_set_size: int = 5, max_set_size: int = 500, embed_dim: int = 2048):
        restrict = {_norm(g) for g in restrict_to} if restrict_to else None

        gene_pathways: dict[str, set] = defaultdict(set)
        pathway_set: set[str] = set()

        sources = []
        if reactome_gmt:
            sources.append(_parse_gmt(reactome_gmt))
        if go_gaf:
            sources.append(_parse_gaf(go_gaf))
        for src in sources:
            for pwid, genes in src:
                if not (min_set_size <= len(genes) <= max_set_size):
                    continue
                pathway_set.add(pwid)
                for g in genes:
                    g = _norm(g)
                    if restrict is None or g in restrict:
                        gene_pathways[g].add(pwid)

        ppi: dict[str, dict] = defaultdict(dict)
        if string_links and string_info:
            ensp2sym = _parse_string_info(string_info)
            ppi = _parse_string_links(string_links, ensp2sym, restrict, string_score_min)

        grn: dict[str, set] = defaultdict(set)
        if grn_tsv:
            grn = _parse_grn_tsv(grn_tsv, restrict)

        pathway_index = {p: i for i, p in enumerate(sorted(pathway_set))}

        embeddings = None
        if embedding_npz:
            npz = np.load(embedding_npz, allow_pickle=True)
            embeddings = {_norm(k): npz[k] for k in npz.files}

        return cls(dict(gene_pathways), dict(ppi), dict(grn), pathway_index,
                   embeddings=embeddings, embed_dim=embed_dim)


def _parse_gmt(path: str):
    if str(path).endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith(".gmt"))
            with z.open(name) as fh:
                for line in io.TextIOWrapper(fh, encoding="utf-8"):
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 3:
                        yield parts[0], parts[2:]
        return
    with _open_text(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                yield parts[0], parts[2:]


def _parse_gaf(path: str):
    term2genes: dict[str, set] = defaultdict(set)
    with _open_text(path) as fh:
        for line in fh:
            if line.startswith("!"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 9:
                continue
            qualifier, sym, go = cols[3], cols[2], cols[4]
            if "NOT" in qualifier or not sym or not go.startswith("GO:"):
                continue
            term2genes[go].add(_norm(sym))
    for go, genes in term2genes.items():
        yield go, sorted(genes)


def _parse_string_info(path: str) -> dict[str, str]:
    mp = {}
    with _open_text(path) as fh:
        fh.readline()
        for line in fh:
            cols = line.rstrip("\n").split("\t")
            if len(cols) >= 2:
                mp[cols[0]] = _norm(cols[1])
    return mp


def _parse_string_links(path: str, ensp2sym: dict, restrict: set | None,
                        score_min: int) -> dict[str, dict]:
    ppi: dict[str, dict] = defaultdict(dict)
    with _open_text(path) as fh:
        fh.readline()
        for line in fh:
            p1, p2, score = line.split()
            s = int(score)
            if s < score_min:
                continue
            g1, g2 = ensp2sym.get(p1), ensp2sym.get(p2)
            if not g1 or not g2 or g1 == g2:
                continue
            if restrict is not None and (g1 not in restrict and g2 not in restrict):
                continue
            w = s / 1000.0
            ppi[g1][g2] = max(ppi[g1].get(g2, 0.0), w)
            ppi[g2][g1] = max(ppi[g2].get(g1, 0.0), w)
    return ppi


def _parse_grn_tsv(path: str, restrict: set | None) -> dict[str, set]:
    grn: dict[str, set] = defaultdict(set)
    with _open_text(path) as fh:
        first = fh.readline()
        sep = "\t" if "\t" in first else ","
        cols = [c.strip().lower() for c in first.rstrip("\n").split(sep)]
        try:
            si = next(i for i, c in enumerate(cols) if c in ("source", "tf", "regulator"))
            ti = next(i for i, c in enumerate(cols) if c in ("target", "gene"))
        except StopIteration:
            raise ValueError(f"GRN file {path}: need source/target columns, got {cols}")
        for line in fh:
            parts = line.rstrip("\n").split(sep)
            if len(parts) <= max(si, ti):
                continue
            tf, tgt = _norm(parts[si]), _norm(parts[ti])
            if restrict is not None and (tf not in restrict and tgt not in restrict):
                continue
            grn[tf].add(tgt)
    return dict(grn)
