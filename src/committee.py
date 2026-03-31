"""Committee selection and tier definitions for V(tx), A(tx) with overlap constraint.

Tiers: O (ordinance/validators), J (judiciary), A (arbitration). Committees are
subsets of the tier node sets. Selection is deterministic in (epoch_seed, tx_id, role).
Overlap constraint: |A(tx) \\ V(tx)| >= required_min (arbitration has enough
non-validator members).
"""

from dataclasses import dataclass
from typing import Set, List, Dict, Any
import hashlib
import numpy as np


@dataclass
class CommitteeConfig:
    """Committee sizes and quorum thresholds from config."""
    m_v: int  # validator committee size (for lane O or J)
    m_a: int  # arbitration committee size
    quorum_frac: float  # e.g. 2/3
    overlap_max: int  # max allowed |V ∩ A| (optional; 0 = no cap)
    required_min_non_overlap: int  # min |A \\ V|


def build_tiers(n_nodes: int, tier_sizes: Dict[str, int]) -> Dict[str, Set[int]]:
    """Partition node indices into tiers by size. Tiers are disjoint."""
    # Simple partition: first tier_sizes[O] nodes go to O, next to J, next to A.
    # If sum(tier_sizes) < n_nodes, remaining nodes are "unassigned" or pool.
    sizes = tier_sizes.get("O", n_nodes // 3), tier_sizes.get("J", n_nodes // 3), tier_sizes.get("A", n_nodes // 3)
    if sum(sizes) > n_nodes:
        scale = n_nodes / sum(sizes)
        sizes = (max(1, int(sizes[0] * scale)), max(1, int(sizes[1] * scale)), max(1, int(sizes[2] * scale)))
    o_end = sizes[0]
    j_end = o_end + sizes[1]
    a_end = min(j_end + sizes[2], n_nodes)
    return {
        "O": set(range(0, o_end)),
        "J": set(range(o_end, j_end)),
        "A": set(range(j_end, a_end)),
    }


class CommitteeSelector:
    """Deterministic committee selection from tiers. (epoch_seed, tx_id, role) -> node set."""

    def __init__(self, n_nodes: int, tier_sizes: Dict[str, int], committee_sizes: Dict[str, int]):
        self.n_nodes = n_nodes
        self.tiers = build_tiers(n_nodes, tier_sizes)
        self.committee_sizes = committee_sizes  # O, J, A -> m

    def _rng(self, epoch_seed: int, tx_id: int, role: str) -> np.random.Generator:
        h = hashlib.sha256(f"{epoch_seed}:{tx_id}:{role}".encode()).hexdigest()
        seed = int(h[:16], 16) % (2**32)
        return np.random.default_rng(seed)

    def select(self, epoch_seed: int, tx_id: int, role: str) -> Set[int]:
        """Return set of node indices for the committee of given role (O, J, or A)."""
        pool = self.tiers.get(role, set(range(self.n_nodes)))
        m = self.committee_sizes.get(role, 21)
        pool_list = sorted(pool)
        if len(pool_list) < m:
            # If tier smaller than committee size, allow repetition (or use full node set)
            pool_list = list(range(self.n_nodes))
        rng = self._rng(epoch_seed, tx_id, role)
        chosen = rng.choice(len(pool_list), size=min(m, len(pool_list)), replace=False)
        return set(pool_list[i] for i in chosen)

    def overlap_stats(self, epoch_seed: int, tx_id: int) -> Dict[str, Any]:
        """Compute V(tx) and A(tx) and overlap for a tx (validator lane = O, arb = A)."""
        v_set = self.select(epoch_seed, tx_id, "O")  # validator committee for lane O
        a_set = self.select(epoch_seed, tx_id, "A")
        overlap = len(v_set & a_set)
        non_overlap_a = len(a_set - v_set)
        return {
            "|V|": len(v_set),
            "|A|": len(a_set),
            "|V∩A|": overlap,
            "|A\\V|": non_overlap_a,
        }


def check_overlap_constraint(
    v_set: Set[int], a_set: Set[int], required_min_non_overlap: int
) -> bool:
    """Return True if |A \\ V| >= required_min_non_overlap."""
    return len(a_set - v_set) >= required_min_non_overlap


def committee_composition_summary(
    selector: CommitteeSelector,
    epoch_seed: int,
    tx_ids: List[int],
) -> Dict[str, Any]:
    """Summarise committee composition over a list of tx ids (for results.json)."""
    overlaps = []
    non_overlaps = []
    for tx_id in tx_ids[:500]:  # cap for large runs
        st = selector.overlap_stats(epoch_seed, tx_id)
        overlaps.append(st["|V∩A|"])
        non_overlaps.append(st["|A\\V|"])
    return {
        "overlap_mean": float(np.mean(overlaps)) if overlaps else 0,
        "overlap_max": int(max(overlaps)) if overlaps else 0,
        "non_overlap_mean": float(np.mean(non_overlaps)) if non_overlaps else 0,
    }
