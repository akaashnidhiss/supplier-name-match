"""Candidate grouping.

Clustering does not decide anything. Its only job is to turn an O(n^2)
comparison problem into a set of small groups that are cheap enough to
adjudicate, while keeping recall high enough that true matches are not
separated before the judge ever sees them.

That framing sets the threshold policy: cluster loosely, judge strictly. A
false merge proposed here is caught downstream, because the judge is allowed
to split a cluster into several canonicals. A true match dropped here is
invisible and permanent.

The implementation is single-linkage over a similarity graph, via union-find.
Single linkage is the right bias for this shape of data -- entity aliases form
chains ("acme", "acme corp", "acme corporation") that centroid-based methods
tend to fragment. It is also the method most prone to chaining two distinct
entities together through a bridging name, which is precisely the error the
judge is positioned to undo.
"""

from __future__ import annotations

from dataclasses import dataclass

from .embedding import Vector, cosine


@dataclass
class _DisjointSet:
    parent: dict[str, str]

    def find(self, item: str) -> str:
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        # Path compression keeps repeated lookups near-constant on the wide,
        # shallow trees that alias groups produce.
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[max(left_root, right_root)] = min(left_root, right_root)


@dataclass(frozen=True)
class Cluster:
    """A group of normalized names proposed as one entity."""

    cluster_id: int
    members: tuple[str, ...]

    @property
    def is_singleton(self) -> bool:
        """Singletons never reach the judge.

        A name with no neighbour has nothing to be merged with, so inference
        would spend a call to confirm the name is itself.
        """
        return len(self.members) == 1


def cluster(
    vectors: dict[str, Vector],
    *,
    threshold: float,
    max_members: int,
) -> list[Cluster]:
    """Group normalized names whose similarity meets ``threshold``.

    Args:
        vectors: Normalized name to unit vector. Keys must be unique, which the
            caller guarantees by deduplicating before embedding.
        threshold: Minimum cosine similarity for an edge.
        max_members: Cap on a single group. Oversized groups are split into
            deterministic chunks rather than truncated, because dropping the
            tail of a large cluster silently loses entities -- the members
            still get adjudicated, just in more than one call.

    Returns:
        Clusters ordered by size (descending) then lexically, so that output is
        stable across runs regardless of input ordering.
    """
    names = sorted(vectors)
    disjoint = _DisjointSet({name: name for name in names})

    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            if cosine(vectors[left], vectors[right]) >= threshold:
                disjoint.union(left, right)

    grouped: dict[str, list[str]] = {}
    for name in names:
        grouped.setdefault(disjoint.find(name), []).append(name)

    ordered = sorted(grouped.values(), key=lambda members: (-len(members), members[0]))

    clusters: list[Cluster] = []
    for members in ordered:
        for start in range(0, len(members), max_members):
            chunk = tuple(sorted(members[start : start + max_members]))
            clusters.append(Cluster(cluster_id=len(clusters), members=chunk))
    return clusters
