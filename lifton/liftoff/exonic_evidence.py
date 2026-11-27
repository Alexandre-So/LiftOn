"""Exonic support on the selected DNA chain, in inclusive target GFF coordinates."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from itertools import chain

from lifton.gff3_validator import is_transcript_type
from lifton.liftoff.liftoff_utils import get_relative_child_coord


@dataclass(slots=True)
class ExonEvidence:
    """Each indel gives its two aligned flanks and the number of unpaired bases."""
    aligned: tuple[tuple[int, int], ...]
    mismatches: tuple[int, ...]
    indels: tuple[tuple[int, int, int], ...]
    transcripts: dict[str, tuple[tuple[int, int], ...]]


def _owners(exon, hierarchy):
    """Walk every Parent branch, including shared exons and transcript-shaped roots."""
    pending = [(key, None) for key in exon.attributes.get("Parent", ())]
    seen = set()
    while pending:
        key, transcript = pending.pop()
        if (key, transcript) in seen:
            continue
        seen.add((key, transcript))
        feature = hierarchy.parents.get(key) or hierarchy.intermediates.get(key)
        if feature is None:
            continue
        if transcript is None and is_transcript_type(feature.featuretype):
            transcript = key
        if key in hierarchy.parents:
            yield key, transcript
        else:
            pending.extend((pid, transcript) for pid in feature.attributes.get("Parent", ()))


def index_intermediate_exons(hierarchy):
    """Most exons are leaves, but an exon bearing CDS children is an intermediate."""
    if hasattr(hierarchy, "_intermediate_exons"):
        return hierarchy._intermediate_exons
    indexed = defaultdict(list)
    for feature in hierarchy.intermediates.values():
        if feature.featuretype == "exon":
            for gene in {gene for gene, _ in _owners(feature, hierarchy)}:
                indexed[gene].append(feature)
    hierarchy._intermediate_exons = indexed
    return indexed


def _union(spans):
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return tuple(merged)


def collect_exon_evidence(path, hierarchy, parent):
    """Intersect explicit reference exons with the trimmed, coordinate-sorted path."""
    if not path or any(getattr(node, "unknown_exon_support", False) for node in path):
        return None
    reverse = path[0].is_reverse
    exons = defaultdict(set)
    extra = index_intermediate_exons(hierarchy).get(parent.id, ())
    for exon in chain(hierarchy.children[parent.id], extra):
        if exon.featuretype != "exon" or exon.seqid != parent.seqid:
            continue
        first = get_relative_child_coord(parent, exon.start, reverse)
        last = get_relative_child_coord(parent, exon.end, reverse)
        owners = exons[min(first, last), max(first, last)]
        owners.update(tx for gene, tx in _owners(exon, hierarchy) if gene == parent.id and tx is not None)

    aligned, mismatches, indels = [], set(), set()
    transcripts = defaultdict(list)
    query_ends = [block.query_block_end for block in path]
    for (start, end), owners in exons.items():
        pieces = []
        i = bisect_left(query_ends, start)
        while i < len(path) and path[i].query_block_start <= end:
            block = path[i]
            lo, hi = max(block.query_block_start, start), min(block.query_block_end, end)
            offset = block.reference_block_start + 1 - block.query_block_start
            pieces.append((lo + offset, hi + offset))
            left = bisect_left(block.mismatches, lo)
            right = bisect_right(block.mismatches, hi, lo=left)
            mismatches.update(int(pos) + offset for pos in block.mismatches[left:right])
            if len(pieces) > 1:
                previous = path[i - 1]
                query_gap = block.query_block_start - previous.query_block_end - 1
                target_gap = block.reference_block_start - previous.reference_block_end - 1
                if min(query_gap, target_gap) < 0:
                    return None
                if query_gap or target_gap:
                    # Separate local alignments cannot establish an exon-internal indel.
                    if previous.aln_id != block.aln_id:
                        return None
                    indels.add((previous.reference_block_end + 1, block.reference_block_start + 1,
                                query_gap + target_gap))
            i += 1
        aligned.extend(pieces)
        for owner in owners:
            transcripts[owner].extend(pieces)

    if not aligned:
        return None
    return ExonEvidence(_union(aligned), tuple(sorted(mismatches)), tuple(sorted(indels)),
                        {tx: _union(spans) for tx, spans in transcripts.items() if spans})
