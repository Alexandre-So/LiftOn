"""Diagnostic evidence for different reference genes competing for one target locus."""

import csv
from bisect import bisect_left, bisect_right
from collections import defaultdict
from fractions import Fraction


SHARED_DEFICIT_BASIS_POINTS = 50
SIDES = ("a", "b")
SIDE_FIELDS = (
    "candidate", "reference", "start", "end", "global_identity", "aligned", "shared_matches",
    "shared_identity", "extra", "extra_matches", "extra_identity", "max_exonic_indel",
    "neighbors", "left_anchor", "right_anchor",
)
FIELDS = (
    "pass", "round", "seqid", "strand",
    *(f"{field}_{side}" + ("_bp" if field in ("aligned", "extra") else "")
      for field in SIDE_FIELDS for side in SIDES),
    "shared_bp", "extension_candidate", "min_tolerance_pp", "isoform",
    "legacy_winner", "recommended_winner", "winner", "reason",
)


def initialize_report(path):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, delimiter="\t", lineterminator="\n").writerow(FIELDS)


def append_report(path, rows):
    if path and rows:
        with open(path, "a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter="\t", lineterminator="\n", restval=".")
            writer.writerows(sorted(rows, key=lambda r: (r["seqid"], r["start_a"], r["candidate_a"], r["candidate_b"])))


def _intersection(left, right):
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        if max(a, c) <= min(b, d):
            result.append((max(a, c), min(b, d)))
        if b <= d:
            i += 1
        if d <= b:
            j += 1
    return result


def _subtract(intervals, excluded):
    result = []
    j = 0
    for start, end in intervals:
        while j < len(excluded) and excluded[j][1] < start:
            j += 1
        i = j
        while i < len(excluded) and excluded[i][0] <= end:
            a, b = excluded[i]
            if start < a:
                result.append((start, a - 1))
            start = max(start, b + 1)
            i += 1
        if start <= end:
            result.append((start, end))
    return result


def _length(intervals):
    return sum(b - a + 1 for a, b in intervals)


def _quality(intervals, evidence):
    """Matches / (aligned positions + internal indel bases), on just this region."""
    aligned = _length(intervals)
    mismatches = sum(bisect_right(evidence.mismatches, end) - bisect_left(evidence.mismatches, start)
                     for start, end in intervals)
    indels = 0
    if intervals and evidence.indels:
        starts = [start for start, _ in intervals]

        def contains(pos):
            i = bisect_right(starts, pos) - 1
            return i >= 0 and pos <= intervals[i][1]

        indels = sum(size for left, right, size in evidence.indels if contains(left) and contains(right))
    matches = aligned - mismatches
    return matches, Fraction(matches, aligned + indels) if aligned else Fraction(0)


def _shared_enough(shared_bp, smaller):
    return shared_bp >= 200 and 5 * shared_bp >= 4 * smaller


def _identity(value):
    return f"{float(value):.6f}"


def _minimum_tolerance_pp(deficit):
    # Round upward so a TSV replay cannot accept a deficit just above its cutoff.
    scale = 10**9
    units, remainder = divmod(deficit.numerator * 100 * scale, deficit.denominator)
    whole, fraction = divmod(units + bool(remainder), scale)
    return f"{whole}.{fraction:09d}"


class Neighborhood:
    """Find independent, non-overlapping reference flanks; retain missing or displaced anchors as such."""

    def __init__(self, ref_order, lifted_features, disputed_ids):
        self.by_start = defaultdict(list)
        self.by_end = defaultdict(list)
        self.refs = dict(ref_order)
        for name, ref in ref_order:
            if name not in disputed_ids:
                self.by_start[ref.seqid].append((ref.start, name))
                self.by_end[ref.seqid].append((ref.end, name))
        self.targets = defaultdict(list)
        for feature in lifted_features:
            self.targets[feature.id].append(feature)
        self.target_start = defaultdict(list)
        self.target_end = defaultdict(list)
        for name, hits in self.targets.items():
            if name not in disputed_ids and len(hits) == 1 and hits[0].attributes["copy_num_ID"][0] == name + "_0":
                target = hits[0]
                self.target_start[target.seqid].append((target.start, name))
                self.target_end[target.seqid].append((target.end, name))
        for table in (self.by_start, self.by_end, self.target_start, self.target_end):
            for entries in table.values():
                entries.sort()

    def describe(self, candidate, opponent=None):
        ref = self.refs[candidate.id]
        left = self.by_end[ref.seqid]
        right = self.by_start[ref.seqid]
        li = bisect_left(left, (ref.start,)) - 1
        # All starts at the last occupied reference position still overlap it.
        ri = bisect_left(right, (ref.end + 1,))
        names = (left[li][1] if li >= 0 else None, right[ri][1] if ri < len(right) else None)
        tied_flanks = (li > 0 and left[li - 1][0] == left[li][0],
                       ri + 1 < len(right) and right[ri + 1][0] == right[ri][0])
        reversed_order = ref.strand != candidate.strand
        start = min(candidate.start, opponent.start) if opponent else candidate.start
        end = max(candidate.end, opponent.end) if opponent else candidate.end
        labels = []
        count = 0
        for i, name in enumerate(names):
            if name is None:
                labels.append("absent")
                continue
            if tied_flanks[i]:
                labels.append("ambiguous_reference")
                continue
            hits = self.targets.get(name, ())
            if not hits:
                status = "unmapped"
            elif len(hits) != 1 or hits[0].attributes["copy_num_ID"][0] != name + "_0":
                status = "nonunique"
            elif getattr(hits[0], "ambiguous_dna_anchor", False):
                status = "ambiguous_alignment"
            elif hits[0].seqid != candidate.seqid:
                status = "elsewhere"
            else:
                before = (i == 0) != reversed_order
                target, ref_anchor = hits[0], self.refs[name]
                strands = (ref.strand, candidate.strand, ref_anchor.strand, target.strand)
                if any(strand not in ("+", "-") for strand in strands):
                    status = "unknown_orientation"
                elif (target.strand != ref_anchor.strand) != reversed_order:
                    status = "wrong_orientation"
                elif (before and target.end >= start) or (not before and target.start <= end):
                    status = "out_of_order"
                else:
                    table = self.target_end[candidate.seqid] if before else self.target_start[candidate.seqid]
                    loc = bisect_left(table, (start,)) - 1 if before else bisect_left(table, (end + 1,))
                    adjacent_loc = loc - 1 if before else loc + 1
                    tied = 0 <= adjacent_loc < len(table) and table[adjacent_loc][0] == table[loc][0]
                    status = "supports" if table[loc][1] == name and not tied else "intervening_gene"
                count += int(status == "supports")
            labels.append(f"{name}={status}")
        return count, *labels


def assess(a, b, neighborhood, legacy_winner, *, ineligible=None):
    """Score a pair in canonical ID order. Only supported_extension may change placement."""
    candidates = [a, b]
    row = {"seqid": a.seqid, "strand": a.strand, "legacy_winner": legacy_winner,
           "winner": legacy_winner, "recommended_winner": ".", "reason": "missing_evidence"}
    evidence = [getattr(f, "exon_evidence", None) for f in candidates]
    for i, (f, side) in enumerate(zip(candidates, SIDES)):
        local = f.attributes
        row[f"candidate_{side}"] = local["copy_num_ID"][0]
        row[f"reference_{side}"] = f.id
        row[f"start_{side}"], row[f"end_{side}"] = f.start, f.end
        score = getattr(f, "score", -1)
        row[f"global_identity_{side}"] = _identity(1 - score) if score >= 0 else local.get("sequence_ID", ["."])[0]
        count, left, right = neighborhood.describe(f, candidates[1 - i])
        row[f"neighbors_{side}"], row[f"left_anchor_{side}"], row[f"right_anchor_{side}"] = count, left, right
    if ineligible:
        row["reason"] = ineligible
    if any(e is None or not e.aligned for e in evidence):
        return row
    shared = _intersection(evidence[0].aligned, evidence[1].aligned)
    common_bp = row["shared_bp"] = _length(shared)
    shared_quality = []
    extras = []
    extra_quality = []
    for i, (e, side) in enumerate(zip(evidence, SIDES)):
        other = evidence[1 - i]
        own = _subtract(e.aligned, shared)
        # A hole in the competing exon from a target insertion is not an extra exon.
        holes = sorted((left + 1, right - 1) for left, right, _ in other.indels if left + 1 < right)
        own = _subtract(own, holes)
        extras.append(own)
        common_matches, common_identity = _quality(shared, e)
        extra_matches, extra_identity = _quality(own, e)
        shared_quality.append(common_identity)
        extra_quality.append((extra_matches, extra_identity))
        row.update({f"aligned_{side}_bp": _length(e.aligned), f"shared_matches_{side}": common_matches,
                    f"shared_identity_{side}": _identity(common_identity) if common_bp else ".",
                    f"extra_{side}_bp": _length(own), f"extra_matches_{side}": extra_matches,
                    f"extra_identity_{side}": _identity(extra_identity) if own else ".",
                    f"max_exonic_indel_{side}": max((gap[2] for gap in e.indels), default=0)})
    if ineligible:
        return row
    smaller = min(row["aligned_a_bp"], row["aligned_b_bp"])
    if not _shared_enough(common_bp, smaller):
        row["reason"] = "insufficient_shared"
        return row
    i = int(extra_quality[1][0] > extra_quality[0][0])
    j = 1 - i
    margin = Fraction(SHARED_DEFICIT_BASIS_POINTS, 10_000)
    if extra_quality[i][0] - extra_quality[j][0] < 100 or extra_quality[i][1] < Fraction(95, 100):
        row["reason"] = "no_supported_extension"
    elif max(row["max_exonic_indel_a"], row["max_exonic_indel_b"]) >= 30:
        row["reason"] = "major_exonic_indel"
    else:
        row["extension_candidate"] = row[f"candidate_{SIDES[i]}"]
        witnesses = []
        for transcript, spans in evidence[i].transcripts.items():
            common = _intersection(spans, shared)
            if not _shared_enough(_length(common), smaller):
                continue
            matches, identity = _quality(_intersection(spans, extras[i]), evidence[i])
            if matches - extra_quality[j][0] >= 100 and identity >= Fraction(95, 100):
                deficit = max(Fraction(0), shared_quality[j] - shared_quality[i],
                              _quality(common, evidence[j])[1] - _quality(common, evidence[i])[1])
                witnesses.append((deficit, transcript))
        if not witnesses:
            row["reason"] = "incoherent_isoform"
            return row
        deficit, row["isoform"] = min(witnesses)
        row["min_tolerance_pp"] = _minimum_tolerance_pp(deficit)
        if deficit > margin:
            row["reason"] = "lower_shared_identity"
            return row
        if row[f"neighbors_{SIDES[j]}"] == 2:
            row["reason"] = "conflicting_neighbors"
        else:
            row["recommended_winner"] = row[f"candidate_{SIDES[i]}"]
            row["reason"] = "supported_extension" if row[f"neighbors_{SIDES[i]}"] == 2 else "extension_without_neighbors"
    return row
