from types import SimpleNamespace
from fractions import Fraction

import pytest

from lifton.liftoff import locus_conflicts as conflicts


def test_reported_minimum_tolerance_preserves_cutoff_for_offline_replay():
    exact = Fraction(1, 200)
    assert conflicts._minimum_tolerance_pp(exact) == "0.500000000"
    assert conflicts._minimum_tolerance_pp(exact + Fraction(1, 10**12)) == "0.500000001"


def ev(spans, *, mismatches=(), indels=(), transcripts=None):
    return SimpleNamespace(aligned=spans, mismatches=mismatches, indels=indels,
                           transcripts={"tx": spans} if transcripts is None else transcripts)


def feature(name, chrom, start, end, strand="+", evidence=None):
    return SimpleNamespace(id=name, seqid=chrom, start=start, end=end, strand=strand, exon_evidence=evidence,
                           attributes={"copy_num_ID": [name + "_0"], "sequence_ID": ["1.0"]})


def assess(first, other):
    a = feature("long", "T", 1, 1600, evidence=first)
    b = feature("short", "T", 1, 1500, evidence=other)
    n = conflicts.Neighborhood([("long", a), ("short", b)], [a, b], {"long", "short"})
    return conflicts.assess(a, b, n, "short_0")


@pytest.mark.parametrize("n_x,reason", [(2, "extension_without_neighbors"), (3, "lower_shared_identity")])
def test_identity_on_439_shared_bases(n_x, reason):
    row = assess(ev(((1, 600),), mismatches=tuple(range(1, n_x + 1))), ev(((1, 439),)))
    assert row["shared_bp"] == 439
    assert row["shared_matches_a"] == 439 - n_x
    assert row["extra_a_bp"] == 161
    assert row["reason"] == reason
    assert row["extension_candidate"] == "long_0"
    assert float(row["min_tolerance_pp"]) == pytest.approx(100 * n_x / 439)


@pytest.mark.parametrize("aligned,common,reason", [
    (300, 199, "insufficient_shared"),
    (300, 200, "insufficient_shared"),
    (280, 200, "insufficient_shared"),
    (250, 200, "extension_without_neighbors"),
])
def test_shared_must_cover_80_percent_of_smaller_model(aligned, common, reason):
    # A and B both have aligned bases outside the intersection.
    row = assess(ev(((1, 400),)), ev(((1, common), (701, 700 + aligned - common))))
    assert (row["shared_bp"], row["reason"]) == (common, reason)


@pytest.mark.parametrize("n_x,reason", [(10, "extension_without_neighbors"), (11, "no_supported_extension")])
def test_extension_identity_must_reach_95_percent(n_x, reason):
    first = ev(((1, 500),), mismatches=tuple(range(301, 301 + n_x)))
    row = assess(first, ev(((1, 300),)))
    assert row["reason"] == reason


def test_gain_uses_net_additional_identical_positions():
    # A has 150 extra matches, B has 51; the 99-bp net gain falls below 100.
    row = assess(ev(((1, 450),)), ev(((1, 300), (501, 551))))
    assert (row["extra_matches_a"], row["extra_matches_b"]) == (150, 51)
    assert row["reason"] == "no_supported_extension"


def test_isoform_must_independently_explain_shared_bases_and_extension():
    row = assess(ev(((1, 900),), transcripts={"core": ((1, 300),), "private": ((301, 900),)}),
                 ev(((1, 300),)))
    assert row["reason"] == "incoherent_isoform"
    assert row["recommended_winner"] == "."


def test_missing_explicit_exon_abstains():
    assert assess(None, ev(((1, 300),)))["reason"] == "missing_evidence"


def test_intron_and_indel_are_not_credit_for_extra_aligned_bases():
    intron = assess(ev(((1, 200), (1501, 1600))), ev(((1, 200), (1501, 1600))))
    assert (intron["shared_bp"], intron["extra_a_bp"], intron["reason"]) == (300, 0, "no_supported_extension")
    # B's query is exon-contiguous across a 100-target-base insertion; A traverses it.
    indel = assess(ev(((1, 400),)), ev(((1, 200), (301, 400)), indels=((200, 301, 100),)))
    assert (indel["shared_bp"], indel["shared_identity_b"], indel["extra_a_bp"]) == (300, "0.750000", 0)
    assert indel["recommended_winner"] == "."


def test_large_exonic_indel_blocks_an_otherwise_supported_extension():
    row = assess(ev(((1, 450), (481, 1100)), indels=((450, 481, 30),)), ev(((1, 300),)))
    assert row["reason"] == "major_exonic_indel"


def test_flanking_anchors_can_support_an_inversion_but_not_unmapped_or_nonunique_anchors():
    ref = feature("long", "ref", 301, 700)
    left = feature("L", "ref", 1, 200)
    right = feature("R", "ref", 801, 900)
    ref_order = [(f.id, f) for f in (left, ref, right)]
    long = feature("long", "T", 1201, 1600, "-")
    left_hit = feature("L", "T", 1701, 1900, "-")
    right_hit = feature("R", "T", 101, 200, "-")
    assert conflicts.Neighborhood(ref_order, [long, left_hit, right_hit], {"long"}).describe(long) == (
        2, "L=supports", "R=supports")
    misplaced = feature("R", "other", 101, 200, "-")
    assert conflicts.Neighborhood(ref_order, [long, misplaced], {"long"}).describe(long) == (
        0, "L=unmapped", "R=elsewhere")
    assert conflicts.Neighborhood(ref_order, [long, left_hit, left_hit, right_hit], {"long"}).describe(long) == (
        1, "L=nonunique", "R=supports")


def test_displaced_or_strand_inconsistent_target_neighbor_cannot_confirm_orthology():
    ref = feature("long", "ref", 301, 700)
    left = feature("L", "ref", 1, 200)
    right = feature("R", "ref", 801, 900)
    foreign = feature("X", "ref2", 1, 70)
    ref_order = [(f.id, f) for f in (left, ref, right, foreign)]
    long = feature("long", "T", 3001, 3500)
    left_hit = feature("L", "T", 1, 200)
    right_hit = feature("R", "T", 3901, 4000, "-")
    x = feature("X", "T", 1001, 1070)
    n = conflicts.Neighborhood(ref_order, [long, left_hit, right_hit, x], {"long"})
    assert n.describe(long) == (0, "L=intervening_gene", "R=wrong_orientation")


def test_neighbor_inside_disputed_span_does_not_count_for_the_smaller_gene():
    ref = feature("short", "ref", 301, 800)
    left = feature("L", "ref", 1, 200)
    short = feature("short", "T", 3001, 3500)
    long = feature("long", "T", 2701, 3500)
    left_hit = feature("L", "T", 2850, 2900)
    n = conflicts.Neighborhood([(f.id, f) for f in (left, ref)], [short, long, left_hit], {"short", "long"})
    assert n.describe(short, long) == (0, "L=out_of_order", "absent")


def test_multi_gene_conflict_keeps_legacy_and_reports_each_unordered_pair_once(tmp_path):
    import csv

    from lifton.liftoff import fix_overlapping_features, liftoff_utils

    candidates = [feature(name, "T", 1, 600 - i * 100, evidence=ev(((1, 600 - i * 100),)))
                  for i, name in enumerate(("a", "b", "c"))]
    refs = {f.id: feature(f.id, "ref_" + f.id, 1, f.end) for f in candidates}
    for i, f in enumerate(candidates):
        f.score = 0.01 * i
    ref_order = liftoff_utils.find_parent_order(list(refs.values()))
    placed = {f.attributes["copy_num_ID"][0]: [f] for f in candidates}
    path = tmp_path / "report.tsv"
    conflicts.initialize_report(path)
    expected, _ = fix_overlapping_features.check_homologues(placed, placed, refs, ref_order, 0.1)
    actual, _ = fix_overlapping_features.check_homologues(
        placed, placed, refs, ref_order, 0.1, SimpleNamespace(overlap_resolution="exonic", locus_conflict_report=path))
    assert expected == actual == {"b_0", "c_0"}
    with path.open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert [(r["candidate_a"], r["candidate_b"]) for r in rows] == [("a_0", "b_0"), ("a_0", "c_0"), ("b_0", "c_0")]
    assert {r["reason"] for r in rows} == {"multiple_claimants"}
    assert all(r["winner"] == r["legacy_winner"] for r in rows)


def test_partial_remap_does_not_reclassify_two_members_of_a_larger_conflict(tmp_path):
    import csv

    from lifton.liftoff import fix_overlapping_features, liftoff_utils

    a = feature("a", "T", 1, 400, evidence=ev(((1, 400),)))
    b = feature("b", "T", 101, 700, evidence=ev(((101, 700),)))
    c = feature("c", "T", 501, 900, evidence=ev(((501, 900),)))
    refs = {f.id: feature(f.id, "ref_" + f.id, 1, f.end - f.start + 1) for f in (a, b, c)}
    for f in (a, b, c):
        f.score = 0
    placed = {f.id + "_0": [f] for f in (a, b, c)}
    path = tmp_path / "report.tsv"
    conflicts.initialize_report(path)
    fix_overlapping_features.check_homologues(
        placed, {"a_0": [a]}, refs, liftoff_utils.find_parent_order(list(refs.values())), 0.1,
        SimpleNamespace(overlap_resolution="exonic", locus_conflict_report=path), round_number=1)
    with path.open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert [(r["candidate_a"], r["candidate_b"], r["reason"], r["round"]) for r in rows] == [
        ("a_0", "b_0", "multiple_claimants", "1")]

def test_ambiguous_mapping_cannot_anchor_a_conflict_but_the_candidate_is_still_evaluated():
    ref = feature("long", "ref", 301, 700)
    left = feature("L", "ref", 1, 200)
    right = feature("R", "ref", 801, 900)
    ref_order = [(f.id, f) for f in (left, ref, right)]
    long = feature("long", "T", 301, 700)
    long.ambiguous_dna_anchor = True
    left_hit = feature("L", "T", 1, 200)
    right_hit = feature("R", "T", 801, 900)
    left_hit.ambiguous_dna_anchor = True
    n = conflicts.Neighborhood(ref_order, [long, left_hit, right_hit], {"long"})
    assert n.describe(long) == (1, "L=ambiguous_alignment", "R=supports")
    left_hit.ambiguous_dna_anchor = False
    assert n.describe(long) == (2, "L=supports", "R=supports")
