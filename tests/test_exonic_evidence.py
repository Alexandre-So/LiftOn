"""Exon conflict evidence uses the selected DNA chain and explicit reference exons."""
from types import SimpleNamespace

import numpy as np
import pytest
from interlap import InterLap

from lifton.liftoff import align_features, lift_features, liftoff_utils
from lifton.liftoff.aligned_seg import aligned_seg
from lifton.liftoff.exonic_evidence import collect_exon_evidence
from lifton.liftoff.feature_hierarchy import feature_hierarchy
from lifton.liftoff.native_align import parse_alignment_from_hits
from lifton.liftoff.new_feature import new_feature
from lifton.native_bindings import MinimapHit


def feature(key, kind, start, end, *parents, seqid="R"):
    return new_feature(key, kind, seqid, "test", "+", start, end, ".",
                       {"ID": [key], "Parent": list(parents)})


def block(q_start, q_end, t_start, mismatches=(), reverse=False, aln_id=1, gene="g"):
    return aligned_seg(aln_id, gene + "_0", "T", q_start, q_end, t_start, t_start + q_end - q_start,
                       reverse, np.array(mismatches, dtype=int))


def hierarchy(parent, transcripts, leaves):
    return feature_hierarchy({parent.id: parent}, {f.id: f for f in transcripts}, {parent.id: leaves})


def test_common_exon_cds_isoforms_and_large_intron_count_each_paired_base_once():
    gene = feature("g", "gene", 101, 1100)
    t1, t2 = [feature(tx, "mRNA", 101, 1100, "g") for tx in ("t1", "t2")]
    shared = feature("shared", "exon", 101, 150, "t1", "t2")
    second = feature("e2", "exon", 1001, 1100, "t2")
    cds = feature("cds", "CDS", 101, 150, "t1")
    h = hierarchy(gene, [t1, t2], [shared, second, cds])
    path = [block(0, 49, 400, [0, 49]), block(900, 999, 3400, [950])]
    e = collect_exon_evidence(path, h, gene)
    assert e.aligned == ((401, 450), (3401, 3500))
    assert e.mismatches == (401, 450, 3451)
    assert e.indels == ()
    assert e.transcripts == {"t1": ((401, 450),), "t2": e.aligned}


def test_reverse_lift_clips_unaligned_and_intronic_bases_and_finds_nonleaf_exon():
    gene = feature("g", "gene", 101, 400)
    tx = feature("t", "mRNA", 101, 400, "g")
    e1, e2 = feature("e1", "exon", 131, 180, "t"), feature("e2", "exon", 351, 365, "t")
    cds = feature("c", "CDS", 148, 170, "e1")
    h = hierarchy(gene, [tx, e1], [e2, cds])
    # Reverse query coordinates 35..49 and 220..269, path ends at 245.
    e = collect_exon_evidence([block(32, 245, 500, [34, 35, 48, 50, 245, 248], True)], h, gene)
    assert e.aligned == ((504, 518), (689, 714))
    assert e.mismatches == (504, 517, 714)
    assert e.transcripts == {"t": e.aligned}


def test_only_gaps_internal_to_one_exon_contribute_indels():
    gene = feature("g", "gene", 1, 100)
    tx = feature("t", "mRNA", 1, 100, "g")
    h = hierarchy(gene, [tx], [feature("e", "exon", 1, 60, "t"), feature("f", "exon", 81, 100, "t")])
    # A 10-base insertion in the target, then 8 deleted query bases; final gap lies in an intron.
    path = [block(0, 19, 100), block(20, 39, 130), block(48, 59, 150), block(80, 99, 900)]
    e = collect_exon_evidence(path, h, gene)
    assert e.aligned == ((101, 120), (131, 162), (901, 920))
    assert e.indels == ((120, 131, 10), (150, 151, 8))
    path[1].aln_id = 2
    assert collect_exon_evidence(path, h, gene) is None


@pytest.mark.parametrize("unsupported", [0, 3])  # M cannot separate substitutions; N is not parsed by the DNA engine.
def test_unsupported_cigar_abstains_even_when_known_paired_blocks_survive(unsupported):
    gene = feature("g", "gene", 1, 100)
    tx = feature("t", "mRNA", 1, 100, "g")
    h = hierarchy(gene, [tx], [feature("e", "exon", 1, 100, "t")])
    read = SimpleNamespace(cigar=[(7, 10), (1, 2), (unsupported, 5), (7, 20)], is_reverse=False,
                           query_alignment_start=0, query_alignment_end=37 if unsupported == 0 else 32, query_name="g_0",
                           reference_name="T", reference_start=100)
    path = align_features.get_aligned_blocks(read, 1, h, "chrm_by_chrm")
    assert path
    assert collect_exon_evidence(path, h, gene) is None


@pytest.mark.parametrize("threads", [1, 2])
def test_lifted_parent_transports_evidence_across_reference_chromosomes(threads):
    parents, transcripts, children, alns = {}, {}, {}, {}
    for key, start in (("a", 100), ("b", 200), ("c", 300)):
        parents[key] = feature(key, "gene", 1, 50, seqid=key)
        tx = key + ".t"
        transcripts[tx] = feature(tx, "mRNA", 1, 50, key, seqid=key)
        typ = "CDS" if key == "c" else "exon"
        children[key] = [feature(key + ".child", typ, 1, 50, tx, seqid=key)]
        alns[key + "_0"] = [block(0, 49, start, [10], gene=key)]
    h = feature_hierarchy(parents, transcripts, children)
    args = SimpleNamespace(threads=threads, overlap_resolution="report", mismatch=2, gap_open=2,
                           gap_extend=1, d=2, _inferred_exon_genes={"b"})
    db = SimpleNamespace(featuretypes=lambda: ["gene", "mRNA", "exon", "CDS"])
    lifted = {}
    lift_features.lift_all_features(alns, 0.5, db, h, [], lifted, 0.5, None, args,
                                    liftoff_utils.find_parent_order(list(parents.values())))
    e = lifted["a_0"][0].exon_evidence
    assert e.aligned == ((101, 150),)
    assert e.mismatches == (111,)
    assert e.transcripts == {"a.t": e.aligned}
    assert getattr(lifted["b_0"][0], "exon_evidence", None) is None
    assert lifted["c_0"][0].exon_evidence is None
    assert "exon_evidence" not in lifted["a_0"][0].attributes

    # The remap now has to skip an occupied first hit and keep only evidence for the second.
    occupied = lifted["a_0"][0]
    intervals = InterLap([(occupied.start - 1, occupied.end - 1, ["a_0", occupied])])
    args._inferred_exon_genes.clear()
    candidates = {"b_0": [block(0, 49, 100, gene="b"), block(0, 49, 900, [3, 4], aln_id=2, gene="b")]}
    lift_features.lift_all_features(candidates, 0.5, db, h, [], lifted, 0.5, intervals, args,
                                    liftoff_utils.find_parent_order(list(parents.values())))
    remapped = lifted["b_0"][0].exon_evidence
    assert remapped.aligned == ((901, 950),)
    assert remapped.mismatches == (904, 905)


@pytest.mark.parametrize("backend", ["sam", "mappy"])
@pytest.mark.parametrize("chosen_secondary,secondary_mapq,kind,expected_ambiguous", [
    (False, 0, "exon", False),
    (True, 0, "exon", True),
    (True, 255, "CDS", True),
    (True, 1, "CDS", False),
])
def test_only_chosen_mapq_marks_anchor_even_without_exons(
        tmp_path, backend, chosen_secondary, secondary_mapq, kind, expected_ambiguous):
    gene = feature("g", "gene", 1, 50)
    h = hierarchy(gene, [feature("t", "mRNA", 1, 50, "g")], [feature("child", kind, 1, 50, "t")])
    cigars = ("20=1X29=", "50=") if chosen_secondary else ("50=", "20=1X29=")
    alignments = [("A", 60, cigars[0]), ("B", secondary_mapq, cigars[1])]
    if backend == "sam":
        sam = tmp_path / "hits.sam"
        sam.write_text("@SQ\tSN:A\tLN:100\n@SQ\tSN:B\tLN:100\n" + "".join(
            f"g\t{256 * i}\t{seq}\t1\t{mapq}\t{cg}\t*\t0\t0\t{'A' * 50}\t*\n"
            for i, (seq, mapq, cg) in enumerate(alignments)))
        blocks = align_features.parse_alignment(str(sam), h, [], "chrm_by_chrm")
    else:
        hits = [MinimapHit("g", seq, 0, 50, 0, 50, 1, mapq, int("X" in cg), cg, i == 0)
                for i, (seq, mapq, cg) in enumerate(alignments)]
        blocks = parse_alignment_from_hits({"g": hits}, h, [], "chrm_by_chrm")
    lifted = {}
    db = SimpleNamespace(featuretypes=lambda: ["gene", "mRNA", kind])
    args = SimpleNamespace(threads=1, overlap_resolution="report", mismatch=2, gap_open=2, gap_extend=1, d=2)
    lift_features.lift_all_features(blocks, 0.5, db, h, [], lifted, 0.5, None, args, liftoff_utils.find_parent_order([gene]))
    target = lifted["g_0"][0]
    assert target.seqid == ("B" if chosen_secondary else "A")
    assert target.ambiguous_dna_anchor is expected_ambiguous
    assert "ambiguous_dna_anchor" not in target.attributes
    assert (target.exon_evidence is not None) == (kind == "exon")
