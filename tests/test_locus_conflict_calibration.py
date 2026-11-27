from benchmarks.compare.locus_conflict_calibration import summarize


def test_replay_checks_only_independently_labeled_resolutions():
    base = {"pass": "chrm_by_chrm", "round": "0", "candidate_a": "long_0",
            "candidate_b": "short_0", "legacy_winner": "short_0", "neighbors_a": "2",
            "neighbors_b": "0", "extension_candidate": "long_0", "min_tolerance_pp": "0.455580866"}
    rows = [base, dict(base, expected_winner="long_0"), dict(base, expected_winner="short_0"),
            dict(base, neighbors_b="2"), dict(base, min_tolerance_pp="."),
            dict(base, round="1"), dict(base, candidate_a="long_1")]
    low, middle, high = summarize(rows)
    assert low["pairs"] == 5 and low["resolved"] == 0
    for result in (middle, high):
        assert (result["pairs"], result["resolved"], result["changed"]) == (5, 3, 3)
        assert (result["checked_resolved"], result["discordant"], result["legacy_discordant"]) == (2, 1, 1)
