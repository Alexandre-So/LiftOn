"""Replay the initial pair decisions in LiftOn conflict reports at three identity margins."""

import argparse
import csv
import sys
from decimal import Decimal


def summarize(rows):
    summaries = [
        dict(tolerance_pp=tolerance, pairs=0, resolved=0, changed=0,
             checked_resolved=0, discordant=0, legacy_discordant=0)
        for tolerance in map(Decimal, ("0.25", "0.50", "1.00"))
    ]
    for row in rows:
        if row["pass"] != "chrm_by_chrm" or row["round"] != "0":
            continue
        candidates = (row["candidate_a"], row["candidate_b"])
        if not all(candidate.endswith("_0") for candidate in candidates):
            continue
        expected = row.get("expected_winner", ".")
        if expected not in ("", ".", *candidates):
            raise ValueError(f"expected_winner {expected!r} is not one of {candidates}")
        extension = row["extension_candidate"]
        margin = row["min_tolerance_pp"]
        for counts in summaries:
            counts["pairs"] += 1
            if margin == "." or Decimal(margin) > counts["tolerance_pp"]:
                continue
            side = candidates.index(extension)
            flanks = (row["neighbors_a"], row["neighbors_b"])
            if flanks[side] != "2" or flanks[1 - side] == "2":
                continue
            counts["resolved"] += 1
            counts["changed"] += extension != row["legacy_winner"]
            if expected in candidates:
                counts["checked_resolved"] += 1
                counts["discordant"] += extension != expected
                counts["legacy_discordant"] += row["legacy_winner"] != expected
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", help="TSV reports, optionally labeled with expected_winner")
    args = parser.parse_args()

    def read_rows():
        for path in args.reports:
            with open(path, encoding="utf-8", newline="") as handle:
                yield from csv.DictReader(handle, delimiter="\t")

    counts = summarize(read_rows())
    writer = csv.DictWriter(sys.stdout, fieldnames=counts[0], delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(counts)


if __name__ == "__main__":
    main()
