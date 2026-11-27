import pytest

from lifton.lifton import parse_args


@pytest.mark.parametrize("mode", ["report", "exonic"])
@pytest.mark.parametrize("reuse", [["-L", "previous.gff3"], ["-E"], ["-EL"]])
def test_conflict_modes_require_dna_candidates(mode, reuse, capsys):
    with pytest.raises(SystemExit) as error:
        parse_args(["target.fa", "reference.fa", "-g", "reference.gff3",
                    "--overlap-resolution", mode, *reuse])
    assert error.value.code == 2
    assert "requires a fresh DNA lift" in capsys.readouterr().err


def test_precomputed_protein_alignment_can_be_used_for_conflict_reporting():
    args = parse_args(["target.fa", "reference.fa", "-g", "reference.gff3",
                       "-M", "protein.gff3", "--overlap-resolution", "report"])
    assert args.overlap_resolution == "report"
