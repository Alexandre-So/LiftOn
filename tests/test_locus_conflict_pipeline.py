"""Native DNA/protein transfer of two genes competing at the same locus."""
import csv
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


pytestmark = pytest.mark.skipif(
    any(not shutil.which(tool) for tool in ('minimap2', 'miniprot')),
    reason='requires native minimap2 and miniprot',
)


def competing_genes(directory, anchor=None, reverse=False, intron=False):
    rng = random.Random(146)
    codons = 'GCT TTC GAA CAA TGG AAC GGT ATT CTG CCA AAA CAT CGT TAC GTC'.split()

    def orf(length):
        return ['ATG'] + rng.choices(codons, k=length // 3 - 2) + ['TAA']

    long = orf(900)
    long[200] = 'ATG'
    substitutions = [11, 39, 68, 102, 138, 172]
    for position in substitutions:
        long[position] = 'GCC'
    ref_long = ''.join(long)
    for position in substitutions:
        long[position] = 'GCT'
    tgt_long = ''.join(long)
    short = ref_long[-300:]

    genomes = {name: rng.choices('ACGT', k=5000) for name in ('chrLong', 'chrShort', 'target')}
    genes = []

    def place(chrom, start, sequence):
        genomes[chrom][start - 1:start - 1 + len(sequence)] = sequence

    def annotate(chrom, name, start, sequence, exons=None):
        place(chrom, start, sequence)
        end = start + len(sequence) - 1
        rows = [('gene', start, end, '.', f'ID={name};gene_biotype=protein_coding'),
                ('mRNA', start, end, '.', f'ID={name}.t;Parent={name}')]
        for i, (a, b) in enumerate(exons or [(start, end)], 1):
            rows.extend([('exon', a, b, '.', f'ID={name}.e{i};Parent={name}.t'),
                         ('CDS', a, b, '0', f'ID={name}.c;Parent={name}.t')])
        genes.append(''.join(
            f'{chrom}\ttest\t{typ}\t{a}\t{b}\t.\t+\t{phase}\t{attrs}\n'
            for typ, a, b, phase, attrs in rows
        ))

    if intron:
        # Both ORFs are 300 bases; 30 bp unique to each map on opposite sides of the intron.
        tgt_long = short + ''.join(rng.choices('ACGT', k=1500)) + short[-30:]
        annotate('chrLong', 'Long', 1401, tgt_long, [(1401, 1670), (3201, 3230)])
    else:
        annotate('chrLong', 'Long', 1401, ref_long)
    annotate('chrShort', 'Short', 2001, short)
    place('target', 1401, tgt_long)
    if anchor:
        for name, start in (('Left', 301), ('Right', 3601)):
            sequence = ''.join(orf(300))
            annotate('chr' + anchor, name, start, sequence)
            place('target', start, sequence)
    if reverse:
        genes.reverse()
    (directory / 'ref.gff3').write_text('##gff-version 3\n' + ''.join(genes))
    for file, chroms in (('ref.fa', ('chrLong', 'chrShort')), ('target.fa', ('target',))):
        (directory / file).write_text(''.join(f'>{chrom}\n{"".join(genomes[chrom])}\n' for chrom in chroms))


def transfer(directory, mode, threads=1, in_memory=False):
    work = directory / f'{mode}-{threads}'
    output = work / 'out.gff3'
    work.mkdir()
    cmd = [sys.executable, '-B', '-c', 'from lifton.lifton import main; main()',
           'target.fa', 'ref.fa', '-g', 'ref.gff3', '-o', str(output), '-dir', str(work), '-t', str(threads)]
    if mode != 'default':
        cmd.extend(['--overlap-resolution', mode])
    if in_memory:
        cmd.append('--inmemory-liftoff')
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]),
               LIFTON_MINIPROT_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    run = subprocess.run(cmd, cwd=directory, env=env, capture_output=True, text=True, timeout=180)
    assert run.returncode == 0, run.stderr
    genes = {}
    for line in output.read_text().splitlines():
        if line.startswith('#'):
            continue
        chrom, _, typ, start, end, _, strand, _, raw = line.split('\t')
        if typ == 'gene':
            attrs = dict(item.split('=', 1) for item in raw.split(';'))
            genes[attrs['ID']] = (chrom, int(start), int(end), strand)
    report = work / 'stats/locus_conflicts.tsv'
    entries = []
    if report.exists():
        with report.open() as handle:
            entries = list(csv.DictReader(handle, delimiter='\t'))
    return output.read_bytes(), genes, entries


@pytest.mark.parametrize(('anchor', 'reason'), [
    (None, 'extension_without_neighbors'),
    ('Short', 'conflicting_neighbors'),
    ('Long', 'supported_extension'),
])
def test_competing_genes_reach_final_gff(tmp_path, anchor, reason):
    competing_genes(tmp_path, anchor)
    baseline, legacy_genes, _ = transfer(tmp_path, 'legacy')
    report_gff, _, report = transfer(tmp_path, 'report')
    _, exonic_genes, exonic = transfer(tmp_path, 'exonic')
    assert baseline == report_gff
    if anchor is None:
        default_gff, _, default_report = transfer(tmp_path, 'default')
        assert default_gff == baseline
        assert default_report == []
    anchors = {'Left', 'Right'} if anchor else set()
    assert set(legacy_genes) == anchors | {'Short'}
    assert legacy_genes['Short'] == ('target', 2001, 2300, '+')
    committed = 'Long' if anchor == 'Long' else 'Short'
    assert set(exonic_genes) == anchors | {committed}
    assert exonic_genes[committed] == ('target', 1401 if committed == 'Long' else 2001, 2300, '+')
    for records, winner in ((report, 'Short'), (exonic, committed)):
        assert len(records) == 1
        row = records[0]
        assert (row['candidate_a'], row['candidate_b']) == ('Long_0', 'Short_0')
        assert (row['shared_bp'], row['shared_matches_a'], row['shared_matches_b']) == ('300', '300', '300')
        assert (row['extra_a_bp'], row['extra_matches_a'], row['extra_b_bp']) == ('600', '594', '0')
        assert (row['reason'], row['legacy_winner'], row['winner']) == (reason, 'Short_0', winner + '_0')
        assert row['recommended_winner'] == ('.' if anchor == 'Short' else 'Long_0')
        assert (row['neighbors_a'], row['neighbors_b']) == {
            'Long': ('2', '0'), 'Short': ('0', '2'), None: ('0', '0'),
        }[anchor]
        assert row['isoform'] == 'Long.t'
        assert float(row['min_tolerance_pp']) == 0


def test_exonic_conflict_is_stable_across_order_and_threads(tmp_path):
    competing_genes(tmp_path, 'Long')
    first_gff, _, first_report = transfer(tmp_path, 'exonic')
    other = tmp_path / 'reversed'
    other.mkdir()
    competing_genes(other, 'Long', reverse=True)
    second_gff, _, second_report = transfer(other, 'exonic', threads=4, in_memory=True)
    assert first_report == second_report
    assert first_gff == second_gff
    assert b'ID=Long;' in first_gff


def test_large_intron_adds_no_exonic_support(tmp_path):
    competing_genes(tmp_path, 'Long', intron=True)
    baseline, _, _ = transfer(tmp_path, 'legacy')
    gff, _, rows = transfer(tmp_path, 'exonic')
    assert gff == baseline
    assert len(rows) == 1
    row = rows[0]
    assert (row['aligned_a_bp'], row['aligned_b_bp'], row['shared_bp']) == ('300', '300', '270')
    assert (row['extra_a_bp'], row['extra_b_bp']) == ('30', '30')
    assert row['reason'] == 'no_supported_extension'
