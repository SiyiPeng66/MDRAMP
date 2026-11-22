"""Supported residue counts for candidate generation."""

def add_length_options(parser):
    parser.add_argument('--min-length', type=int, default=13, help='Minimum peptide length in residues (inclusive, default: 13)')
    parser.add_argument('--max-length', type=int, default=13, help='Maximum peptide length in residues (inclusive, default: 13)')


def validate_lengths(min_length, max_length):
    if not 10 <= min_length <= max_length <= 50:
        raise ValueError('Expected 10 <= --min-length <= --max-length <= 50 residues')
