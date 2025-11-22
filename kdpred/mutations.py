"""Efficient mutation sequence generation module."""

from pathlib import Path
from typing import List, Dict, Tuple, Optional

from kdpred.utils import parse_mutation, get_chain_index, ensure_directory


class MutationGenerator:
    """Efficient generator for creating mutated protein sequences."""

    def __init__(self, protein_sequences: List[str]):
        """Initialize with wildtype protein sequences.

        Parameters
        ----------
        protein_sequences : List[str]
            List of protein sequences, one per chain.
        """
        self.protein_sequences = [seq.upper() for seq in protein_sequences]
        self.num_chains = len(protein_sequences)

    def apply_mutation(self, mutation_str: str) -> List[str]:
        """Apply a single mutation to create a mutated sequence.

        Parameters
        ----------
        mutation_str : str
            Mutation in format "Chain.Wildtype.Position.Mutant".

        Returns
        -------
        List[str]
            List of mutated sequences (one per chain).
        """
        chain, wildtype, position, mutant = parse_mutation(mutation_str)
        chain_idx = get_chain_index(chain)

        # Create a copy of sequences
        mutated_sequences = list(self.protein_sequences)

        # Apply mutation (0-indexed position)
        seq = mutated_sequences[chain_idx]
        mutated_sequences[chain_idx] = (
            seq[:position - 1] + mutant + seq[position:]
        )

        return mutated_sequences

    def apply_mutations(self, mutation_strings: List[str]) -> List[str]:
        """Apply multiple mutations to create a mutated sequence.

        Parameters
        ----------
        mutation_strings : List[str]
            List of mutations in format "Chain.Wildtype.Position.Mutant".

        Returns
        -------
        List[str]
            List of mutated sequences (one per chain).
        """
        # Group mutations by chain for efficient processing
        mutations_by_chain: Dict[int, List[Tuple[int, str]]] = {}

        for mut_str in mutation_strings:
            chain, wildtype, position, mutant = parse_mutation(mut_str)
            chain_idx = get_chain_index(chain)

            if chain_idx not in mutations_by_chain:
                mutations_by_chain[chain_idx] = []
            mutations_by_chain[chain_idx].append((position, mutant))

        # Sort mutations by position (descending) to apply from end to start
        # This avoids position shifting issues
        for chain_idx in mutations_by_chain:
            mutations_by_chain[chain_idx].sort(reverse=True)

        # Create mutated sequences
        mutated_sequences = list(self.protein_sequences)

        # Apply mutations chain by chain
        for chain_idx, mutations in mutations_by_chain.items():
            seq = mutated_sequences[chain_idx]
            # Apply from end to start to preserve positions
            for position, mutant in mutations:
                seq = seq[:position - 1] + mutant + seq[position:]
            mutated_sequences[chain_idx] = seq

        return mutated_sequences

    def generate_fasta(
        self,
        mutation_name: str,
        mutated_sequences: List[str],
        output_dir: Path
    ) -> Path:
        """Generate a FASTA file for mutated sequences.

        Parameters
        ----------
        mutation_name : str
            Name/identifier for the mutation.
        mutated_sequences : List[str]
            List of mutated sequences.
        output_dir : Path
            Directory to save FASTA file.

        Returns
        -------
        Path
            Path to the generated FASTA file.
        """
        ensure_directory(output_dir)

        # Format sequences with ':' separator for multi-chain
        sequence_str = ":".join(seq.strip() for seq in mutated_sequences)

        fasta_path = output_dir / f"{mutation_name}.fasta"
        with open(fasta_path, "w") as f:
            f.write(f">{mutation_name}\n{sequence_str}\n")

        return fasta_path

    def expand_saturation_mutations(
        self,
        mutation_strings: List[str],
        residue_list: List[str]
    ) -> List[str]:
        """Expand saturation mutations (mutations without mutant specified).

        A saturation mutation is in format "Chain.Wildtype.Position" (3 parts).
        It will be expanded to all possible mutations using residues in residue_list.
        Handles both single mutations and comma-separated multiple mutations.

        Parameters
        ----------
        mutation_strings : List[str]
            List of mutations, some may be saturation mutations.
        residue_list : List[str]
            List of residues to use for saturation.

        Returns
        -------
        List[str]
            List of expanded mutation strings.
        """
        expanded_mutations = []

        for mut_line in mutation_strings:
            # Handle comma-separated mutations
            if "," in mut_line:
                mutations = [m.strip() for m in mut_line.split(",")]

                # Find saturation mutations
                saturation_indices = []
                for i, mut in enumerate(mutations):
                    parts = mut.split(".")
                    if len(parts) == 3:
                        saturation_indices.append(i)

                if saturation_indices:
                    # Generate all combinations
                    saturation_mutations = [mutations[i] for i in saturation_indices]
                    expanded_sats = []

                    for sat_mut in saturation_mutations:
                        parts = sat_mut.split(".")
                        chain, wildtype, position = parts
                        expanded_sats.append([
                            f"{chain}.{wildtype}.{position}.{res.upper()}"
                            for res in residue_list
                            if res.upper() != wildtype.upper()
                        ])

                    # Generate all combinations
                    import itertools
                    for combo in itertools.product(*expanded_sats):
                        result_mutations = list(mutations)
                        for idx, sat_idx in enumerate(saturation_indices):
                            result_mutations[sat_idx] = combo[idx]
                        expanded_mutations.append(",".join(result_mutations))
                else:
                    # No saturation mutations, just add as-is
                    expanded_mutations.append(mut_line)
            else:
                # Single mutation
                parts = mut_line.split(".")

                if len(parts) == 3:
                    # Saturation mutation: Chain.Wildtype.Position
                    chain, wildtype, position = parts

                    # Generate all mutations except wildtype
                    for residue in residue_list:
                        if residue.upper() != wildtype.upper():
                            expanded_mutations.append(
                                f"{chain}.{wildtype}.{position}.{residue.upper()}"
                            )
                elif len(parts) == 4:
                    # Regular mutation: Chain.Wildtype.Position.Mutant
                    expanded_mutations.append(mut_line)
                else:
                    raise ValueError(f"Invalid mutation format: {mut_line}")

        return expanded_mutations

    def generate_all_fastas(
        self,
        mutation_list: List[str],
        output_dir: Path,
        residue_list: Optional[List[str]] = None
    ) -> List[Path]:
        """Generate FASTA files for all mutations.

        Parameters
        ----------
        mutation_list : List[str]
            List of mutation strings (may include saturation mutations).
        output_dir : Path
            Directory to save FASTA files.
        residue_list : Optional[List[str]], optional
            Optional list of residues for saturation expansion, by default None.

        Returns
        -------
        List[Path]
            List of paths to generated FASTA files.
        """
        # Expand saturation mutations if residue list provided
        if residue_list:
            expanded_mutations = self.expand_saturation_mutations(
                mutation_list, residue_list
            )
        else:
            expanded_mutations = mutation_list

        fasta_paths = []
        ensure_directory(output_dir)

        for mut_str in expanded_mutations:
            # Handle comma-separated multiple mutations
            if "," in mut_str:
                mutations = [m.strip() for m in mut_str.split(",")]
                mutated_sequences = self.apply_mutations(mutations)
                mutation_name = mut_str.replace(",", "_")
            else:
                mutations = [mut_str]
                mutated_sequences = self.apply_mutation(mut_str)
                mutation_name = mut_str

            fasta_path = self.generate_fasta(mutation_name, mutated_sequences, output_dir)
            fasta_paths.append(fasta_path)

        return fasta_paths

