from typing import List, Union, Set
import numpy as np


def generate_fold_negatives(
        pos_train: np.ndarray,
        pos_val: np.ndarray,
        drug_pool: List[int],
        gene_pool: List[int],
        adr_pool: List[int],
        global_exclude: Set[tuple],
        neg_ratio: int = 3,
        replace_dims: Union[List[str], str] = "all"
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate negative samples for the current fold's training and validation
    sets while avoiding duplicates.

    Args:
        pos_train: Positive samples in the current training fold.
        pos_val: Positive samples in the current validation fold.
        drug_pool: Available drug IDs.
        gene_pool: Available gene IDs.
        adr_pool: Available ADR IDs.
        global_exclude: Global exclusion set containing all known samples.
        neg_ratio: Number of negatives generated per positive sample.
        replace_dims: Which entity type(s) to replace.

    Returns:
        Training negatives and validation negatives.
    """
    # Normalize the replacement mode input.
    if isinstance(replace_dims, str):
        replace_dims = ["drug", "gene", "adr"] if replace_dims == "all" else [replace_dims]

    train_neg = []
    val_neg = []

    # Generate training negatives.
    for sample in pos_train:
        d, g, a = sample

        if "drug" in replace_dims and len(drug_pool) > 1:
            candidate_drugs = [x for x in drug_pool if x != d]
            for _ in range(neg_ratio):
                if candidate_drugs:
                    new_d = np.random.choice(candidate_drugs)
                    triplet = (new_d, g, a)
                    if triplet not in global_exclude:
                        train_neg.append([new_d, g, a, 0])
                        global_exclude.add(triplet)

        if "gene" in replace_dims and len(gene_pool) > 1:
            candidate_genes = [x for x in gene_pool if x != g]
            for _ in range(neg_ratio):
                if candidate_genes:
                    new_g = np.random.choice(candidate_genes)
                    triplet = (d, new_g, a)
                    if triplet not in global_exclude:
                        train_neg.append([d, new_g, a, 0])
                        global_exclude.add(triplet)

        if "adr" in replace_dims and len(adr_pool) > 1:
            candidate_adrs = [x for x in adr_pool if x != a]
            for _ in range(neg_ratio):
                if candidate_adrs:
                    new_a = np.random.choice(candidate_adrs)
                    triplet = (d, g, new_a)
                    if triplet not in global_exclude:
                        train_neg.append([d, g, new_a, 0])
                        global_exclude.add(triplet)

    # Generate validation negatives.
    for sample in pos_val:
        d, g, a = sample

        if "drug" in replace_dims and len(drug_pool) > 1:
            candidate_drugs = [x for x in drug_pool if x != d]
            for _ in range(neg_ratio):
                if candidate_drugs:
                    new_d = np.random.choice(candidate_drugs)
                    triplet = (new_d, g, a)
                    if triplet not in global_exclude:
                        val_neg.append([new_d, g, a, 0])
                        global_exclude.add(triplet)

        if "gene" in replace_dims and len(gene_pool) > 1:
            candidate_genes = [x for x in gene_pool if x != g]
            for _ in range(neg_ratio):
                if candidate_genes:
                    new_g = np.random.choice(candidate_genes)
                    triplet = (d, new_g, a)
                    if triplet not in global_exclude:
                        val_neg.append([d, new_g, a, 0])
                        global_exclude.add(triplet)

        if "adr" in replace_dims and len(adr_pool) > 1:
            candidate_adrs = [x for x in adr_pool if x != a]
            for _ in range(neg_ratio):
                if candidate_adrs:
                    new_a = np.random.choice(candidate_adrs)
                    triplet = (d, g, new_a)
                    if triplet not in global_exclude:
                        val_neg.append([d, g, new_a, 0])
                        global_exclude.add(triplet)

    return np.array(train_neg), np.array(val_neg)
