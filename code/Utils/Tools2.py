import argparse
import random
import torch
import csv
import math
from sklearn.metrics import precision_recall_curve, roc_auc_score
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from typing import Tuple, Iterator


class Metrics():
    def __init__(self, step, test_data, predict_1, batch_size, top):
        self.pair = []
        self.step = step
        self.test_data = test_data
        self.predict_1 = predict_1
        self.top = top
        self.dcgsum = 0
        self.idcgsum = 0
        self.hit = 0
        self.ndcg = 0
        self.batch_size = batch_size
        self.val_top = []

    def hits_ndcg(self):
        for i in range(self.step * self.batch_size, (self.step + 1) * self.batch_size):
            g = []
            g.extend([self.test_data[i, 3], self.predict_1[i].item()])
            self.pair.append(g)

        pre_val = sorted(self.pair, key=lambda item: item[1], reverse=True)
        self.val_top = pre_val[0: self.top]

        for i in range(len(self.val_top)):
            if self.val_top[i][0] == 1:
                self.hit = self.hit + 1
                self.dcgsum = (2 ** self.val_top[i][0] - 1) / np.log2(i + 2)
                break
        ideal_list = sorted(self.val_top, key=lambda item: item[0], reverse=True)
        for i in range(len(ideal_list)):
            if ideal_list[i][0] == 1:
                self.idcgsum = (2 ** ideal_list[i][0] - 1) / np.log2(i + 2)
                break
        if self.idcgsum == 0:
            self.ndcg = 0
        else:
            self.ndcg = self.dcgsum / self.idcgsum
        return self.hit, self.ndcg

    def calculate_mrr(self):
        sorted_pairs = sorted(self.pair, key=lambda item: item[1], reverse=True)
        for rank, item in enumerate(sorted_pairs, start=1):
            if item[0] == 1:
                return 1.0 / rank
        return 0  # Return 0 if no relevant item is found.


def hit_ndcg_value(pred_val, val_data, top):
    loader_val = torch.utils.data.DataLoader(dataset=pred_val, batch_size=4, shuffle=False)
    hits = 0
    ndcg_val = 0
    mrr_val = 0  # Initialize the accumulated MRR value.

    for step, batch_val in enumerate(loader_val):
        metrix = Metrics(step, val_data, pred_val, batch_size=4, top=top)
        hit, ndcg = metrix.hits_ndcg()
        mrr = metrix.calculate_mrr()  # Compute MRR.
        hits += hit
        ndcg_val += ndcg
        mrr_val += mrr

    # Compute the average Hits, NDCG, and MRR values.
    hits = hits / int(len(val_data) / 4)
    ndcg = ndcg_val / int(len(val_data) / 4)
    mrr = mrr_val / int(len(val_data) / 4)

    return hits, ndcg, mrr


def metrics_graph(yt, yp):
    precision, recall, _ = precision_recall_curve(yt, yp)
    aupr = -np.trapz(precision, recall)
    auc = roc_auc_score(yt, yp)
    # ---f1,acc,recall, specificity, precision
    real_score = np.mat(yt)
    predict_score = np.mat(yp)
    sorted_predict_score = np.array(sorted(list(set(np.array(predict_score).flatten()))))
    sorted_predict_score_num = len(sorted_predict_score)
    thresholds = sorted_predict_score[np.int32(sorted_predict_score_num * np.arange(1, 1000) / 1000)]
    thresholds = np.mat(thresholds)
    thresholds_num = thresholds.shape[1]
    predict_score_matrix = np.tile(predict_score, (thresholds_num, 1))
    negative_index = np.where(predict_score_matrix < thresholds.T)
    positive_index = np.where(predict_score_matrix >= thresholds.T)
    predict_score_matrix[negative_index] = 0
    predict_score_matrix[positive_index] = 1
    TP = predict_score_matrix.dot(real_score.T)
    FP = predict_score_matrix.sum(axis=1) - TP
    FN = real_score.sum() - TP
    TN = len(real_score.T) - TP - FP - FN
    tpr = TP / (TP + FN)
    recall_list = tpr
    precision_list = TP / (TP + FP)
    f1_score_list = 2 * TP / (len(real_score.T) + TP - TN)
    accuracy_list = (TP + TN) / len(real_score.T)
    specificity_list = TN / (TN + FP)
    max_index = np.argmax(f1_score_list)
    f1_score = f1_score_list[max_index]
    accuracy = accuracy_list[max_index]
    specificity = specificity_list[max_index]
    recall = recall_list[max_index]
    precision = precision_list[max_index]
    return auc, aupr, f1_score[0, 0], accuracy[0, 0]


def calculate_hits_ranking_based(ranks, k_list=[1, 3, 5]):
    """
    Compute Hit@K from ranking positions using logic aligned with MRR.

    Args:
        ranks: Ranking position of each positive sample.
        k_list: List of K values to evaluate.

    Returns:
        A dictionary containing Hit@K values.
    """
    if len(ranks) == 0:
        return {f'hit@{k}': 0.0 for k in k_list}

    ranks = np.array(ranks)
    hits = {}

    for k in k_list:
        # Hit@K: proportion of positive samples ranked within the top K.
        hits_at_k = np.sum(ranks <= k) / len(ranks)
        hits[f'hit@{k}'] = hits_at_k

    return hits


def calculate_hits_binary_classification(y_true, y_pred, k_list=[1, 3, 5]):
    """
    Compute Hit@K from binary classification outputs.

    Args:
        y_true: Ground-truth labels.
        y_pred: Prediction scores.
        k_list: List of K values to evaluate.

    Returns:
        A dictionary containing Hit@K values.
    """
    # Pair predictions with labels and sort by score in descending order.
    pred_true_pairs = list(zip(y_pred, y_true))
    pred_true_pairs.sort(key=lambda x: x[0], reverse=True)

    # Count the total number of positive samples.
    total_positives = np.sum(y_true)

    if total_positives == 0:
        return {f'hit@{k}': 0.0 for k in k_list}

    hits = {}
    for k in k_list:
        # Select the top-k predictions.
        top_k_labels = [pair[1] for pair in pred_true_pairs[:k]]
        # Binary Hit@K: whether at least one positive appears in the top-k.
        hits_at_k = 1.0 if sum(top_k_labels) > 0 else 0.0
        hits[f'hit@{k}'] = hits_at_k

    return hits


def metrics_graph_with_hits(yt, yp, k_list=[1, 3, 5]):
    """
    Extended evaluation function that also includes Hit@K metrics.

    Args:
        yt: Ground-truth labels.
        yp: Prediction scores.
        k_list: List of K values to evaluate.

    Returns:
        A tuple of (auc, aupr, f1_score, accuracy, hits_dict).
    """
    # Compute the base metrics.
    auc, aupr, f1_score, accuracy = metrics_graph(yt, yp)

    # Compute Hit@K metrics.
    hits = calculate_hits_binary_classification(yt, yp, k_list)

    return auc, aupr, f1_score, accuracy, hits


def write_type_1234(file_name, fold_th, auc_1_max, aupr_1_max, f1_score_1_max, accuracy_1_max, epoch_max_1=None,
                    auc_2_max=None, aupr_2_max=None, f1_score_2_max=None, accuracy_2_max=None, epoch_max_2=None,
                    auc_3_max=None, aupr_3_max=None, f1_score_3_max=None, accuracy_3_max=None, epoch_max_3=None,
                    auc_4_max=None, aupr_4_max=None, f1_score_4_max=None, accuracy_4_max=None, epoch_max_4=None):
    with open(file_name, 'a') as f:
        f.write(str(fold_th) + '\t' + str(auc_1_max) + '\t' + str(aupr_1_max) + '\t' + str(f1_score_1_max) + '\t' + str(accuracy_1_max) + '\t' + str(epoch_max_1) + '\t'
                + str(auc_2_max) + '\t' + str(aupr_2_max) + '\t' + str(f1_score_2_max) + '\t' + str(accuracy_2_max) + '\t' + str(epoch_max_2) + '\t'
                + str(auc_3_max) + '\t' + str(aupr_3_max) + '\t' + str(f1_score_3_max) + '\t' + str(accuracy_3_max) + '\t' + str(epoch_max_3) + '\t'
                + str(auc_4_max) + '\t' + str(aupr_4_max) + '\t' + str(f1_score_4_max) + '\t' + str(accuracy_4_max) + '\t' + str(epoch_max_4) + '\n')


def compute_mrr(decoder, graph_embed, replace_dims, pos_drugid, pos_geneid, pos_adrid, num_drugs, num_genes, num_adrs):
    """
    Compute MRR for the replacement task specified by replace_dims.
    """
    mrr = torch.tensor(0.0, device=graph_embed.device)

    if replace_dims is None or pos_drugid is None or pos_geneid is None or pos_adrid is None:
        return mrr
    if len(pos_drugid) == 0:
        return mrr

    if not isinstance(pos_drugid, torch.Tensor):
        pos_drugid = torch.tensor(pos_drugid, device=graph_embed.device)
    if not isinstance(pos_geneid, torch.Tensor):
        pos_geneid = torch.tensor(pos_geneid, device=graph_embed.device)
    if not isinstance(pos_adrid, torch.Tensor):
        pos_adrid = torch.tensor(pos_adrid, device=graph_embed.device)

    total_samples = len(pos_drugid)
    unique_drug_ids = torch.arange(0, num_drugs, device=graph_embed.device)
    unique_gene_ids = torch.arange(num_drugs, num_drugs + num_genes, device=graph_embed.device)
    unique_adr_ids = torch.arange(num_drugs + num_genes, num_drugs + num_genes + num_adrs, device=graph_embed.device)

    if replace_dims == ["drug"] and len(unique_drug_ids) > 1:
        candidate_ids = unique_drug_ids
        batch_drug_ids = candidate_ids.unsqueeze(0).expand(total_samples, -1)
        batch_gene_ids = pos_geneid.unsqueeze(1).expand(-1, len(candidate_ids))
        batch_adr_ids = pos_adrid.unsqueeze(1).expand(-1, len(candidate_ids))
        target_ids = pos_drugid
    elif replace_dims == ["gene"] and len(unique_gene_ids) > 1:
        candidate_ids = unique_gene_ids
        batch_drug_ids = pos_drugid.unsqueeze(1).expand(-1, len(candidate_ids))
        batch_gene_ids = candidate_ids.unsqueeze(0).expand(total_samples, -1)
        batch_adr_ids = pos_adrid.unsqueeze(1).expand(-1, len(candidate_ids))
        target_ids = pos_geneid
    elif replace_dims == ["adr"] and len(unique_adr_ids) > 1:
        candidate_ids = unique_adr_ids
        batch_drug_ids = pos_drugid.unsqueeze(1).expand(-1, len(candidate_ids))
        batch_gene_ids = pos_geneid.unsqueeze(1).expand(-1, len(candidate_ids))
        batch_adr_ids = candidate_ids.unsqueeze(0).expand(total_samples, -1)
        target_ids = pos_adrid
    else:
        return mrr

    flat_drug_ids = batch_drug_ids.reshape(-1)
    flat_gene_ids = batch_gene_ids.reshape(-1)
    flat_adr_ids = batch_adr_ids.reshape(-1)

    flat_scores = decoder(graph_embed, flat_drug_ids, flat_gene_ids, flat_adr_ids)
    scores = flat_scores.reshape(total_samples, -1)

    sorted_indices = torch.argsort(scores, dim=1, descending=True)
    candidate_id_matrix = candidate_ids.unsqueeze(0).expand(total_samples, -1)
    sorted_candidate_ids = torch.gather(candidate_id_matrix, 1, sorted_indices)
    target_id_matrix = target_ids.unsqueeze(1).expand(-1, len(candidate_ids))
    ranks = (sorted_candidate_ids == target_id_matrix).nonzero(as_tuple=True)[1] + 1

    reciprocal_ranks = 1.0 / ranks.float()
    return reciprocal_ranks.mean()


def set_seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
