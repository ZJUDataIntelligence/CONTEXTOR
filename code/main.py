import numpy as np
import pandas as pd
import os
import glob
import gc
from sklearn.model_selection import KFold
from Utils.cv_negative_sampling import *
from Utils.Tools2 import *
from model import *

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def apply_offsets(data):
    data[:, 1] += gene_offset  # Second column (Gene_ID) add offset
    data[:, 2] += adr_offset  # Third column (ADR_ID) add offset
    return data


def build_hypergraph(data):
    pairs = np.array(data[:, 0:3]).reshape(1, -1)
    pairs_num = np.expand_dims(np.arange(len(data)), axis=-1)
    hyper_edge_num = np.concatenate((pairs_num, pairs_num, pairs_num), axis=1).reshape(1, -1)
    hyper_graph = np.concatenate((pairs, hyper_edge_num), axis=0)
    hyper_graph = torch.from_numpy(hyper_graph).type(torch.LongTensor).to(device)

    return hyper_graph


def build_feature_matrix(df, entity_to_idx, feature_cols):
    num_entities = len(entity_to_idx)
    num_features = len(feature_cols)
    feature_matrix = np.zeros((num_entities, num_features))

    for entity, idx in entity_to_idx.items():
        if entity in df.index:
            entity_data = df.loc[[entity]].head(1)
            feature_vector = entity_data[feature_cols].values.flatten()
            feature_matrix[idx] = feature_vector
        else:
            feature_matrix[idx] = np.zeros(num_features)

    return torch.FloatTensor(feature_matrix).to(device)


def train(drug_embed, gene_embed, adr_embed, edge_index, index, train_pos):
    loss_train = 0
    true_ls, pre_ls = [], []
    optimizer.zero_grad()

    pred, cl_loss, mrr = model(
        drug_embed, gene_embed, adr_embed, edge_index, index[:, 0],
        index[:, 1], index[:, 2], train_pos[:, 0], train_pos[:, 1], train_pos[:, 2]
    )
    target = torch.from_numpy(index[:, 3]).view(-1, 1).float().to(device)

    bce_loss = loss_func(pred.view(-1, 1), target)
    alpha = 0.9
    loss = (1 - alpha) * bce_loss + alpha * cl_loss

    loss.backward()
    optimizer.step()

    loss_train += loss.item()
    true_ls += index[:, 3].tolist()
    pre_ls += pred.cpu().detach().numpy().tolist()
    train_loss_history.append(loss_train)
    print(
        'epoch:{:02d},'.format(epoch + 1),
        'loss_train:{:.6f}'.format(loss.item()),
        'bce_loss:{:.6f}'.format(bce_loss.item()),
        'cl_loss:{:.6f}'.format(cl_loss.item())
    )


def test(drug_embed, gene_embed, adr_embed, edge_index, val_data, test_pos):
    model.eval()
    with torch.no_grad():
        val_data = np.array(val_data)
        pred, _, mrr = model(
            drug_embed, gene_embed, adr_embed,
            edge_index, val_data[:, 0], val_data[:, 1], val_data[:, 2],
            test_pos[:, 0], test_pos[:, 1], test_pos[:, 2]
        )

        pred_np = pred.detach().cpu().numpy()
        auc, aupr, f1_score, accuracy = metrics_graph(val_data[:, 3], pred_np)
        print('val:', 'AUC:{:.6f},'.format(auc), 'AUPR:{:.6f}'.format(aupr), 'MRR:{:.6f}'.format(mrr))

    return [auc, aupr, mrr]


if __name__ == "__main__":
    seed = 0
    set_seed_all(seed)
    epochs = 1000
    learning_rate = 0.0001
    L2 = 1e-4

    print("=== Starting global data loading and preprocessing ===")

    # Load the datasets
    drug_df = pd.read_csv('Data/drug_embeddings.csv')
    gene_df = pd.read_csv('Data/gene_embeddings.csv')
    adr_df = pd.read_csv('Data/ADR_embeddings.csv')
    adj_df = pd.read_csv('Data/triplets.csv')

    # Build global index mappings
    drugs_unique = drug_df['DrugBank ID'].unique()
    genes_unique = gene_df['Gene'].unique()
    adrs_unique = adr_df['CUI'].unique()

    drug_to_idx = {d: idx for idx, d in enumerate(drugs_unique)}
    gene_to_idx = {g: idx for idx, g in enumerate(genes_unique)}
    cui_to_idx = {c: idx for idx, c in enumerate(adrs_unique)}

    gene_offset = len(drug_to_idx)
    adr_offset = gene_offset + len(gene_to_idx)

    # Prepare feature tables
    drug_df_processed = drug_df.set_index('DrugBank ID').reset_index().drop_duplicates(
        subset='DrugBank ID', keep='first'
    ).set_index('DrugBank ID')
    gene_df_processed = gene_df.set_index('Gene').reset_index().drop_duplicates(
        subset='Gene', keep='first'
    ).set_index('Gene')
    adr_df_processed = adr_df.set_index('CUI').reset_index().drop_duplicates(
        subset='CUI', keep='first'
    ).set_index('CUI')

    # Build feature matrices
    drug_feature_cols = [c for c in drug_df_processed.columns if c != 'DrugBank ID']
    drug_fea = build_feature_matrix(drug_df_processed, drug_to_idx, drug_feature_cols)

    gene_feature_cols = [c for c in gene_df_processed.columns if c != 'Gene']
    gene_fea = build_feature_matrix(gene_df_processed, gene_to_idx, gene_feature_cols)

    adr_feature_cols = [c for c in adr_df_processed.columns if c != 'CUI']
    adr_fea = build_feature_matrix(adr_df_processed, cui_to_idx, adr_feature_cols)
    triplets_df = adj_df[['DrugBank ID', 'Gene', 'CUI']].copy()
    triplets_df['Label'] = 1
    triplets_df['Drug_ID'] = triplets_df['DrugBank ID'].map(drug_to_idx).fillna(-1).astype(int)
    triplets_df['Gene_ID'] = triplets_df['Gene'].map(gene_to_idx).fillna(-1).astype(int)
    triplets_df['ADR_ID'] = triplets_df['CUI'].map(cui_to_idx).fillna(-1).astype(int)

    # Build the global positive triplet set
    pos_global_set = set(
        tuple(x) for x in triplets_df[['Drug_ID', 'Gene_ID', 'ADR_ID']].values
    )

    print("=== Finished global data loading and preprocessing ===")

    modes = [["drug"], ["gene"], ["adr"]]
    for current_mode in modes:
        print(f"\n=== Starting training mode {current_mode} ===")
        replace_dims = current_mode
        train_loss_history = []
        val_loss_history = []

        kf = KFold(n_splits=5, shuffle=True, random_state=seed)

        for fold, (train_idx, val_idx) in enumerate(kf.split(triplets_df)):
            print(f"\n=== Processing Fold {fold + 1} ===")
            set_seed_all(seed + fold)

            # Split the training and validation sets
            train_df = triplets_df.iloc[train_idx]
            val_df = triplets_df.iloc[val_idx]

            # Generate negative samples
            train_neg, val_neg = generate_fold_negatives(
                pos_train=train_df[['Drug_ID', 'Gene_ID', 'ADR_ID']].values,
                pos_val=val_df[['Drug_ID', 'Gene_ID', 'ADR_ID']].values,
                drug_pool=[drug_to_idx[d] for d in train_df['DrugBank ID'].unique() if d in drug_to_idx],
                gene_pool=[gene_to_idx[g] for g in train_df['Gene'].unique() if g in gene_to_idx],
                adr_pool=[cui_to_idx[c] for c in train_df['CUI'].unique() if c in cui_to_idx],
                global_exclude=pos_global_set,
                replace_dims=replace_dims,
            )

            train_pos_offset = apply_offsets(train_df[['Drug_ID', 'Gene_ID', 'ADR_ID', 'Label']].values.copy())
            val_pos_offset = apply_offsets(val_df[['Drug_ID', 'Gene_ID', 'ADR_ID', 'Label']].values.copy())
            train_neg_offset = apply_offsets(np.array(train_neg).copy())
            val_neg_offset = apply_offsets(np.array(val_neg).copy())
            train_data = np.concatenate([train_pos_offset, train_neg_offset])
            val_data = np.concatenate([val_pos_offset, val_neg_offset])
            np.random.shuffle(train_data)
            np.random.shuffle(val_data)
            graph = build_hypergraph(train_pos_offset)
            model = CONTEXTOR(
                BioEncoder(
                    dim_drug=drug_fea.shape[-1],
                    dim_gene=gene_fea.shape[-1],
                    dim_adr=adr_fea.shape[-1],
                    encoder_output_dim=128
                ),
                HgnnEncoder(128, 512),
                Decoder((512 // 4) * 3),
                replace_dims=replace_dims
            ).to(device)
            loss_func = torch.nn.BCELoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=L2)

            # Training loop
            best_mrr = 0
            for epoch in range(epochs):
                model.train()
                train(drug_fea, gene_fea, adr_fea, graph, train_data, train_pos_offset)

                # Validation stage
                model.eval()
                with torch.no_grad():
                    val_data_np = np.array(val_data)
                    pred, _, mrr = model(
                        drug_fea, gene_fea, adr_fea, graph,
                        val_data_np[:, 0], val_data_np[:, 1], val_data_np[:, 2],
                        val_pos_offset[:, 0], val_pos_offset[:, 1], val_pos_offset[:, 2]
                    )
                    auc, aupr, _, _ = metrics_graph(val_data_np[:, 3], pred.detach().cpu().numpy())
                    print(
                        'val:',
                        'auc_val:{:.6f},'.format(auc),
                        'aupr_val:{:.6f}'.format(aupr),
                        'MRR:{:.6f}'.format(mrr)
                    )

                    # Update the best model
                    if mrr > best_mrr:
                        best_auc = auc
                        best_aupr = aupr
                        best_mrr = mrr
                        torch.save(model.state_dict(), f'best_model_{"_".join(current_mode)}_{fold + 1}.pth')

            model.load_state_dict(torch.load(f'best_model_{"_".join(current_mode)}_{fold + 1}.pth'))
            test_metrics = test(drug_fea, gene_fea, adr_fea, graph, val_data, val_pos_offset)

            results_filename = 'results.txt'
            with open(results_filename, 'a') as f:
                f.write(
                    f"Mode: {current_mode[0]} | Fold: {fold + 1} | AUC: {test_metrics[0]:.6f} | "
                    f"AUPR: {test_metrics[1]:.6f} | MRR: {test_metrics[2]:.6f}\n"
                )

        # === Mode training finished, clean up memory ===
        del model
        del optimizer
        del loss_func
        torch.cuda.empty_cache()
        gc.collect()
