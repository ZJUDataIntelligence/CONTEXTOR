import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HypergraphConv
from Utils.Tools2 import *
from Utils.utils_ import *

# Constants
EPS = 1e-15
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


class QueryEncoder(nn.Module):
    """
    Query encoder that maps an incomplete triplet into a query vector z_q.

    For example, for the link prediction query (drug, ?, adr), the module
    takes the embeddings of the drug and ADR and outputs a query vector.
    """

    def __init__(self, embed_dim: int, cond_dim: int):
        """
        Initialize the query encoder.

        Args:
            embed_dim: Dimension of the input entity embeddings.
            cond_dim: Dimension of the output query vector.
        """
        super(QueryEncoder, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, cond_dim)
        )
        self._reset_parameters()

    def _reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, e1_embs: torch.Tensor, e3_embs: torch.Tensor) -> torch.Tensor:
        # Concatenate the two query-side entity embeddings.
        query_input = torch.cat([e1_embs, e3_embs], dim=1)
        # Produce the query vector with the MLP.
        return self.mlp(query_input)


class Asymmetric_Conditional_Modulation(nn.Module):
    def __init__(self, embed_dim, cond_dim, ln=True):
        super().__init__()
        self.gamma = nn.Linear(cond_dim, embed_dim)
        self.beta = nn.Linear(cond_dim, embed_dim)
        self.ln = nn.LayerNorm(embed_dim) if ln else nn.Identity()
        self.reset()

    def reset(self):
        for m in [self.gamma, self.beta]:
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, h, z_q):
        # h: [B, B, E], z_q: [B, C]
        gamma_term = torch.sigmoid(self.gamma(z_q).unsqueeze(1))  # [B, 1, E]
        beta_term = self.beta(z_q).unsqueeze(1)  # [B, 1, E]
        out = gamma_term * h + beta_term
        out = self.ln(out)
        return out + h  # residual


class Query_Conditioned_Encoders(nn.Module):
    def __init__(self, embed_dim, cond_dim, num_layers=3, ln=True):
        super().__init__()
        self.layers = nn.ModuleList([
            Asymmetric_Conditional_Modulation(embed_dim, cond_dim, ln=ln) for _ in range(num_layers)
        ])
        self.proj = nn.Linear(embed_dim, cond_dim)  # Project to cond_dim for similarity scoring with z_q.
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, candidate_embs, query_vectors_zq):
        # candidate_embs: [B, E], query_vectors_zq: [B, C]
        B, E = candidate_embs.shape
        h = candidate_embs.unsqueeze(0).expand(B, -1, -1)  # [B, B, E]

        for layer in self.layers:
            h = layer(h, query_vectors_zq)  # Multi-layer conditional modulation

        return self.proj(h)  # [B, B, C]


def integrate_cl(
        model,
        query_part1_ids: torch.Tensor,
        query_part2_ids: torch.Tensor,
        answer_ids: torch.Tensor,
        entity_embeddings: torch.Tensor,
        temperature: float = 0.07
) -> torch.Tensor:
    """
    Perform fully vectorized query-conditioned contrastive learning.

    Args:
        model: Main model containing the query encoder and conditional encoder.
        query_part1_ids: IDs of the first query-side entities.
        query_part2_ids: IDs of the second query-side entities.
        answer_ids: Ground-truth answer entity IDs.
        entity_embeddings: Embedding tensor for all entities.
        temperature: Temperature used in the InfoNCE loss.

    Returns:
        The contrastive loss value.
    """
    batch_size = len(query_part1_ids)
    if batch_size == 0:
        return torch.tensor(0.0, device=entity_embeddings.device)

    # 1. Encode queries into z_q vectors.
    query_e1_embs = entity_embeddings[query_part1_ids]
    query_e3_embs = entity_embeddings[query_part2_ids]
    query_vectors_zq = model.query_encoder(query_e1_embs, query_e3_embs)

    # 2. Build the in-batch candidate set using the batch answers.
    candidate_embs = entity_embeddings[answer_ids]

    # 3. Generate conditional embeddings for all (query, candidate) pairs.
    conditional_embs = model.conditional_entity_encoder(candidate_embs, query_vectors_zq)

    # 4. Compute the score matrix in batch.
    query_vectors_zq = F.normalize(query_vectors_zq, p=2, dim=1)
    conditional_embs = F.normalize(conditional_embs, p=2, dim=2)
    score_matrix = torch.einsum("bd,bjd->bj", query_vectors_zq, conditional_embs)

    # 5. Compute the InfoNCE loss.
    scaled_scores = score_matrix / temperature
    targets = torch.arange(batch_size, device=entity_embeddings.device)
    loss = F.cross_entropy(scaled_scores, targets)

    return loss


class HgnnEncoder(nn.Module):
    """Hypergraph neural network encoder."""

    def __init__(self, in_channels, dim_1):
        super(HgnnEncoder, self).__init__()
        # Hypergraph convolution layers
        self.conv1 = HypergraphConv(in_channels, dim_1)
        self.conv2 = HypergraphConv(dim_1, dim_1 // 2)
        self.conv3 = HypergraphConv(dim_1 // 2, dim_1 // 4)

        self.reset_parameters()

    def reset_parameters(self):
        """Initialize model parameters."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, edge):
        # conv1
        x_res = self.conv1(x, edge)
        x = torch.relu(x_res)
        # conv2
        x_res = self.conv2(x, edge)
        x = torch.relu(x_res)
        # conv3
        x_res = self.conv3(x, edge)
        x = torch.relu(x_res)

        return x


class BioEncoder(nn.Module):
    """Encoder for biological feature inputs."""

    def __init__(self, dim_drug, dim_gene, dim_adr, encoder_output_dim):
        super(BioEncoder, self).__init__()

        self.fc_drug = nn.Linear(dim_drug, encoder_output_dim)
        self.bn_drug = nn.BatchNorm1d(encoder_output_dim)

        self.fc_gene = nn.Linear(dim_gene, encoder_output_dim)
        self.bn_gene = nn.BatchNorm1d(encoder_output_dim)

        self.fc_adr = nn.Linear(dim_adr, encoder_output_dim)
        self.bn_adr = nn.BatchNorm1d(encoder_output_dim)

        self.act = nn.ReLU()
        self.reset_parameters()

    def reset_parameters(self):
        """Initialize model parameters."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, drug_feature, gene_feature, adr_feature):
        x_drug = self.act(self.bn_drug(self.fc_drug(drug_feature)))
        x_gene = self.act(self.bn_gene(self.fc_gene(gene_feature)))
        x_adr = self.act(self.bn_adr(self.fc_adr(adr_feature)))
        return x_drug, x_gene, x_adr


class Decoder(nn.Module):
    """Triplet decoder."""

    def __init__(self, decoder_input_dim):
        super(Decoder, self).__init__()
        self.fc1 = nn.Linear(decoder_input_dim, decoder_input_dim // 2)
        self.batch_norm1 = nn.BatchNorm1d(decoder_input_dim // 2)
        self.fc2 = nn.Linear(decoder_input_dim // 2, decoder_input_dim // 4)
        self.batch_norm2 = nn.BatchNorm1d(decoder_input_dim // 4)
        self.fc3 = nn.Linear(decoder_input_dim // 4, 1)
        self.dropout = nn.Dropout(0.4)
        self.act = nn.ReLU()
        self.reset_parameters()

    def reset_parameters(self):
        """Initialize model parameters."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, graph_embed, drug_id, gene_id, adr_id):
        concatenated_features = torch.cat(
            (graph_embed[drug_id, :], graph_embed[gene_id, :], graph_embed[adr_id, :]),
            dim=1
        )
        x = self.act(self.fc1(concatenated_features))
        x = self.batch_norm1(x)
        x = self.dropout(x)
        x = self.act(self.fc2(x))
        x = self.batch_norm2(x)
        x = self.dropout(x)
        x = self.fc3(x)
        return torch.sigmoid(x.squeeze(dim=1))


class CONTEXTOR(torch.nn.Module):
    """Hypergraph neural network model."""

    def __init__(self, bio_encoder, graph_encoder, decoder, tau=0.07, replace_dims=None):
        super(CONTEXTOR, self).__init__()
        self.bio_encoder = bio_encoder
        self.graph_encoder = graph_encoder
        self.decoder = decoder
        self.replace_dims = replace_dims if replace_dims else []

        graph_embed_dim = 512 // 4
        cond_dim = graph_embed_dim // 2
        self.query_encoder = QueryEncoder(graph_embed_dim, cond_dim).to(device)
        self.conditional_entity_encoder = Query_Conditioned_Encoders(
            embed_dim=graph_embed_dim,
            cond_dim=cond_dim,
            num_layers=2,
            ln=False
        ).to(device)
        self.reset_parameters()

    def reset_parameters(self):
        reset(self.bio_encoder)
        reset(self.graph_encoder)
        reset(self.decoder)

    def forward(self, drug_feature, gene_feature, adr_feature, edge_pos, drug_id, gene_id, adr_id, pos_drugid,
                pos_geneid, pos_adrid):

        x_dru, x_gene, x_adr = self.bio_encoder(drug_feature, gene_feature, adr_feature)
        embed = torch.cat((x_dru, x_gene, x_adr), 0)
        graph_embed_pos = self.graph_encoder(embed, edge_pos)
        res = self.decoder(graph_embed_pos, drug_id, gene_id, adr_id)

        CL_loss = torch.tensor(0.0, device=device)

        def cl_loss_for(query_head_ids, query_tail_ids, answer_ids):
            return integrate_cl(
                self, query_head_ids, query_tail_ids, answer_ids, entity_embeddings=embed, temperature=0.2
            )

        loss_gene = cl_loss_for(pos_drugid, pos_adrid, pos_geneid)
        loss_drug = cl_loss_for(pos_geneid, pos_adrid, pos_drugid)
        loss_adr = cl_loss_for(pos_drugid, pos_geneid, pos_adrid)
        CL_loss = (loss_gene + loss_drug + loss_adr) / 3

        mrr = compute_mrr(
            decoder=self.decoder,
            graph_embed=graph_embed_pos,
            replace_dims=self.replace_dims,
            pos_drugid=pos_drugid,
            pos_geneid=pos_geneid,
            pos_adrid=pos_adrid,
            num_drugs=len(x_dru),
            num_genes=len(x_gene),
            num_adrs=len(x_adr),
        )

        return res, CL_loss, mrr
