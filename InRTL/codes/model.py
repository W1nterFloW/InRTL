from typing import Any, Dict, List

import torch
from torch import Tensor
from torch.nn import Embedding, ModuleDict
from torch_frame.data.stats import StatType
from torch_geometric.data import HeteroData
from torch_geometric.nn import MLP
from torch_geometric.typing import NodeType

from relbench.base import TaskType
from relbench.modeling.nn import HeteroEncoder, HeteroGraphSAGE, HeteroTemporalEncoder
from col_aware_model import ColAwareModel

from graph_attn import LinearAttentionEncoder

def calculate_nodes(batch_dict):
    num_nodes = 0
    for k, v in batch_dict.items():
        num_nodes += v.num_rows
    return num_nodes

class Model(torch.nn.Module):

    def __init__(
        self,
        data: HeteroData,
        col_stats_dict: Dict[str, Dict[str, Dict[StatType, Any]]],
        encoder_layers: int,
        gnn_layers: int,
        attn_layers: int,
        num_heads: int,
        task_type: TaskType,
        channels: int,
        out_channels: int,
        aggr: str,
        norm: str,
        # List of node types to add shallow embeddings to input
        shallow_list: List[NodeType] = [],
        # ID awareness
        id_awareness: bool = False,
    ):
        super().__init__()

        self.encoder = HeteroEncoder(
            channels=channels,
            node_to_col_names_dict={
                node_type: data[node_type].tf.col_names_dict
                for node_type in data.node_types
            },
            node_to_col_stats=col_stats_dict,
            torch_frame_model_cls=ColAwareModel,
            torch_frame_model_kwargs= {
            "channels": 128,
            "num_layers": encoder_layers,
        },
        )
        self.alpha = torch.nn.Parameter(torch.tensor(0.8))

        self.temporal_encoder = HeteroTemporalEncoder(
            node_types=[
                node_type for node_type in data.node_types if "time" in data[node_type]
            ],
            channels=channels,
        )
        self.gnn = HeteroGraphSAGE(
            node_types=data.node_types,
            edge_types=data.edge_types,
            channels=channels,
            aggr=aggr,
            num_layers=gnn_layers,
        )
        # if task_type == TaskType.REGRESSION:
        #     self.head = torch.nn.Sequential(
        #         torch.nn.Linear(channels, out_channels),
        #         torch.nn.GELU(),
        #         torch.nn.Linear(out_channels, out_channels),
        #     )
        # else:
        self.head = MLP(
            channels,
            out_channels=out_channels,
            norm=norm,
            num_layers=1,
        )
        self.embedding_dict = ModuleDict(
            {
                node: Embedding(data.num_nodes_dict[node], channels)
                for node in shallow_list
            }
        )

        
        self.attns = torch.nn.ModuleList([
            LinearAttentionEncoder(
                channels, 
                channels, 
                num_heads=num_heads, 
                num_layers=attn_layers
            ) for _ in data.node_types
        ])

        self.id_awareness_emb = None
        if id_awareness:
            self.id_awareness_emb = torch.nn.Embedding(1, channels)
        self.reset_parameters()

    def reset_parameters(self):
        self.encoder.reset_parameters()
        self.temporal_encoder.reset_parameters()
        for attn in self.attns:
            attn.reset_parameters()
        self.gnn.reset_parameters()
        # if isinstance(self.head, torch.nn.Sequential):
        #     for layer in self.head:
        #         if hasattr(layer, 'reset_parameters'):
        #             layer.reset_parameters()
        # else:
        self.head.reset_parameters()
        for embedding in self.embedding_dict.values():
            torch.nn.init.normal_(embedding.weight, std=0.1)
        if self.id_awareness_emb is not None:
            self.id_awareness_emb.reset_parameters()

    def forward(
        self,
        batch: HeteroData,
        entity_table: NodeType,
    ) -> Tensor:
        seed_time = batch[entity_table].seed_time

        x_dict = self.encoder(batch.tf_dict)

        rel_time_dict = self.temporal_encoder(
            seed_time, batch.time_dict, batch.batch_dict
        )

        for node_type, rel_time in rel_time_dict.items():
            x_dict[node_type] = x_dict[node_type] + rel_time

        for node_type, embedding in self.embedding_dict.items():
            x_dict[node_type] = x_dict[node_type] + embedding(batch[node_type].n_id)
        
        x_dict2 = self.gnn(
            x_dict,
            batch.edge_index_dict,
        )
        # return self.head(x_dict2[entity_table][: seed_time.size(0)])
        
        x_dict3 = {}
        for i, (name, x) in enumerate(x_dict.items()):
            attn = self.attns[i]
            x_attn = attn(x)
            x_dict3[name] = x_attn

        
        x_dict4 = {}
        for i, (name, x) in enumerate(x_dict.items()):

            x_dict4[name] = self.alpha*x_dict2[name] + (1-self.alpha)*x_dict3[name]

        return self.head(x_dict4[entity_table][: seed_time.size(0)])

    def forward_dst_readout(
        self,
        batch: HeteroData,
        entity_table: NodeType,
        dst_table: NodeType,
    ) -> Tensor:
        if self.id_awareness_emb is None:
            raise RuntimeError(
                "id_awareness must be set True to use forward_dst_readout"
            )
        seed_time = batch[entity_table].seed_time
        x_dict = self.encoder(batch.tf_dict)
        # Add ID-awareness to the root node
        x_dict[entity_table][: seed_time.size(0)] += self.id_awareness_emb.weight

        rel_time_dict = self.temporal_encoder(
            seed_time, batch.time_dict, batch.batch_dict
        )

        for node_type, rel_time in rel_time_dict.items():
            x_dict[node_type] = x_dict[node_type] + rel_time

        for node_type, embedding in self.embedding_dict.items():
            x_dict[node_type] = x_dict[node_type] + embedding(batch[node_type].n_id)

        x_dict = self.gnn(
            x_dict,
            batch.edge_index_dict,
        )

        return self.head(x_dict[dst_table])
