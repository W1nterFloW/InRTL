# The BRIDGE method from the "rLLM: Relational Table Learning with LLMs" paper.
# ArXiv: https://arxiv.org/abs/2407.20157

# Datasets  TACM12K
# Acc       0.293

import time
import argparse
import sys
import os.path as osp
from pathlib import Path

import torch
import torch.nn.functional as F


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rllm.datasets import TACM12KDataset
from rllm.transforms.graph_transforms import GCNTransform
from rllm.transforms.table_transforms import TabTransformerTransform
from rllm.nn.conv.graph_conv import GCNConv
from rllm.nn.conv.table_conv import TabTransformerConv
from rllm.nn.models import BRIDGE, TableEncoder, GraphEncoder
from rllm.examples.bridge.utils import build_homo_graph, reorder_ids

from graph_attn import GNNWithLinearAttention


parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
parser.add_argument("--wd", type=float, default=5e-4, help="Weight decay")
args = parser.parse_args()

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load dataset
path = osp.join(osp.dirname(osp.realpath(__file__)), "./", "data")
dataset = TACM12KDataset(cached_dir=path, force_reload=True)

# Get the required data
(
    papers_table,
    authors_table,
    citations_table,
    _,
    paper_embeddings,
    _,
) = dataset.data_list
emb_size = paper_embeddings.size(1)
target_table = papers_table.to(device)
y = papers_table.y.long().to(device)

paper_embeddings = torch.load("paper_embeddings.pt", weights_only=False)

paper_embeddings = paper_embeddings.to(device)
x = paper_embeddings
print(x.shape)
print(len(target_table))


# Build graph
graph = build_homo_graph(
    relation_df=citations_table.df,
    n_all=len(papers_table),
).to(device)

# Transform data
table_transform = TabTransformerTransform(
    out_dim=emb_size, metadata=target_table.metadata
)
target_table = table_transform(data=target_table)
graph_transform = GCNTransform()
adj = graph_transform(data=graph).adj

# Split data
train_mask, val_mask, test_mask = (
    target_table.train_mask,
    target_table.val_mask,
    target_table.test_mask,
)

# # Set up model and optimizer
# t_encoder = TableEncoder(
#     in_dim=emb_size,
#     out_dim=emb_size,
#     table_conv=TabTransformerConv,
#     metadata=target_table.metadata,
# )
model = GraphEncoder(
    in_dim=emb_size,
    out_dim=target_table.num_classes,
    graph_conv=GCNConv,
).to(device)
# Set up model and optimizer
model = GNNWithLinearAttention(
    in_channels=384,
    hidden_channels=384,
    gnn_num_layers=2,
    attn_num_heads=8,
    attn_dropout=0.5,
    gnn_dropout=0.5,
    out_channels=target_table.num_classes,
    aggegate="add",
    use_orig_x=False,
).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=args.lr,
    weight_decay=args.wd,
)


def train() -> float:
    model.train()
    optimizer.zero_grad()
    logits = model(x, adj)[:12499]
    loss = F.cross_entropy(logits[train_mask].squeeze(), y[train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def test():
    model.eval()
    logits = model(x, adj)[:12499]
    preds = logits.argmax(dim=1)

    accs = []
    for mask in [train_mask, val_mask, test_mask]:
        correct = float(preds[mask].eq(y[mask]).sum().item())
        accs.append(correct / int(mask.sum()))
    return accs


start_time = time.time()
best_val_acc = best_test_acc = 0
for epoch in range(1, args.epochs + 1):
    train_loss = train()
    train_acc, val_acc, test_acc = test()
    print(
        f"Epoch: [{epoch}/{args.epochs}]"
        f"Loss: {train_loss:.4f} train_acc: {train_acc:.4f} "
        f"val_acc: {val_acc:.4f} test_acc: {test_acc:.4f} "
    )
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_test_acc = test_acc

print(f"Total Time: {time.time() - start_time:.4f}s")
print(
    "BRIDGE result: "
    f"Best Val acc: {best_val_acc:.4f}, "
    f"Best Test acc: {best_test_acc:.4f}"
)
