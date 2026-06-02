# The BRIDGE method from the "rLLM: Relational Table Learning with LLMs" paper.
# ArXiv: https://arxiv.org/abs/2407.20157

# Datasets  TLF2K
# Acc       0.471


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

from rllm.datasets import TLF2KDataset
from rllm.transforms.graph_transforms import GCNTransform
from rllm.transforms.table_transforms import TabTransformerTransform
from rllm.nn.conv.graph_conv import GCNConv
from rllm.nn.conv.table_conv import TabTransformerConv
from rllm.nn.models import BRIDGE, TableEncoder, GraphEncoder
from rllm.examples.bridge.utils import build_homo_graph, reorder_ids

from graph_attn import GNNWithLinearAttention

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=200, help="Training epochs")
parser.add_argument("--lr", type=float, default=0.0001, help="Learning rate")
parser.add_argument("--wd", type=float, default=1e-4, help="Weight decay")
args = parser.parse_args()

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load data
path = osp.join(osp.dirname(osp.realpath(__file__)), ".", "data")
dataset = TLF2KDataset(cached_dir=path, force_reload=True)

# Get the required data
artist_table, ua_table, _ = dataset.data_list
emb_size = 384  # Dataset lacks embeddings, so manually set emb_size to 384 for consistency with other examples.

artist_size = len(artist_table)
user_size = ua_table.df["userID"].max()
target_table = artist_table.to(device)
y = artist_table.y.long().to(device)
user_embeddings = torch.randn((user_size, emb_size))

ordered_ua = reorder_ids(
    relation_df=ua_table.df,
    src_col_name="artistID",
    tgt_col_name="userID",
    n_src=artist_size,
)

artist_embeddings = torch.load("artist_embeddings.pt", weights_only=False)
# user_embeddings = torch.load("user_embeddings.pt", weights_only=False)

x = torch.cat([artist_embeddings, user_embeddings], dim=0)
x = x.to(device)
print(x.shape)

# Build graph
graph = build_homo_graph(
    relation_df=ordered_ua,
    n_all=artist_size + user_size,
).to(device)

# Transform data
table_transform = TabTransformerTransform(
    out_dim=emb_size, metadata=target_table.metadata
)
target_table = table_transform(target_table)
graph_transform = GCNTransform()
adj = graph_transform(graph).adj
print(adj)

# Split data
train_mask, val_mask, test_mask = (
    artist_table.train_mask,
    artist_table.val_mask,
    artist_table.test_mask,
)

# Set up model and optimizer
model = GNNWithLinearAttention(
    in_channels=384,
    hidden_channels=384,
    gnn_num_layers=2,
    out_channels=target_table.num_classes,
    aggegate='add',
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
    logits = model(
        x, adj
    )[:9047]
    loss = F.cross_entropy(logits[train_mask].squeeze(), y[train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def test():
    model.eval()
    logits = model(
        x, adj
    )[:9047]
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
