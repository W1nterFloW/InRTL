# InRTL Release Package

This release package contains cleaned code for InRTL on RelBench and SJTUTables.

## Structure
- `RTL/InRTL`: main InRTL implementation for RelBench experiments.
- `RTL/Sjtutables_InRTL`: SJTUTables implementation.
  - shared `graph_attn.py`
  - dataset scripts:
    - `tml1m/gnn-linear.py`
    - `tlf2k/gnn-linear.py`
    - `tacm12k/gnn-linear.py`

## Environment
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r RTL/InRTL/requirements.txt
```

## Run SJTUTables
```bash
# TML1M
cd RTL/Sjtutables_InRTL/tml1m
python gnn-linear.py --epochs 200 --lr 1e-4 --wd 1e-4

# TLF2K
cd ../tlf2k
python gnn-linear.py --epochs 200 --lr 1e-4 --wd 1e-4

# TACM12K
cd ../tacm12k
python gnn-linear.py --epochs 100 --lr 1e-3 --wd 5e-4
```

## Run RelBench (InRTL)
```bash
cd RTL/InRTL/codes
python main.py --dataset rel-f1 --task driver-top3 --epochs 12 --batch_size 512 --seed 42
```

Main options in `main.py` include:
- `--dataset` (e.g., `rel-f1`, `rel-event`, `rel-hm`, `rel-stack`, `rel-amazon`, `rel-avito`, `rel-trial`)
- `--task`
- `--aggr` (`sum`/`mean`/`max`)
- `--gnn_layers`, `--attn_layers`, `--channels`
- `--num_neighbors`, `--temporal_strategy`, `--max_steps_per_epoch`

## Notes
- Raw benchmark data are not bundled in this release package.
- Please follow the official benchmark licenses and data preparation procedures.
