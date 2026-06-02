def get_configs(dataset, task):

    if dataset == "rel-f1" and task == "driver-dnf":
        model_config = {
            "encoder_layers": 2,
            "gnn_layers": 2,
            "attn_layers": 1,
            "num_heads": 8,
            "channels": 128,
            "aggr": "sum",
        }
        loader_config = {
            "batch_size": 512,
            "num_neighbors": 128,
            "num_layers": 2,
            "subgraph_type": "directional",
        }
        epochs = 20
        return model_config, loader_config, epochs

    if dataset == "rel-f1" and task == "driver-top3":
        model_config = {
            "encoder_layers": 2,
            "gnn_layers": 2,
            "attn_layers": 1,
            "num_heads": 8,
            "channels": 128,
            "aggr": "sum",
        }
        loader_config = {
            "batch_size": 512,
            "num_neighbors": 128,
            "num_layers": 2,
            "subgraph_type": "directional",
        }
        epochs = 20
        return model_config, loader_config, epochs

    if dataset == "rel-f1" and task == "driver-position":
        model_config = {
            "encoder_layers": 4,
            "gnn_layers": 2,
            "attn_layers": 1,
            "num_heads": 8,
            "channels": 128,
            "aggr": "sum",
        }
        loader_config = {
            "batch_size": 512,
            "num_neighbors": 128,
            "num_layers": 2,
            "subgraph_type": "bidirectional",
        }
        epochs = 10
        return model_config, loader_config, epochs

    if dataset == "rel-hm" and task == "user-churn":
        model_config = {
            "encoder_layers": 2,
            "gnn_layers": 2,
            "attn_layers": 1,
            "num_heads": 8,
            "channels": 128,
            "aggr": "sum",
        }
        loader_config = {
            "batch_size": 4096,
            "num_neighbors": 128,
            "num_layers": 2,
            "subgraph_type": "directional",
        }
        epochs = 20
        return model_config, loader_config, epochs

    if dataset == "rel-hm" and task == "item-sales":
        model_config = {
            "encoder_layers": 4,
            "gnn_layers": 2,
            "attn_layers": 1,
            "num_heads": 8,
            "channels": 128,
            "aggr": "sum",
        }
        loader_config = {
            "batch_size": 512,
            "num_neighbors": 128,
            "num_layers": 2,
            "subgraph_type": "directional",
        }
        epochs = 20
        return model_config, loader_config, epochs

    if dataset == "rel-stack" and task == "user-engagement":
        model_config = {
            "encoder_layers": 4,
            "gnn_layers": 2,
            "attn_layers": 1,
            "num_heads": 8,
            "channels": 128,
            "aggr": "sum",
        }
        loader_config = {
            "batch_size": 512,
            "num_neighbors": 128,
            "num_layers": 2,
            "subgraph_type": "directional",
        }
        epochs = 20
        return model_config, loader_config, epochs

    if dataset == "rel-stack" and task == "user-badge":
        model_config = {
            "encoder_layers": 4,
            "gnn_layers": 2,
            "attn_layers": 1,
            "num_heads": 8,
            "channels": 128,
            "aggr": "sum",
        }
        loader_config = {
            "batch_size": 512,
            "num_neighbors": 128,
            "num_layers": 2,
            "subgraph_type": "directional",
        }
        epochs = 20
        return model_config, loader_config, epochs

    if dataset == "rel-stack" and task == "post-votes":
        model_config = {
            "encoder_layers": 2,
            "gnn_layers": 2,
            "attn_layers": 1,
            "num_heads": 8,
            "channels": 128,
            "aggr": "sum",
        }
        loader_config = {
            "batch_size": 512,
            "num_neighbors": 128,
            "num_layers": 2,
            "subgraph_type": "directional",
        }
        epochs = 20
        return model_config, loader_config, epochs

    if dataset == "rel-trial" and task == "study-outcome":
        model_config = {
            "encoder_layers": 4,
            "gnn_layers": 2,
            "attn_layers": 1,
            "num_heads": 8,
            "channels": 256,
            "aggr": "sum",
        }
        loader_config = {
            "batch_size": 512,
            "num_neighbors": 128,
            "num_layers": 2,
            "subgraph_type": "directional",
        }
        epochs = 20
        return model_config, loader_config, epochs

    if dataset == "rel-trial" and task == "study-adverse":
        model_config = {
            "encoder_layers": 4,  # or 0?
            "gnn_layers": 2,
            "attn_layers": 1,
            "num_heads": 8,
            "channels": 128,
            "aggr": "sum",
        }
        loader_config = {
            "batch_size": 512,
            "num_neighbors": 64,
            "num_layers": 2,
            "subgraph_type": "directional",
        }
        epochs = 20
        return model_config, loader_config, epochs

    if dataset == "rel-trial" and task == "site-success":
        model_config = {
            "encoder_layers": 4,
            "gnn_layers": 2,
            "attn_layers": 1,
            "num_heads": 8,
            "channels": 128,
            "aggr": "sum",
        }
        loader_config = {
            "batch_size": 512,
            "num_neighbors": 128,
            "num_layers": 2,
            "subgraph_type": "directional",
        }
        epochs = 20
        return model_config, loader_config, epochs

    if dataset == "rel-event" and task == "user-repeat":
        model_config = {
            "encoder_layers": 0,
            "gnn_layers": 2,
            "attn_layers": 1,
            "num_heads": 8,
            "channels": 128,
            "aggr": "sum",
        }
        loader_config = {
            "batch_size": 512,
            "num_neighbors": 128,
            "num_layers": 2,
            "subgraph_type": "directional",
        }
        epochs = 20
        return model_config, loader_config, epochs

    if dataset == "rel-event" and task == "user-ignore":
        model_config = {
            "encoder_layers": 0,
            "gnn_layers": 2,
            "attn_layers": 1,
            "num_heads": 8,
            "channels": 128,
            "aggr": "sum",
        }
        loader_config = {
            "batch_size": 512,
            "num_neighbors": 128,
            "num_layers": 2,
            "subgraph_type": "directional",
        }
        epochs = 10
        return model_config, loader_config, epochs

    if dataset == "rel-event" and task == "user-attendance":
        model_config = {
            "encoder_layers": 4,
            "gnn_layers": 2,
            "attn_layers": 1,
            "num_heads": 8,
            "channels": 128,
            "aggr": "sum",
        }
        loader_config = {
            "batch_size": 512,
            "num_neighbors": 128,
            "num_layers": 2,
            "subgraph_type": "directional",
        }
        epochs = 20
        return model_config, loader_config, epochs

    if dataset == "rel-amazon" and task == "user-churn":
        model_config = {
            "encoder_layers": 2,
            "gnn_layers": 2,
            "attn_layers": 1,
            "num_heads": 8,
            "channels": 128,
            "aggr": "sum",
        }
        loader_config = {
            "batch_size": 4096,
            "num_neighbors": 128,
            "num_layers": 2,
            "subgraph_type": "directional",
        }
        epochs = 20
        return model_config, loader_config, epochs

    if dataset == "rel-amazon" and task == "item-churn":
        model_config = {
            "encoder_layers": 4,
            "gnn_layers": 2,
            "attn_layers": 1,
            "num_heads": 8,
            "channels": 128,
            "aggr": "sum",
        }
        loader_config = {
            "batch_size": 2048,
            "num_neighbors": 128,
            "num_layers": 2,
            "subgraph_type": "directional",
        }
        epochs = 20
        return model_config, loader_config, epochs

    if dataset == "rel-amazon" and task == "user-ltv":
        model_config = {
            "encoder_layers": 2,
            "gnn_layers": 2,
            "attn_layers": 1,
            "num_heads": 8,
            "channels": 128,
            "aggr": "sum",
        }
        loader_config = {
            "batch_size": 2048,
            "num_neighbors": 128,
            "num_layers": 2,
            "subgraph_type": "bidirectional",
        }
        epochs = 20
        return model_config, loader_config, epochs

    if dataset == "rel-amazon" and task == "item-ltv":
        model_config = {
            "encoder_layers": 2,
            "gnn_layers": 2,
            "attn_layers": 1,
            "num_heads": 8,
            "channels": 128,
            "aggr": "sum",
        }
        loader_config = {
            "batch_size": 2048,
            "num_neighbors": 128,
            "num_layers": 2,
            "subgraph_type": "directional",
        }
        epochs = 20
        return model_config, loader_config, epochs

    raise ValueError(
        f"Unsupported combination of dataset='{dataset}' and task='{task}'."
    )
