def get_configs(dataset, task):

    if dataset == 'rel-f1' and task == 'driver-dnf':
        model_config = {
            'encoder_layers': 2,
            'gnn_layers': 2,
            'attn_layers': 1,
            'num_heads': 8,
            'channels': 128,
            'aggr': 'sum',
        }
        loader_config = {
            'batch_size': 512,
            'num_neighbors': 128,
            'num_layers': 2,
            'subgraph_type': 'directional',
        }
        epochs = 20
        return model_config, loader_config, epochs
    
    if dataset == 'rel-f1' and task == 'driver-top3':
        model_config = {
            'encoder_layers': 2,
            'gnn_layers': 2,
            'attn_layers': 1,
            'num_heads': 8,
            'channels': 128,
            'aggr': 'sum',
        }
        loader_config = {
            'batch_size': 512,
            'num_neighbors': 128,
            'num_layers': 2,
            'subgraph_type': 'directional',
        }
        epochs = 10
        return model_config, loader_config, epochs

    if dataset == 'rel-f1' and task == 'driver-position':
        model_config = {
            'encoder_layers': 4,
            'gnn_layers': 2,
            'attn_layers': 1,
            'num_heads': 8,
            'channels': 128,
            'aggr': 'sum',
        }
        loader_config = {
            'batch_size': 512,
            'num_neighbors': 128,
            'num_layers': 2,
            'subgraph_type': 'bidirectional',
        }
        epochs = 15
        return model_config, loader_config, epochs
    
    raise ValueError(f"Unsupported combination of dataset='{dataset}' and task='{task}'.")
