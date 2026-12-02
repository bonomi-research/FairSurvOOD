
import torch
import numpy as np
from skdim.id import TLE


# Define a hook to extract activations from the last layer
activations = {}
def get_activation(name):
    def hook(model, input, output):
        activations[name] = output.detach()
    return hook

def get_manifold_represenation(model_net, input_data):
    layers = list(model_net.children())[0]
    last_layer = layers[-2]
    last_layer.register_forward_hook(get_activation('last_layer'))

    # Forward pass through the model
    with torch.no_grad():
        _ = model_net(torch.from_numpy(input_data))

    # Extract the manifold representation
    manifold_representation = activations['last_layer']

    manifold_representation = manifold_representation.detach().cpu().numpy()

    return manifold_representation

def get_manifold_metrics(model_net, input_data, metric='intrinsic_dim'):

    manifold_representation = get_manifold_represenation(model_net, input_data)

    if metric =='intrinsic_dim':
        dim_estimator = TLE()
        intrinsic_dim = dim_estimator.fit(manifold_representation).dimension_

        manifold_metrics = {'intrinsic_dim': intrinsic_dim}

    elif metric == 'intrinsic_dim_cov':

        intrinsic_dim = ((np.trace(np.dot(manifold_representation.T, manifold_representation))) ** 2 /
                         np.trace(np.dot(manifold_representation.T, manifold_representation) ** 2))

        manifold_metrics = {'intrinsic_dim': intrinsic_dim}

    return manifold_metrics

def group_manifold_metrics(unique_groups, model_net, input_data, metric='intrinsic_dim'):
    '''
    Compute manifold metrics for each group
    :param unique_groups:
    :param model_net:
    :param input_data:
    :return:
    '''

    metrics = list()
    for g in unique_groups:
        input_data_g = input_data[unique_groups[g]]
        manifold_g = get_manifold_metrics(model_net, input_data_g, metric)
        manifold_g['SensitiveGroup'] = g
        metrics.append(manifold_g)

    return metrics

