

DeepSurv_params = {'batch_norm' : False, 'dropout' : 0.1, 'learning_rate' : 0.001, 'batch_size' : 256,
    'out_features' : 1}

DeepHit_params = {'batch_norm' : False, 'dropout' : 0.1, 'learning_rate' : 0.001, 'batch_size' : 256,
    'out_features' : 1, 'alpha' : 0.2, 'sigma' : 0.1, 'num_durations' : 100}

Nnet_params = {'batch_norm' : False, 'dropout' : 0.1, 'learning_rate' : 0.001, 'batch_size' : 256,
    'out_features' : 1, 'num_durations' : 100}

epochs = 100

def filter_flchain(data):
    data_in = data[data['sample.yr'].isin([1,2,3,4,5])]
    data_out = data[~data['sample.yr'].isin([1,2,3,4,5])]
    return data_in, data_out

def filter_support(data):
    data_in = data[data['num.co'] <= 3]
    data_out = data[data['num.co'] > 3]
    return data_in, data_out

def filter_seer(data):
    data_in = data[((data['T Stage_T1'] == 1) | (data['T Stage_T2'] == 1))]
    data_out = data[~((data['T Stage_T1'] == 1) | (data['T Stage_T2'] == 1))]
    return data_in, data_out

targets = {'T Stage': filter_seer, 'sample.yr': filter_flchain, 'num.co': filter_support}
nn_nodes = {'Large' : [64, 64, 64], 'Small' : [32, 32]}
NN_Size = "Large"

mitigations = ['Plain', 'Oversample', 'Remove']
plain_models = ['DeepSurv', 'DeepHit', 'NnetSurv']


