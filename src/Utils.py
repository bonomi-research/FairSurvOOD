import pandas as pd
from pycox.evaluation import EvalSurv
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from sklearn_pandas import DataFrameMapper
import numpy as np
import Params

def fill_na(data, categorical, numerical):

    for col in numerical:                   #replace with mean
        mean_c = data[col].mean()
        data[col].fillna(mean_c, inplace=True)

    for col in categorical:                 #replace with most frequent
        data[col].fillna(data[col].mode()[0], inplace=True)

    return data


def load_dataset(name, data_path):
    data = None
    categorical = list()
    numerical = list()
    time = None
    status = None


    if name == 'flchain':

        data = pd.read_csv(data_path)
        data = (data
              .loc[lambda x: x['creatinine'].isna() == False]
              .reset_index(drop=True))

        categorical = ['sex', 'sample.yr', 'flc.grp']
        numerical = data.columns.drop(categorical).tolist()
        for col in categorical:
            data[col] = data[col].astype('category')
        for col in numerical:
            data[col] = data[col].astype('float32')

        time = 'time'
        status = 'status'

    elif name == 'support':
        '''
        processing SUPPORT Data  
        '''

        dzs = ['CHF', 'Cirrhosis', 'Colon Cancer', 'Coma',
                     'COPD', 'Lung Cancer', 'MOSF']


        data = pd.read_csv(data_path)
        data = data[['age', 'sex', 'race', 'num.co', 'diabetes',
         'dementia', 'ca', 'meanbp', 'hrt', 'resp', 'temp', 'wblc',
                     'sod', 'crea', 'edu', 'd.time', 'death', 'dzgroup',
                     'pafi', 'alb', 'bili', 'ph', 'adlsc', 'hday',
                     'sps', 'aps', 'avtisst', 'income' ]]


        data = data.rename(columns={"d.time": "time"})

        for dz in dzs:
            data['dzgroup'+dz.replace(" ", "")] = data['dzgroup'].str.contains(dz).astype(int)

        data = pd.get_dummies(data, columns=['income'])

        data = data.drop(['dzgroup'], axis=1)
        data['sex'] = data['sex'].replace({'male': 1, 'female': 0})
        data['race'] = data['race'].replace({'white': 1}).apply(lambda x: 0 if x != 1 else 1)
        data['ca'] = data['ca'].replace({'no': 0}).apply(lambda x: 1 if x != 0 else 0)

        categorical = ['sex', 'race']
        numerical = data.columns.drop(categorical).tolist()
        for col in categorical:
            data[col] = data[col].astype('category')
        for col in numerical:
            data[col] = data[col].astype('float32')

        time = 'time'
        status = 'death'
        data = fill_na(data, categorical, numerical)

    elif name == 'SEER_Breast':

        data = pd.read_csv(data_path)
        data = data.loc[:, ~data.columns.str.contains('^Unnamed')]
        data.rename(columns={"Age": "age", "Race ": "race", 'T Stage ': 'T Stage', "Survival Months": "time"}, inplace=True)
        data = data[data['age'] >= 18]
        data['race'] = data['race'].replace({'White': 1}).apply(lambda x: 0 if x != 1 else 1)

        data['Estrogen Status'] = data['Estrogen Status'].replace({'Positive': 1}).apply(lambda x: 0 if x != 1 else 1)
        data['Progesterone Status'] = data['Progesterone Status'].replace({'Positive': 1}).apply(lambda x: 0 if x != 1 else 1)
        data['Status'] = data['Status'].replace({'Dead': 1}).apply(lambda x: 0 if x != 1 else 1)

        one_hot_cols = ['Marital Status', 'T Stage', 'N Stage', '6th Stage', 'A Stage', 'Grade']

        data = pd.get_dummies(data, columns=one_hot_cols, drop_first=False, dtype=int)
        categorical = ['race']
        numerical = data.columns.drop(categorical).tolist()
        for col in categorical:
            data[col] = data[col].astype('category')
        for col in numerical:
            data[col] = data[col].astype('float32')

        data = fill_na(data, categorical, numerical)

        time = 'time'
        status = 'Status'

    data[time] = data[time].astype('int')
    data[status] = data[status].astype('int')

    return data, categorical, numerical, time, status


def divide_into_groups(x, index_protected_attribute):
    '''
    divide by protected attribute
    :param x:
    :param index_protected_attribute:
    :return:
    '''
    groups_attribute = dict()
    df = pd.DataFrame(x)

    groups_attribute['1'] = df[df.iloc[:, index_protected_attribute] == 1].index.values.tolist()
    groups_attribute['0'] = df[df.iloc[:, index_protected_attribute] == 0].index.values.tolist()

    return groups_attribute


def get_index_protected_attribute(cols_leave, cols_standardize, protected_attributes):
    index_protected_attributes = list()
    tot_cols = cols_standardize + cols_leave

    for protected_attribute in protected_attributes:
        index = tot_cols.index(protected_attribute)
        index_protected_attributes.append((index, protected_attribute))

    return index_protected_attributes

def scale_data(train_data, test_data, val_data, cols_leave, cols_standardize, col_time, col_status, protected_attributes, max_time=None):


    index_protected_attributes = list()
    standardize = [([col], StandardScaler()) for col in cols_standardize]
    leave = [(col, None) for col in cols_leave]
    tot_cols = cols_standardize + cols_leave
    x_mapper = DataFrameMapper(standardize+leave)

    for protected_attribute in protected_attributes:
        index = tot_cols.index(protected_attribute)
        index_protected_attributes.append((index, protected_attribute))

    x_train = x_mapper.fit_transform(train_data).astype('float32')
    get_target = lambda df: (df[col_time].values, df[col_status].values)
    y_train = get_target(train_data)

    x_test = x_mapper.transform(test_data).astype('float32')
    y_test = get_target(test_data)

    x_val = x_mapper.transform(val_data).astype('float32')
    y_val = get_target(val_data)

    # scaling the max time
    if max_time is not None:
        time_minmax = MinMaxScaler(feature_range = (1,max_time))
        time_train = time_minmax.fit_transform(np.reshape(y_train[0],(-1,1)))

        time_test = time_minmax.transform(np.reshape(y_test[0],(-1,1)))

        time_train = time_train.reshape(-1)
        time_test = time_test.reshape(-1)
        for i in range(len(time_train)):
          y_train[0][i] = int(time_train[i])

        for i in range(len(time_test)):
          y_test[0][i] = int(time_test[i])

    else:
        max_time = int(max(np.max(y_train[0]),np.max(y_test[0]), np.max(y_val[0])))+1

    return x_train, y_train, x_test, y_test, x_val, y_val, max_time, index_protected_attributes

def get_utility_measure(surv_df, y_test, max_time):
    '''
    Get utility measures
    :param surv:
    :param y_test:
    :param max_time:
    :return:
    '''

    durations_test = y_test[0]
    events_test = y_test[1]

    ev = EvalSurv(surv_df, durations_test, events_test, censor_surv='km')
    concordance = ev.concordance_td()
    time_grid = np.linspace(durations_test.min(), durations_test.max(), max_time)
    brier_score = ev.integrated_brier_score(time_grid)

    return concordance, brier_score


def _split_by_target(data, protect_attribute, num_test, num_train, col_attribute, n=1000,  sample='OOD'):

    data_in, data_out = Params.targets[col_attribute](data)

    if sample != 'OOD':
        sample_data = data_in.sample(n=n)
        data_test = (
            sample_data.groupby(protect_attribute, group_keys=False)
            .apply(lambda x: x.sample(min(len(x), int(num_test / 2))), include_groups=True)
        )
        # data_test = sample_data.sample(frac=size)
        data_train = sample_data.drop(data_test.index)

    else:

        data_test = (
            data_out.groupby(protect_attribute, group_keys=False)
            .apply(lambda x: x.sample(min(len(x), int(num_test / 2))), include_groups=True)
        )

        # data_test = data_above.sample(n=num_test).reset_index(drop=True)

        data_train = data_in.sample(n=num_train).reset_index(drop=True)

    return data_train, data_test


def _split_by_age(data, protect_attribute, num_test, num_train, n=1000, col_attribute='age', sample='OOD'):

    '''
    :param data:
    :param protect_attribute:
    :param num_test:
    :param num_train:
    :param n:
    :param col_attribute:
    :param sample:
    :return:
    '''

    attribute_elements = data[col_attribute].to_numpy()
    sorted_attribute = sorted(attribute_elements)
    index = int(len(sorted_attribute) * 0.75)  ##TODO: Fixed

    th_attribute = sorted_attribute[index]

    if (sample != "OOD"):

        data_below = data[data[col_attribute] <= th_attribute]

        sample_data = data_below.sample(n=n)
        data_test = (
            sample_data.groupby(protect_attribute, group_keys=False)
            .apply(lambda x: x.sample(min(len(x), int(num_test / 2))), include_groups=True)
        )
        # data_test = sample_data.sample(frac=size)
        data_train = sample_data.drop(data_test.index)

    else:

        data_above = data[data[col_attribute] > th_attribute]

        data_test = (
            data_above.groupby(protect_attribute, group_keys=False)
            .apply(lambda x: x.sample(min(len(x), int(num_test / 2))), include_groups=True)
        )

        data_below = data[data[col_attribute] <= th_attribute]
        data_train = data_below.sample(n=num_train).reset_index(drop=True)


    return data_train, data_test


def get_training_test_val_sub_samples(all_data, protect_attribute, col_attribute, sample='ID', size=0.1, n=1000):
    ''''
    introduce split for the test sets
    '''

    num_test = int(size * n)
    num_train = n - num_test

    data = all_data.copy()
    data = data.sample(frac=1).reset_index(drop=True)

    if col_attribute == 'age':
        data_train, data_test = _split_by_age(data, protect_attribute, num_test, num_train, n=1000, col_attribute='age', sample=sample)

    else:
        data_train, data_test = _split_by_target(data, protect_attribute, num_test, num_train, col_attribute, n=1000,  sample=sample)

    data_val = data_train.sample(n=num_test)
    data_train = data_train.drop(data_val.index)

    return data_train, data_test, data_val

def over_sample_attribute(org_data, sample_attribute, additional_data, num_samples=None):
    '''
    Perform check where to sample to balance the minority attribute
    :param data:
    :param sample_attribute:
    :param num_samples:
    :return:
    '''

    new_data = org_data.copy()
    data_0 = org_data[org_data[sample_attribute] == 0]
    data_1 = org_data[org_data[sample_attribute] == 1]

    additional_data_0 = additional_data[additional_data[sample_attribute] == 0]
    additional_data_1 = additional_data[additional_data[sample_attribute] == 1]

    if num_samples is None:
        num_samples = abs(len(data_0) - len(data_1))

    if len(data_0) < len(data_1):
        df = additional_data_0
    else:
        df = additional_data_1

    samples = df.sample(n=num_samples, replace=True)
    new_data = pd.concat([new_data, samples], axis=0, ignore_index=True)

    return new_data


def setup_strategy(data_train, attribute, strategy, data_name):

    new_training_data = data_train.copy()
    removed = False

    n_a = len(data_train[data_train[attribute] == 1])
    p_a = (1.0*n_a)/len(data_train)

    if strategy == 'Oversample':

        new_training_data = over_sample_attribute(org_data=data_train, sample_attribute=attribute,
                                                additional_data=data_train)

    elif strategy == 'Remove':
        removed = True

    elif strategy == 'Augmentation':

        try:
            syn_data = pd.read_csv('./syn_data/syn_'+data_name+'.csv')
            new_training_data = over_sample_attribute(org_data=data_train, sample_attribute=attribute,
                                                      additional_data=syn_data)
        except FileNotFoundError:
            print("Error: The Synthetic Data file does not exist.")


    return new_training_data, removed
