
from pycox.models import DeepHitSingle, LogisticHazard
from pycox.evaluation import EvalSurv
from pycox.models import CoxPH
import torchtuples as tt
import torch.optim as optim
import pandas as pd
import numpy as np
import ManifoldMetrics
import Params
import Utils
import FairnessMetrics
import argparse

def setup_BaseModel(mtype, x_train, y_train, y_val):
    '''
    Setup base model for survival
    :param mtype:
    :param x_train:
    :param y_train:
    :param y_val:
    :return:
    '''

    in_features = x_train.shape[1]
    params = dict()

    if mtype == 'DeepSurv':
        params = Params.DeepSurv_params

    elif mtype == 'DeepHit':
        params = Params.DeepHit_params
        lab_trans = DeepHitSingle.label_transform(params['num_durations'])
        y_train = lab_trans.fit_transform(*y_train)
        y_val = lab_trans.transform(*y_val)
        params['out_features'] = lab_trans.out_features
        params['duration_index'] = lab_trans.cuts

    elif mtype == 'NnetSurv':
        params = Params.Nnet_params
        lab_trans = LogisticHazard.label_transform(params['num_durations'])
        y_train = lab_trans.fit_transform(*y_train)
        y_val = lab_trans.transform(*y_val)
        params['out_features'] = lab_trans.out_features
        params['duration_index'] = lab_trans.cuts

    params['num_nodes'] = Params.nn_nodes[Params.NN_Size]

    net = tt.practical.MLPVanilla(in_features, params['num_nodes'], params['out_features'],
                                  batch_norm=params['batch_norm'],
                                  dropout=params['dropout'], output_bias=False)

    return net, y_train, y_val, params


def train_SurvModel(net, optimizer, x_train, y_train, x_val, y_val, params, callbacks, epochs=100, mconfig='DeepSurv'):
    '''

    :param net:
    :param optimizer:
    :param x_train:
    :param y_train:
    :param x_val:
    :param y_val:
    :param params:
    :param epochs:
    :param mtype:
    :return:
    '''

    model = None
    mtype = mconfig
    if mtype == 'DeepSurv':
        model = CoxPH(net, optimizer)
    elif mtype == 'DeepHit':

        model = DeepHitSingle(net, optimizer, alpha=params['alpha'], sigma=params['sigma'],
                              duration_index=params['duration_index'])

    elif mtype == 'NnetSurv':

        model = LogisticHazard(net, optimizer, duration_index=params['duration_index'])

    val = (x_val, y_val)
    _ = model.fit(x_train, y_train, epochs=epochs, batch_size=params['batch_size'],
                  callbacks=callbacks, verbose=False, val_data=val)

    if mtype == 'DeepSurv':
        _ = model.compute_baseline_hazards()

    return model, val


def build_SurvModel(mconfig, x_train, y_train, x_val, y_val, callbacks, epochs=100, protected_attribute=None):
    '''
    Build a Deep Learning Survival
    :param mtype:
    :param x_train:
    :param y_train:
    :param x_val:
    :param y_val:
    :param epochs:
    :return:
    '''

    net, y_strain, y_sval, params = setup_BaseModel(mconfig, x_train, y_train, y_val)
    optimizer = optim.Adam(net.parameters(), params['learning_rate'])

    surv_model, val = train_SurvModel(net, optimizer, x_train, y_strain, x_val, y_sval, params, callbacks, epochs,
                                      mconfig)


    return surv_model, val


def evaluate_fairness_utility(model, x_test, y_test, x_train, index_protected_attribute, max_time, removed=False):
    df = pd.DataFrame(x_test)
    if removed:
        df_dropped = df.drop(df.columns[index_protected_attribute], axis=1)
        x_test = df_dropped.to_numpy()

    x_test_m = x_test.copy()
    x_train_m = x_train.copy()
    hazards = model.predict(x_test)
    surv = model.predict_surv(x_test)
    surv_df = model.predict_surv_df(x_test)
    ntimes = surv.shape[1]

    durations_test = y_test[0]
    events_test = y_test[1]

    ## 1. get utility measures
    ev = EvalSurv(surv_df, durations_test, events_test, censor_surv='km')
    concordance = ev.concordance_td(method='antolini')
    time_grid = np.linspace(0, durations_test.max(), max_time)
    brier_score = ev.integrated_brier_score(time_grid)

    ## 2. get groups fairness measures

    if removed:
        x_test = df.to_numpy()

    groups_attribute = Utils.divide_into_groups(x_test, index_protected_attribute)
    surv_group = FairnessMetrics.compute_surv_group_fairness(unique_groups=groups_attribute, surv=surv, ntimes=ntimes)

    stratified_concordance = FairnessMetrics.discrepancy_stratified_concordance(unique_groups=groups_attribute,
                                                                                surv_df=surv_df,
                                                                                durations_test=durations_test,
                                                                                events_test=events_test,
                                                                                eval_surv=EvalSurv)

    pooled_concordance = FairnessMetrics.discrepancy_pooled_concordance(unique_groups=groups_attribute, surv_df=surv_df,
                                                                        durations_test=durations_test,
                                                                        events_test=events_test,
                                                                        eval_surv=EvalSurv)

    manifold_metrics_test = ManifoldMetrics.group_manifold_metrics(unique_groups=groups_attribute, model_net=model.net,
                                                                   input_data=x_test_m, metric='intrinsic_dim')

    for m in manifold_metrics_test:
        m['Concordance'] = concordance
        m['Integrated_Brier'] = brier_score
        m['Surv_Group_Fair'] = surv_group
        m['Stratified_Concordance'] = stratified_concordance
        m['Pooled_Concordance'] = pooled_concordance
        m['Samples'] = 'Test'

    manifold_metrics = list()
    manifold_metrics.extend(manifold_metrics_test)

    return manifold_metrics


def evaluate_model(mconfig, x_train, y_train, x_val, y_val, x_test, y_test, max_time, index_protected_attribute,
                   protected_attribute, run, indexs_protected_attribute, removed=False):
    '''
    Evaluate mtype model non private and private
    :param mtype:
    :param x_train:
    :param y_train:
    :param x_val:
    :param y_val:
    :param x_test:
    :param y_test:
    :param max_time:
    :param epochs:
    :param index_protected_attribute:
    :return:
    '''

    all_res = list()

    callbacks = [tt.callbacks.EarlyStopping()]

    if removed:
        df_train = pd.DataFrame(x_train)
        df_val = pd.DataFrame(x_val)
        df_dropped_train = df_train.drop(df_train.columns[index_protected_attribute], axis=1)
        x_train = df_dropped_train.to_numpy()
        df_dropped_val = df_val.drop(df_val.columns[index_protected_attribute], axis=1)
        x_val = df_dropped_val.to_numpy()

    model, val = build_SurvModel(mconfig, x_train, y_train, x_val, y_val, callbacks, Params.epochs,
                                 indexs_protected_attribute)

    result = evaluate_fairness_utility(model, x_test, y_test, x_train,
                                       index_protected_attribute=index_protected_attribute,
                                       max_time=max_time, removed=removed)

    for r in result:
        r['Model'] = mconfig
        r['Protected_Attribute'] = protected_attribute
        r['Run'] = run

    all_res.extend(result)

    return all_res


def test_fairness_models(all_data, cols_leave, cols_standardize, col_time, col_status, protected_attributes,
                         shift_attribute, data_name, max_runs=10):

    all_res = list()
    for run in range(max_runs):

        leave = cols_leave.copy()
        standardize = cols_standardize.copy()
        standardize.remove(col_time)
        standardize.remove(col_status)

        indexs_protected_attribute = Utils.get_index_protected_attribute(leave, standardize, protected_attributes)

        for alpha in ['ID', 'OOD']:

            for mconfig in Params.plain_models:
                print(f'Evaluating model  {mconfig} for {alpha} samples on run {run} out of {max_runs}')

                for (index, attribute) in indexs_protected_attribute:

                    data_train, data_test, data_val = Utils.get_training_test_val_sub_samples(all_data,
                                                                                              protect_attribute=attribute,
                                                                                              col_attribute=shift_attribute,
                                                                                              sample=alpha)

                    for strategy in Params.mitigations:
                        print(f'    Evaluating fairness strategy  {strategy}')

                        new_training_data, removed = Utils.setup_strategy(data_train, attribute, strategy, data_name)
                        x_train, y_train, x_test, y_test, x_val, y_val, max_time, indexs_protected_attribute = Utils.scale_data(
                            new_training_data, data_test, data_val, leave, standardize, col_time, col_status,
                            protected_attributes)

                        res = evaluate_model(mconfig, x_train, y_train, x_val, y_val, x_test, y_test, max_time,
                                             index, attribute, run=run,
                                             indexs_protected_attribute=indexs_protected_attribute, removed=removed)
                        for r in res:
                            r['Alpha'] = alpha
                            r['Strategy'] = strategy

                        all_res.extend(res)

    df = pd.DataFrame(all_res)
    return df


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluation")

    parser.add_argument("--data_name", type=str, required=True, choices=['flchain', 'support', 'SEER_Breast'])
    parser.add_argument("--data_path", type=str, required=True, default=['../data/flchain.csv'])
    parser.add_argument("--split_attribute", type=str, required=True, default=['age'])
    parser.add_argument("--protected_attribute", type=str, required=True, default=['sex'])
    parser.add_argument("--result_path", type=str, required=True, default=['../res/res.csv'])
    parser.add_argument("--max_runs", type=int, required=True, default=10)

    args = parser.parse_args()
    return args

if __name__ == '__main__':

    args = parse_args()

    data_name = args.data_name
    data_path = args.data_path
    attribute = args.split_attribute
    protected_attribute = [args.protected_attribute]
    result_path = args.result_path
    max_runs = args.max_runs

    data, categorical, numerical, time, status = Utils.load_dataset(name=data_name, data_path=data_path)

    df_res = test_fairness_models(data, categorical, numerical, time, status, protected_attributes=protected_attribute,
                                  shift_attribute=attribute, data_name=data_name, max_runs=max_runs)
    df_res.to_csv(result_path)
