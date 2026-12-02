import numpy as np
from pycox.evaluation.concordance import _sum_concordant_disc, _sum_comparable, _is_concordant_antolini, _is_comparable_antolini
import numba


def compute_surv_group_fairness(unique_groups, surv, ntimes):


    group_fairness = np.zeros(ntimes)
    for i in range(ntimes):
        pred = surv[:, i]
        avg_surv_ratio = sum(pred) / len(pred)

        for group in unique_groups:
            avg_group_surv = np.mean([surv[j,i] for j in unique_groups[group]])
            group_fairness[i] = np.max(np.abs(avg_group_surv - avg_surv_ratio))

    return np.mean(group_fairness)


@numba.jit(nopython=True, parallel=True)
def _is_comparable_antolini_groups(t_i, t_j, d_i, d_j, g_i, g):
    return ((t_i < t_j) & d_i & (g_i == g)) | ((t_i == t_j) & d_i & (d_j == 0) & (g_i == g))
@numba.jit(nopython=True, parallel=True)
def _is_concordant_antolini_groups(s_i, s_j, t_i, t_j, d_i, d_j, g_i, g):
    return (s_i < s_j) & _is_comparable_antolini_groups(t_i, t_j, d_i, d_j, g_i, g)

@numba.jit(nopython=True, parallel=True)
def _sum_comparable_groups(t, d, groups, g, is_comparable_func):
    n = t.shape[0]
    count = 0.
    for i in numba.prange(n):
        for j in range(n):
            if j != i:
                count += is_comparable_func(t[i], t[j], d[i], d[j], groups[i], g)
    return count

@numba.jit(nopython=True, parallel=True)
def _sum_concordant_disc_groups(s, t, d, s_idx, groups, g, is_concordant_func):
    n = len(t)
    count = 0
    for i in numba.prange(n):
        idx = s_idx[i]
        for j in range(n):
            if j != i:
                count += is_concordant_func(s[idx, i], s[idx, j], t[i], t[j], d[i], d[j], groups[i], g)
    return count
def discrepancy_stratified_concordance(unique_groups, surv_df, durations_test, events_test, eval_surv):

    is_concordant = _is_concordant_antolini
    is_comparable = _is_comparable_antolini

    eps = 1e-10

    discrepancy = 0
    for group in unique_groups:
        surv = surv_df[unique_groups[group]]
        durations = durations_test[unique_groups[group]]
        events = events_test[unique_groups[group]]
        eval_group = eval_surv(surv, durations, events, censor_surv='km')

        numerator = _sum_concordant_disc(eval_group.surv.values, eval_group.durations, eval_group.events, eval_group._duration_idx(), is_concordant)
        denominator = _sum_comparable(eval_group.durations, eval_group.events, is_comparable)

        group_d_c = (numerator + eps) / (denominator + eps)

        discrepancy = abs(group_d_c - discrepancy)

    return discrepancy


def discrepancy_pooled_concordance(unique_groups, surv_df, durations_test, events_test, eval_surv):

    is_concordant_group = _is_concordant_antolini_groups
    is_comparable_group = _is_comparable_antolini_groups

    discrepancy = 0
    eps = 1e-10

    overall_max = max(val for sublist in unique_groups.values() for val in sublist)

    groups = [None] * (overall_max + 1)
    for k, v in unique_groups.items():
        for i in v:
            groups[i] = k

    eval = eval_surv(surv_df, durations_test, events_test, censor_surv='km')

    for group in unique_groups:
        numerator = _sum_concordant_disc_groups(eval.surv.values, eval.durations, eval.events,
                                         eval._duration_idx(), groups, group, is_concordant_group)
        denominator = _sum_comparable_groups(eval.durations, eval.events, groups, group, is_comparable_group)

        group_d_p = (numerator + eps) / (denominator + eps)

        discrepancy = abs(group_d_p - discrepancy)

    return discrepancy