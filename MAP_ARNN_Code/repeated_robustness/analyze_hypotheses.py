"""Pre-specified paired hypothesis tests for the formal repeated-run experiment."""

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata


def holm(p_values):
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def friedman_stat(matrix):
    ranks = np.apply_along_axis(rankdata, 1, matrix)
    n, k = ranks.shape
    mean_ranks = ranks.mean(axis=0)
    q = 12 * n / (k * (k + 1)) * np.sum((mean_ranks - (k + 1) / 2) ** 2)
    return float(q), mean_ranks


def friedman_permutation(matrix, rng, permutations=50000):
    observed, mean_ranks = friedman_stat(matrix)
    ranks = np.apply_along_axis(rankdata, 1, matrix)
    n, k = ranks.shape
    exceed = 0
    for _ in range(permutations):
        permuted = np.vstack([row[rng.permutation(k)] for row in ranks])
        mr = permuted.mean(axis=0)
        q = 12 * n / (k * (k + 1)) * np.sum((mr - (k + 1) / 2) ** 2)
        exceed += q >= observed - 1e-12
    return observed, mean_ranks, (exceed + 1) / (permutations + 1)


def paired_permutation(diff, rng, permutations=100000):
    diff = np.asarray(diff, float)
    observed = float(np.mean(diff))
    if np.allclose(diff, 0):
        return observed, 1.0
    exceed = 0
    for _ in range(permutations):
        value = np.mean(diff * rng.choice((-1.0, 1.0), size=len(diff)))
        exceed += abs(value) >= abs(observed) - 1e-12
    return observed, (exceed + 1) / (permutations + 1)


def bootstrap_mean_ci(diff, rng, resamples=20000):
    diff = np.asarray(diff, float)
    means = np.empty(resamples)
    for i in range(resamples):
        means[i] = np.mean(rng.choice(diff, size=len(diff), replace=True))
    return tuple(np.quantile(means, [0.025, 0.975]))


def exact_mcnemar(map_detected, base_detected):
    map_detected = np.asarray(map_detected, int)
    base_detected = np.asarray(base_detected, int)
    map_only = int(np.sum((map_detected == 1) & (base_detected == 0)))
    base_only = int(np.sum((map_detected == 0) & (base_detected == 1)))
    discordant = map_only + base_only
    p = 1.0 if discordant == 0 else binomtest(min(map_only, base_only), discordant, 0.5).pvalue
    return map_only, base_only, float(p)


def analyze(raw, experiment, output_dir, rng_seed=20261102):
    rng = np.random.default_rng(rng_seed)
    conditions = list(dict.fromkeys(raw.condition.tolist()))
    methods = list(dict.fromkeys(raw.method.tolist()))
    baselines = [m for m in methods if m != 'MAP-ARNN']
    overall_rows, pair_rows = [], []

    for condition in conditions:
        subset = raw[raw.condition == condition]
        time_matrix = subset.pivot(index='seed', columns='method', values='truncated_time_s')[methods].values
        q, ranks, p = friedman_permutation(time_matrix, rng)
        overall_rows.append({'experiment': experiment, 'condition': condition,
                             'metric': 'truncated_time_s', 'methods': len(methods),
                             'blocks': len(time_matrix), 'friedman_Q': q,
                             'permutation_p': p,
                             'mean_ranks': '; '.join(f'{m}={r:.3f}' for m, r in zip(methods, ranks))})

        wide_time = subset.pivot(index='seed', columns='method', values='truncated_time_s')
        wide_detect = subset.pivot(index='seed', columns='method', values='detected')
        wide_fpr = subset.pivot(index='seed', columns='method', values='pre_drift_fpr')
        for baseline in baselines:
            time_diff = wide_time['MAP-ARNN'].values - wide_time[baseline].values
            effect, p_time = paired_permutation(time_diff, rng)
            low, high = bootstrap_mean_ci(time_diff, rng)
            map_only, base_only, p_detection = exact_mcnemar(
                wide_detect['MAP-ARNN'].values, wide_detect[baseline].values)
            fpr_diff = wide_fpr['MAP-ARNN'].values - wide_fpr[baseline].values
            fpr_effect, p_fpr = paired_permutation(fpr_diff, rng)
            fpr_low, fpr_high = bootstrap_mean_ci(fpr_diff, rng)
            pair_rows.append({
                'experiment': experiment, 'condition': condition, 'baseline': baseline,
                'n_pairs': len(time_diff),
                'truncated_time_diff_MAP_minus_baseline_s': effect,
                'truncated_time_diff_ci95_low': low,
                'truncated_time_diff_ci95_high': high,
                'truncated_time_permutation_p': p_time,
                'map_detected_baseline_missed': map_only,
                'map_missed_baseline_detected': base_only,
                'detection_mcnemar_p': p_detection,
                'fpr_diff_MAP_minus_baseline': fpr_effect,
                'fpr_diff_ci95_low': fpr_low,
                'fpr_diff_ci95_high': fpr_high,
                'fpr_permutation_p': p_fpr,
            })

    overall = pd.DataFrame(overall_rows)
    overall['friedman_p_holm_across_conditions'] = holm(overall.permutation_p)
    pairs = pd.DataFrame(pair_rows)
    pairs['truncated_time_p_holm'] = holm(pairs.truncated_time_permutation_p)
    pairs['detection_p_holm'] = holm(pairs.detection_mcnemar_p)
    pairs['fpr_p_holm'] = holm(pairs.fpr_permutation_p)
    overall.to_csv(os.path.join(output_dir, f'{experiment}_overall_tests.csv'), index=False)
    pairs.to_csv(os.path.join(output_dir, f'{experiment}_pairwise_tests.csv'), index=False)
    return overall, pairs


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', default='formal_results_100runs')
    parser.add_argument('--output-dir', default='formal_results_100runs/statistics')
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    snr = pd.read_csv(os.path.join(args.input_dir, 'snr_formal_raw.csv'))
    sensitivity = pd.read_csv(os.path.join(args.input_dir, 'sensitivity_formal_raw.csv'))
    analyze(snr, 'SNR', args.output_dir)
    analyze(sensitivity, 'Sensitivity', args.output_dir, rng_seed=20261103)
    print('Hypothesis tests completed.')
