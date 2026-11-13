#!/usr/bin/env python3

import argparse
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import pandas as pd


SEED = 0
ITERATIONS = 532
THREADS = 2
PARAMETERS = {
    'objective': 'rank_xendcg', 'metric': 'ndcg', 'ndcg_eval_at': [10],
    'label_gain': [0, 1, 3, 7], 'learning_rate': 0.03, 'num_leaves': 63,
    'min_data_in_leaf': 100, 'lambda_l2': 3,
    'seed': SEED, 'num_threads': THREADS, 'deterministic': True,
    'force_col_wise': True, 'verbosity': -1,
}


def build_features(data):
    features = data.drop(columns=['QueryId', 'ObjectId', 'Label'], errors='ignore').copy()
    for zone in ('title', 'body', 'url'):
        features[f'{zone}_tf_density'] = data[f'tf_sum_{zone}'] / data[f'{zone}_len'].clip(lower=1)
        features[f'{zone}_bm25_per_idf'] = data[f'bm25_{zone}'] / data['q_idf_sum'].clip(lower=0.01)
        features[f'{zone}_idf_gap'] = data[f'idf_coverage_{zone}'] - data[f'coverage_{zone}']
    for zone in ('title', 'body'):
        features[f'{zone}_stem_gain'] = data[f'bm25_stem_{zone}'] - data[f'bm25_{zone}']
        features[f'{zone}_stem_coverage_gain'] = data[f'coverage_stem_{zone}'] - data[f'coverage_{zone}']
        features[f'{zone}_lm_per_term'] = data[f'lm_{zone}'] / data['q_len'].clip(lower=1)
    features['body_no_match'] = (data['body_first_pos'] < 0).astype(int)
    features['body_relative_position'] = (
        data['body_first_pos'].clip(lower=0) / data['body_len'].clip(lower=1)
    )
    features['body_no_window'] = (data['body_min_window'] < 0).astype(int)
    features['body_window_density'] = 1 / data['body_min_window'].clip(lower=1)
    features.loc[data['body_min_window'] < 0, 'body_window_density'] = 0
    features['field_agreement'] = data['coverage_title'] * data['coverage_body']
    features['domain_text_match'] = data['domain_prior'] * data['coverage_body']

    columns = []
    for name in features:
        if name.startswith('q_') or name.endswith(('_rank', '_to_max', '_minus_mean')):
            continue
        columns.append(name)
    groups = features[columns].groupby(data['QueryId'], sort=False)
    average = groups.transform('mean')
    deviation = groups.transform('std').fillna(0).replace(0, 1)
    low = groups.transform('min')
    spread = groups.transform('max') - low
    count = data.groupby('QueryId')['QueryId'].transform('size').clip(lower=2) - 1
    ranks = (groups.rank(method='average') - 1).div(count, axis=0).where(spread > 0, 0)
    centered = (features[columns] - average) / deviation
    relative = (features[columns] - low) / spread.replace(0, 1)
    return pd.concat([
        features, ranks.add_suffix('_within_rank'),
        centered.add_suffix('_within_z'), relative.add_suffix('_within_range'),
    ], axis=1).astype('float32')


def make_features(data):
    queries = data['QueryId'].unique()
    batches = []
    for start in range(0, len(queries), 500):
        batch = data.loc[data['QueryId'].isin(queries[start:start + 500])]
        batches.append(build_features(batch))
    features = pd.concat(batches)
    if features.index.equals(data.index):
        return features
    return features.loc[data.index]


def train_model(data):
    if not data['QueryId'].is_monotonic_increasing:
        data = data.sort_values('QueryId', kind='stable')
    features = make_features(data)
    names = features.columns.tolist()
    values = features.to_numpy()
    del features
    pool = lgb.Dataset(
        values, feature_name=names, label=data['Label'],
        group=data.groupby('QueryId', sort=False).size().to_numpy(),
    )
    return lgb.train(PARAMETERS, pool, num_boost_round=ITERATIONS)


def predict(model, data):
    features = make_features(data)
    return model.predict(features[model.feature_name()], num_threads=THREADS)


def make_submission(data_dir, model_file, submission_file):
    data = pd.read_csv(data_dir / 'test.csv')
    model = lgb.Booster(model_file=str(model_file))
    scores = predict(model, data)
    output = pd.DataFrame({'ObjectId': data['ObjectId'], 'Score': scores})
    submission_file.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(submission_file, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--model_file', required=True, type=Path)
    parser.add_argument('--submission_file', type=Path)
    args = parser.parse_args()
    if args.train and args.submission_file:
        parser.error('Use separate commands for training and prediction')
    if not args.train and not args.submission_file:
        parser.error('--submission_file is required for prediction')

    start = perf_counter()
    if args.train:
        data = pd.read_csv(args.data_dir / 'train.csv')
        model = train_model(data)
        args.model_file.parent.mkdir(parents=True, exist_ok=True)
        model.save_model(str(args.model_file))
    else:
        make_submission(args.data_dir, args.model_file, args.submission_file)
    print(f'Finished in {perf_counter() - start:.2f} seconds')


if __name__ == '__main__':
    main()
