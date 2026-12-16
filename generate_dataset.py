"""Generate and cache the dynamic EUA dataset described by config.yaml.

All problem parameters (area, capacities, arrivals, session duration) are read from
`config.yaml`, so the generated files are exactly the ones `train.py` will load.
Dataset sizes default to `data.data_size`; use the CLI flags to pre-generate a larger
set (e.g. the paper's 10000/1000/1000) without touching the training config.
"""
import argparse

import yaml

from data.eua_dataset import get_dataset
from util.torch_utils import seed_torch


def parse_args():
    parser = argparse.ArgumentParser(description='Generate and cache the dynamic EUA dataset.')
    parser.add_argument('--train-size', type=int, default=None, help='override data.data_size.train')
    parser.add_argument('--valid-size', type=int, default=None, help='override data.data_size.valid')
    parser.add_argument('--test-size', type=int, default=None, help='override data.data_size.test')
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    with open('config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    data_config = config['data']
    sizes = dict(data_config['data_size'])
    overrides = {'train': args.train_size, 'valid': args.valid_size, 'test': args.test_size}
    for split, value in overrides.items():
        if value is not None:
            sizes[split] = value

    seed_torch(args.seed)
    get_dataset(data_config['x_end'], data_config['y_end'], data_config['miu'], data_config['sigma'],
                data_config['total_sec'], data_config['user_num_per_sec'],
                data_config['user_stay_miu'], data_config['user_stay_sigma'],
                sizes, data_config['max_cov'], 'cpu', config['train']['dir_name'])
    print('Dataset ready under: {}'.format(config['train']['dir_name']))
    print('Sizes: {}'.format(sizes))
    print('Note: data.data_size in config.yaml must match these sizes for train.py to reuse them.')


if __name__ == '__main__':
    main()
