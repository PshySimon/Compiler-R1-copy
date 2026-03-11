#!/usr/bin/env python
# Copyright 2024 XXX and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Preprocess the compiler autotuning dataset to parquet format
"""

import os
import pandas as pd
import argparse
import json
import random
from tqdm import tqdm
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
try:
    from verl.utils.hdfs_io import copy, makedirs
except Exception:
    import shutil
    def makedirs(path):
        os.makedirs(path, exist_ok=True)
    def copy(src, dst):
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
from agent_r1.tool.tools.comiler_autotuning.raw_tool.get_autophase import get_autophase_obs

def read_llvm_ir_file(file_path):
    """
    Read LLVM IR code from a file
    
    Args:
        file_path: Path to the LLVM IR file
        
    Returns:
        LLVM IR code as string
    """
    try:
        with open(file_path, 'r') as file:
            return file.read()
    except Exception as e:
        print(f"Error reading file {file_path}: {e}")
        return None


def get_autophase_features(ll_code):
    """
    获取LLVM IR代码的autophase特征
    
    Args:
        ll_code: LLVM IR代码
        
    Returns:
        autophase特征字典，如果发生错误则返回None
    """
    try:
        # 获取autophase特征
        features = get_autophase_obs(ll_code)
        return features
    except Exception as e:
        print(f"Error getting autophase features: {e}")
        return None


def resolve_data_path(path):
    if os.path.isabs(path):
        return path
    if os.path.exists(path):
        return path
    script_dir_path = os.path.join(os.path.dirname(__file__), path)
    if os.path.exists(script_dir_path):
        return script_dir_path
    raise FileNotFoundError(f"Could not find {path}")


def process_single_row(row, llvm_ir_dir=None):
    filename = row['Filename']
    overoz = row['OverOz']
    pass_sequence = row['PassSequence']

    ll_code = None
    if llvm_ir_dir is not None:
        ll_file_path = os.path.join(llvm_ir_dir, filename)
        ll_code = read_llvm_ir_file(ll_file_path)

    if not ll_code:
        print(f"Warning: Failed to read {filename}, skipping")
        return None

    initial_features = get_autophase_features(ll_code)
    if not initial_features:
        print(f"Warning: Failed to get autophase features for {filename}, skipping")
        return None

    return {
        'filename': filename,
        'll_code': ll_code,  # 保留原始代码，用于后续计算overOz
        'autophase_features': json.dumps(initial_features),
        'overoz': overoz,
        'pass_sequence': pass_sequence
    }


def build_output_record(example, split, idx, instruction_following, val_source=None):
    filename = example.get('filename', '')
    autophase_features = example.get('autophase_features', '{}')
    pass_sequence = example.get('pass_sequence', [])
    overoz = example.get('overoz', [])

    try:
        features_dict = json.loads(autophase_features)
    except Exception:
        features_dict = {}

    initial_inst_count = features_dict.get('TotalInsts', 'N/A')
    formatted_features = json.dumps(features_dict, indent=2)
    features_text = (
        "The LLVM IR code is represented by autophase features, the initial autophase features are:\n"
        f"```json\n{formatted_features}\n```\n\n"
        f"Initial instruction count: {initial_inst_count}\n"
    )

    prompt = instruction_following + " \n"
    prompt += features_text
    prompt += (
        "\nNote: When calling the 'instrcount' and 'find_best_pass_sequence' tools, "
        f"use the exact filename provided above: {filename}"
    )
    prompt += '''

Your task is to:

Evaluate the provided Initial Candidate Pass Sequence using the instrcount tool to determine its instruction count improvement compared to the default -Oz optimization.
If the initial sequence provides a positive improvement (improvement_over_oz > 0), recommend it as the final answer.
If the initial sequence does not provide a positive improvement (improvement_over_oz <= 0), use the find_best_pass_sequence tool to search for a better sequence.
If the search finds a sequence with positive improvement (improvement_percentage > 0), recommend that sequence.
If the search tool fails to find a sequence with positive improvement, recommend the default ['-Oz'] sequence as the safest option.
Present your reasoning step-by-step using <think> tags and tool interactions using <tool_call> and <tool_response> structure, concluding with the final recommended sequence in an <answer> tag.
'''

    extra_info = {
        'split': split,
        'index': str(idx),
        'pass_sequence': pass_sequence,
        'overoz': overoz
    }
    if val_source:
        extra_info['validation_source'] = val_source

    return {
        "data_source": val_source,
        "prompt": [{
            "role": "user",
            "content": prompt,
        }],
        "ability": "compiler_autotuning",
        "reward_model": {
            "style": "rule",
            "ground_truth": filename
        },
        "extra_info": extra_info
    }


class StreamingParquetWriter:
    def __init__(self, output_path, empty_columns):
        self.output_path = output_path
        self.empty_columns = empty_columns
        self._writer = None
        self._schema = None
        self.rows = 0

    def write_records(self, records):
        if not records:
            return
        table = pa.Table.from_pylist(records, schema=self._schema)
        if self._writer is None:
            self._schema = table.schema
            self._writer = pq.ParquetWriter(self.output_path, self._schema)
        self._writer.write_table(table)
        self.rows += len(records)

    def close(self):
        if self._writer is not None:
            self._writer.close()
            return
        pd.DataFrame(columns=self.empty_columns).to_parquet(self.output_path, index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_file', default='compiler_autotuning_data.csv',
                        help='Path to the compiler autotuning data CSV file')
    parser.add_argument('--val_files', nargs='+', default=['cbench-val.csv'],
                        help='List of paths to validation data CSV files')
    parser.add_argument('--llvm_ir_dir', default=None, 
                        help='Directory containing LLVM IR files (optional)')
    parser.add_argument('--local_dir', default='~/data/compiler_autotuning',
                        help='Local directory to save the processed data')
    parser.add_argument('--hdfs_dir', default=None,
                        help='HDFS directory to save the processed data')
    parser.add_argument('--test_ratio', type=float, default=0.0000001,
                        help='Ratio of data to use for testing')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Maximum number of samples to process')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for data splitting')
    parser.add_argument('--write_batch_size', type=int, default=256,
                        help='Parquet streaming batch size')

    args = parser.parse_args()

    # Set random seed
    random.seed(args.seed)
    np.random.seed(args.seed)

    # Create output directory
    local_dir = os.path.expanduser(args.local_dir)
    os.makedirs(local_dir, exist_ok=True)

    print(f"Loading compiler autotuning data from {args.data_file}...")
    csv_path = resolve_data_path(args.data_file)
    main_df = pd.read_csv(csv_path)

    if args.max_samples is not None and args.max_samples < len(main_df):
        main_df = main_df.sample(n=args.max_samples, random_state=args.seed)
        print(f"Limited main dataset to {len(main_df)} samples")
    instruction_following = "Act as a compiler optimization expert finding an optimal pass sequence for LLVM IR, aiming to reduce the total instruction count."
    batch_size = max(1, int(args.write_batch_size))

    train_writer = StreamingParquetWriter(
        os.path.join(local_dir, 'train.parquet'),
        empty_columns=["data_source", "prompt", "ability", "reward_model", "extra_info"]
    )
    test_writer = StreamingParquetWriter(
        os.path.join(local_dir, 'test.parquet'),
        empty_columns=["data_source", "prompt", "ability", "reward_model", "extra_info"]
    )

    split_rng = random.Random(args.seed)
    force_first_valid_to_test = args.test_ratio > 0
    train_batch = []
    test_batch = []
    train_count = 0
    test_count = 0
    skipped_count = 0
    train_idx = 0
    test_idx = 0

    for _, row in tqdm(main_df.iterrows(), total=len(main_df), desc="Processing main data"):
        processed = process_single_row(row, args.llvm_ir_dir)
        if processed is None:
            skipped_count += 1
            continue

        if force_first_valid_to_test:
            to_test = True
            force_first_valid_to_test = False
        else:
            to_test = split_rng.random() < args.test_ratio

        if to_test:
            out = build_output_record(
                processed,
                split='test',
                idx=test_idx,
                instruction_following=instruction_following
            )
            test_batch.append(out)
            test_idx += 1
            test_count += 1
            if len(test_batch) >= batch_size:
                test_writer.write_records(test_batch)
                test_batch = []
        else:
            out = build_output_record(
                processed,
                split='train',
                idx=train_idx,
                instruction_following=instruction_following
            )
            train_batch.append(out)
            train_idx += 1
            train_count += 1
            if len(train_batch) >= batch_size:
                train_writer.write_records(train_batch)
                train_batch = []

    train_writer.write_records(train_batch)
    test_writer.write_records(test_batch)
    train_writer.close()
    test_writer.close()

    print(f"Main dataset split: {train_count} train, {test_count} test (skipped: {skipped_count})")

    validation_counts = {}
    for val_file in args.val_files:
        val_base_name = os.path.splitext(os.path.basename(val_file))[0]
        print(f"Loading validation data from {val_file}...")

        try:
            val_csv_path = resolve_data_path(val_file)
            val_df = pd.read_csv(val_csv_path)
        except Exception as e:
            print(f"Error loading validation file {val_file}: {e}")
            continue

        val_writer = StreamingParquetWriter(
            os.path.join(local_dir, f'validation_{val_base_name}.parquet'),
            empty_columns=["data_source", "prompt", "ability", "reward_model", "extra_info"]
        )
        val_batch = []
        val_count = 0
        val_skipped = 0

        for _, row in tqdm(val_df.iterrows(), total=len(val_df), desc=f"Processing {val_base_name}"):
            processed = process_single_row(row, args.llvm_ir_dir)
            if processed is None:
                val_skipped += 1
                continue
            out = build_output_record(
                processed,
                split='validation',
                idx=val_count,
                instruction_following=instruction_following,
                val_source=val_base_name
            )
            val_batch.append(out)
            val_count += 1
            if len(val_batch) >= batch_size:
                val_writer.write_records(val_batch)
                val_batch = []

        val_writer.write_records(val_batch)
        val_writer.close()
        validation_counts[val_base_name] = (val_count, val_skipped)
        print(f"Saved validation dataset '{val_base_name}' ({val_count} rows, skipped {val_skipped})")

    print(f"Saved processed datasets to {local_dir}")
    for val_name, (count, skipped) in validation_counts.items():
        print(f"Validation dataset '{val_name}': {count} samples (skipped: {skipped})")
    
    # If HDFS directory is provided, copy the datasets there
    if args.hdfs_dir is not None:
        print(f"Copying datasets to HDFS: {args.hdfs_dir}")
        makedirs(args.hdfs_dir)
        copy(src=local_dir, dst=args.hdfs_dir)
        print("Copy completed")
