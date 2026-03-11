# Compiler-R1 数据准备与合成（服务器可直接执行）

这份文档只解决一件事：把 `examples/data_preprocess/llvmir_datasets` 准备好，并成功跑通 SFT / RL 数据合成。

## 1. 准备 Python 环境

在仓库根目录执行：

```bash
conda create -n compiler-r1 python=3.10 -y
conda activate compiler-r1

pip install -U pip
pip install pandas datasets numpy tqdm pyarrow

# 按仓库要求初始化子模块
cd /Users/caixiaomeng/Projects/Python/Compiler-R1
git submodule update --init --recursive
```

## 2. 下载原始 IR 数据（关键）

你已经找到 release：

`https://github.com/Mind4Compiler/Compiler-R1/releases/tag/llvm_raw_code`

从这个页面下载作者提供的原始 LLVM IR 压缩包（zip/tar.gz）。

然后解压到下面这个目录：

`/Users/caixiaomeng/Projects/Python/Compiler-R1/examples/data_preprocess/llvmir_datasets`

示例（按你的实际文件名改）：

```bash
cd /Users/caixiaomeng/Projects/Python/Compiler-R1/examples/data_preprocess
mkdir -p llvmir_datasets

# 二选一
unzip ~/Downloads/llvm_raw_code.zip -d llvmir_datasets
# 或
# tar -xzf ~/Downloads/llvm_raw_code.tar.gz -C llvmir_datasets
```

## 3. 校验 IR 是否和 CSV 对齐

在仓库根目录执行：

```bash
cd /Users/caixiaomeng/Projects/Python/Compiler-R1
python3 examples/data_preprocess/verify_llvmir_dataset.py \
  --ir-dir examples/data_preprocess/llvmir_datasets
```

通过标准：输出 `Missing files: 0`。

如果不是 0，说明：
- 压缩包没解对层级（常见）
- 或 release 里下载错了文件

## 4. 生成 SFT 数据

```bash
cd /Users/caixiaomeng/Projects/Python/Compiler-R1

python3 -m examples.data_preprocess.compiler_autotuning_sft \
  --data_file examples/data_preprocess/Experiment_1_2.csv \
  --llvm_ir_dir examples/data_preprocess/llvmir_datasets \
  --local_dir ./dataset/cold_start/ \
  --max_samples 800
```

输出文件：
- `dataset/cold_start/train.parquet`
- `dataset/cold_start/validation.parquet`
- `dataset/cold_start/test.parquet`

## 5. 生成 RL 数据

```bash
cd /Users/caixiaomeng/Projects/Python/Compiler-R1

python3 -m examples.data_preprocess.compiler_autotuning \
  --data_file examples/data_preprocess/Experiment_1_2.csv \
  --llvm_ir_dir examples/data_preprocess/llvmir_datasets \
  --local_dir ./dataset/rl/ \
  --val_files examples/data_preprocess/val-cbench.csv \
              examples/data_preprocess/val-blas.csv \
              examples/data_preprocess/val-chstone.csv \
              examples/data_preprocess/val-mibench.csv \
              examples/data_preprocess/val-npb.csv \
              examples/data_preprocess/val-opencv.csv \
              examples/data_preprocess/val-tensorflow.csv
```

输出文件：
- `dataset/rl/train.parquet`
- `dataset/rl/test.parquet`
- `dataset/rl/validation_*.parquet`

## 6. 常见坑（你最可能会碰到）

1. `FileNotFoundError ... llvmir_datasets/...`  
   原因：IR 目录结构不匹配 CSV 的 `Filename`。

2. `get_autophase` 或 `opt` 相关报错  
   原因：`agent_r1/tool/tools/comiler_autotuning/raw_tool/` 下二进制与机器架构/系统不兼容。

3. 生成条数明显偏少  
   原因：脚本在读不到 IR 时会跳过样本，先跑第 3 步检查缺失。

