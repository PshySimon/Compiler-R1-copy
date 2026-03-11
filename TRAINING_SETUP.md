# Compiler-R1 Training Setup

这份文档只讲一件事：把训练环境部署好，方便后续跑主线训练。

默认假设：

- 机器是 Linux
- 你有 NVIDIA GPU
- 你准备在一张 48G 显存卡或更大的机器上先做环境部署和数据准备
- 代码目录是 `/home/featurize/app/Compiler-R1`

## 1. 先说清楚硬件预期

这个仓库的主线训练脚本默认是多卡写法。

- `train_Exp_1_2.sh` 里 SFT 和 GRPO 默认都按 `2` 卡写
- `train_Exp_1_ppo.sh` 默认按 `2` 卡写
- `train_Exp_1_rpp.sh` 默认按 `4` 卡写

所以：

- 一张 48G 卡适合先把环境、数据、单模型推理、单卡调试准备好
- 真要直接按仓库默认脚本跑 `GRPO`，仍然应优先准备 `2` 张卡

## 2. 基础系统检查

先确认驱动和 CUDA 正常：

```bash
nvidia-smi
nvcc --version
```

建议至少确认：

- 驱动正常识别 GPU
- `python` 能看到 CUDA

后面在 conda 环境里再执行：

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())"
```

## 3. 创建 conda 环境

```bash
conda create -n compiler-r1 python=3.10 -y
conda activate compiler-r1

pip install -U pip setuptools wheel
```

## 4. 拉子模块

在仓库根目录执行：

```bash
cd /home/featurize/app/Compiler-R1
git submodule update --init --recursive
```

## 5. 安装 Python 依赖

先装基础依赖：

```bash
cd /home/featurize/app/Compiler-R1

pip install pandas datasets numpy tqdm pyarrow matplotlib sentencepiece
pip install transformers accelerate
pip install hydra-core omegaconf ray
pip install vllm
```

安装 `verl`：

```bash
cd /home/featurize/app/Compiler-R1/verl
pip install -e .
cd /home/featurize/app/Compiler-R1
```

再装仓库 README 里提到的额外依赖：

```bash
pip install flash-attn --no-build-isolation
pip install FlagEmbedding
pip install faiss-cpu
```

说明：

- `FlagEmbedding` 和 `faiss-cpu` 在这个仓库主线代码里不明显是硬依赖
- 但 README 里列了，训练环境先补齐更省事
- `flash-attn` 如果安装失败，先不要卡死，记录报错再处理

## 6. 安装 Hugging Face CLI

后面下载 base model 用：

```bash
pip install -U "huggingface_hub[cli]"
```

检查命令：

```bash
hf --help
```

## 7. 下载基础模型

以 `Qwen2.5-1.5B-Instruct` 为例：

```bash
mkdir -p /home/featurize/app/Compiler-R1/models

hf download Qwen/Qwen2.5-1.5B-Instruct \
  --local-dir /home/featurize/app/Compiler-R1/models/Qwen2.5-1.5B-Instruct
```

如果后面要测 3B / 7B，也按同样方式下载。

## 8. 准备 LLVM IR 数据

仓库训练依赖原始 LLVM IR 数据，不带数据本体。

把 IR 数据解压到你自己的目录即可，不要求必须放在仓库里。  
后面运行数据构造脚本时，只要把 `--llvm_ir_dir` 指向真实路径。

如果你想沿用仓库默认习惯，可以放到：

```bash
/home/featurize/app/Compiler-R1/examples/data_preprocess/llvmir_datasets
```

更详细的数据准备说明见：

- [DATA_SETUP.md](/home/featurize/app/Compiler-R1/examples/data_preprocess/DATA_SETUP.md)

## 9. 校验数据目录

如果你把数据放在仓库默认目录：

```bash
cd /home/featurize/app/Compiler-R1

python3 examples/data_preprocess/verify_llvmir_dataset.py \
  --ir-dir examples/data_preprocess/llvmir_datasets
```

通过标准：

- `Missing files: 0`

## 10. 生成训练数据

主线训练要两类数据：

- `cold_start`：SFT 冷启动数据
- `rl`：GRPO / PPO / RPP 数据

先生成 `cold_start`：

```bash
cd /home/featurize/app/Compiler-R1

python3 -m examples.data_preprocess.compiler_autotuning_sft \
  --data_file examples/data_preprocess/Experiment_1_2.csv \
  --llvm_ir_dir /your/real/llvmir_datasets/path \
  --local_dir ./dataset/cold_start/ \
  --max_samples 800
```

再生成 `rl`：

```bash
cd /home/featurize/app/Compiler-R1

python3 -m examples.data_preprocess.compiler_autotuning \
  --data_file examples/data_preprocess/Experiment_1_2.csv \
  --llvm_ir_dir /your/real/llvmir_datasets/path \
  --local_dir ./dataset/rl/ \
  --val_files examples/data_preprocess/val-cbench.csv \
              examples/data_preprocess/val-blas.csv \
              examples/data_preprocess/val-chstone.csv \
              examples/data_preprocess/val-mibench.csv \
              examples/data_preprocess/val-npb.csv \
              examples/data_preprocess/val-opencv.csv \
              examples/data_preprocess/val-tensorflow.csv
```

## 11. 训练前最后检查

至少确认这些目录和文件存在：

```bash
ls /home/featurize/app/Compiler-R1/dataset/cold_start
ls /home/featurize/app/Compiler-R1/dataset/rl
ls /home/featurize/app/Compiler-R1/models/Qwen2.5-1.5B-Instruct
```

重点看：

- `dataset/cold_start/train.parquet`
- `dataset/cold_start/validation.parquet`
- `dataset/rl/train.parquet`
- `dataset/rl/validation_val-cbench.parquet`
- 模型目录里有 `config.json`

## 12. 跑训练前你该知道的事

### SFT

仓库默认 SFT 脚本是多卡写法。  
如果你只有一张 48G 卡，不要直接无脑跑原脚本，应该先做单卡适配。

### GRPO

仓库默认 `GRPO` 也是 `2` 卡写法。  
所以一张 48G 卡更适合先：

- 把环境和数据准备完
- 跑单模型推理和脚本调试
- 再上双卡机器跑正式 GRPO

## 13. 推荐的环境自检命令

```bash
python -c "import torch; print(torch.__version__)"
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
python -c "import transformers; print(transformers.__version__)"
python -c "import ray; print(ray.__version__)"
python -c "import hydra; print(hydra.__version__)"
python -c "import vllm; print(vllm.__version__)"
```

## 14. 最小结论

训练环境部署完成的标准是：

- conda 环境正常
- `verl` 安装成功
- base model 已下载到本地
- LLVM IR 数据可访问
- `cold_start` 和 `rl` 数据都已生成

做到这一步，再去讨论单卡 / 双卡训练参数才有意义。
