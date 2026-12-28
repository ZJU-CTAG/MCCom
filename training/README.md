# SLM Python 补全 SFT

训练使用独立的 Python 3.12 环境 `training/.venv`。根目录的推理环境使用 Transformers 4，训练依赖见 [requirements.txt](requirements.txt)。本机的训练环境由 uv 创建，复用本机已有的兼容依赖副本，两个环境互不依赖。下列命令从仓库根目录运行。

## 编码和数据集

[增量表](../results/stack_python_full/merges.json) 定义在原有 16,003 个 ID 上的第二阶段 BPE。基础 tokenizer 的文件哈希必须匹配。训练数据在两个 BPE 阶段分别使用 0.1 dropout，不做随机字符切片。验证和推理关闭 dropout。训练时将分词结果固定写入缓存，重新建缓存会重新随机分词。Python 采样使用种子 42，不能保证 Rust 分词器的随机结果逐位复现。

每个文件按完整内容的 SHA-256 划分训练和验证，约 0.1% 留作验证。排除与本地评测语料完全一致的文件、同名仓库，以及含保留标记的源码。验证集与语言模型训练数据按文件隔离，词表学习阶段使用了包含这些验证文件的语料。此处没有套用旧项目中其他版本的 TODO、文件最小长度、字符白名单等规则。

- 按 dropout 后的 ID 每 2,044 个形成一个候选窗口。长文件的尾窗回填，同一文件内允许重叠，不跨文件拼接。两个 FIM 类型均有可用候选的窗口才参与任务抽样。
- 按窗口做 45% 物理单行、45% Python 逻辑语句、10% 仅给左文的补全的概率采样。比例为期望值。逻辑语句本身可以仅占一行，也可以在括号等位置续行。无任意多行块或整函数补全分支。
- 排除独立注释、文档字符串和不完整语句，行末注释归入后缀。保留长度小于 400 字符且去空白后长于 10 字符的候选，按物理行数加一加权。20% 强制从开头开始，其余从随机字符位置开始，允许落在标识符内部。
- FIM 固定为 `<SUFFIX>右文<PREFIX>左文<MIDDLE>目标<EOS>`，无 BOS。保留完整目标，优先给左右各半预算，短侧余量转给长侧。仅左文样本将后缀置空，单行和语句目标等概率抽取。最终长度不超过 2,048。
- 将开头至 <MIDDLE> 标记（含）及右侧 padding 设为 -100，只监督补全内容和真实 EOS。补齐和 EOS 共用 ID 2，按长度区分。
- 每个分片保存 uint16 ID 流以及长度、任务类型和验证划分索引。审核子集与正式数据的目录分开，训练入口校验词表哈希和分片数，并拒绝把审核子集用于正式训练。

## 检查与使用

```bash
training/.venv/bin/python -m unittest training.test_cpt
uv pip check --python training/.venv/bin/python
```

`training.prepare` 读取指定数据目录下的 144 个分片。使用 `--rows-per-shard 128` 可先构建抽样数据，省略时处理整份语料。默认写入新目录。加 `--resume` 可校验配置并复用完整分片，配置不匹配时需换目录。加 `--resume --check-only` 可登记配置并检查缓存，不处理语料。只有确认旧缓存来自相同的词表、语料和采样配置后，才可用 `--adopt-legacy` 登记缺少配置文件的旧缓存。用 `training.cpt --smoke N` 进行零学习率试跑，会逐参数核对运行前后权重一致，不保存训练检查点。正式训练需要单独指定 `--train`。

模型原有 16,256 行共享输入输出权重。初始化时只覆盖 16,003 至 16,255 行，将每个新 ID 展开为旧 ID 后取向量均值，再缩放至旧行平均范数。训练采用 ms-swift Seq2SeqTrainer，直接传入 ID 和 labels，关闭聊天模板，按长度分组并动态补齐。检查点包含基础 tokenizer 和 `extended_merges.json`，仅加载基础 tokenizer 不会应用新增规则。使用下列方式读取完整分词器。

```python
from pathlib import Path
from training.codec import Codec

checkpoint = Path("outputs/cpt/checkpoint-1000")
codec = Codec(checkpoint / "extended_merges.json", checkpoint)
ids = codec.encode("    for i in range(10):")
assert codec.decode(ids) == "    for i in range(10):"
```

## 正式启动

从仓库根目录执行 `bash training/run_sft.sh`。首次运行由 24 个进程生成全量缓存 `preprocessed/stack_python_full_spm_sft_v1`，随后用 8 卡 DDP 训练，每卡 8 条，累积 1 步，全局批量 64。输出目录为 `outputs/SLM_bf16_spm_sft`。启动脚本不会覆盖已有输出，训练入口会拒绝旧版全序列缓存。

预处理会跳过含空字节的源码，每个新分片的日志用 `skipped_null` 记录跳过的文件数。预处理中断后，可在仓库根目录执行 `bash training/run_sft.sh > training_sft_resume.log 2>&1`。脚本自动检查分片索引、数据长度和样本边界，只重建缺失或未通过检查的分片。全部分片就绪后自动启动训练。模型训练中断后，使用 `bash training/run_sft.sh --resume 223000 > training_sft_resume_223000.log 2>&1`，将步数换成最近的完整检查点。此模式直接复用已完成的缓存，通过 Trainer 恢复模型、优化器、学习率调度器、随机数状态和训练进度。
