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

## 从零训练标准 BBPE 对照组

在项目根目录使用训练环境，除上方依赖外还使用已安装的 flash-attn 2.8.3。
运行前检查 GPU 4–7 是否空闲。默认四卡，单卡每个微批约 16,384 个预测目标，累积 4 次。
单独指定 CUDA_VISIBLE_DEVICES 时，卡数需能整除 16。仅 smoke 会使用 temp 下的试跑目录。

```bash
bash training/run_plain.sh smoke
mkdir -p outputs
bash training/run_plain.sh train > outputs/plain_2b.log 2>&1
# 断点恢复示例，替换为完整检查点的实际步数
bash training/run_plain.sh resume 500 >> outputs/plain_2b.log 2>&1
```

入口在缺少词表时从每个 Python 分片随机选一个 row group 训练全新 16,256 词表。
保留 11 个特殊 ID（0–10），其余从字节起步，禁用 dropout。词表和预处理均排除
评测仓库、已知评测文件和按内容哈希留出的 0.1% 验证文件。词表训练文件哈希见
`preprocessed/plain_2b/vocab_files.json`。后续比较复用该抽样和文档种子。

正式运行先从全部 144 个分片各取打乱后的前 18 个 row group 建立候选池，再打乱样本。
试跑只用其中 6 个分片各一个 row group。按每 6000 字符一个窗口，在编码前随机选择
45% 单行 SPM、45% 逻辑语句 SPM 或 10% 常规左到右，跳过缺少有效目标的 FIM 窗口。
保留完整 middle，优先左右各半，单条最多 2048 token。普通左到右保留开头至多 2047 token 加 EOS。
各样本的首位标签忽略，其他位置全序列监督。FlashAttention 变长打包隔离样本，无需长度分组。
每次更新约 262,144 个有效预测位置，按样本边界微调，最后一步精确截到累计 2,000,000,000。
随机初始化共享嵌入的 16 层 GQA 门控模型。AdamW，峰值 6e-4，预热 300 步，余弦降至 6e-5。
每 500 步及末步保存，保留最近三个检查点。此入口不做在线评测。
加载时使用 `training.gated.GatedLlamaForCausalLM.from_pretrained(path)`，分词器读取同一检查点，
避免用普通 Llama 忽略门控参数。恢复时保持原始缓存、卡数和批量不变。

### Faster Superword Tokenization 对照组

使用 [Kensho 官方 Rust 实现](https://github.com/kensho-technologies/fastboundlessbpe/tree/c2dce3131093aa4c7fc595c91b15a861dea3094c)
的 BoundlessBPE。第一遍从字节训练普通 BPE，第二遍让普通合并与跨完整预分词单元的合并按频次竞争，
平局保留普通合并。采用 GPT2_REGEX 对齐普通组的预分词方式，tau=1.1 关闭删除，沿用官方
默认的字母匹配要求，关闭 greedy_split。官方初始字节表仅包含可出现在合法 UTF-8 的 243 种字节。
总词表固定为 16,256，原生末尾的 11 个特殊 ID 映射到 0–10。不能直接把原生 ID 输入模型。

如果已有 preprocessed/boundless_2b/boundless.model，可以跳过词表训练。复现需先有普通组的
vocab_files.json、原始 Python 分片和 Rust 编译工具链。脚本逐个核对训练文件 SHA-256。

```bash
uv pip install --python training/.venv/bin/python -r training/requirements-boundless.txt
training/.venv/bin/python -m training.boundless_train --work temp/boundless_fit
```

在仓库根目录运行。数据和模型分别存放在 preprocessed/boundless_2b 与 outputs/boundless_2b。
正式训练自动等待正在进行的缓存准备并校验已有分片。模型、采样、2B 有效预测位置预算与普通组相同。
启动时确保所选 GPU 已空闲。

```bash
mkdir -p outputs
CUDA_VISIBLE_DEVICES=4,5,6,7 bash training/run_boundless.sh train > outputs/boundless_2b.log 2>&1
# 仅在恢复已有训练时使用，步数换为实际检查点
CUDA_VISIBLE_DEVICES=4,5,6,7 bash training/run_boundless.sh resume 500 >> outputs/boundless_2b.log 2>&1
```

加载本地 processor 或检查点时需安装上述依赖。使用
`AutoTokenizer.from_pretrained(path, trust_remote_code=True)` 加载本项目生成的可信目录。
适配层用十六进制字符串表示普通 token 的原始字节，查看文本用 decode，不能拼接 token 名称。
