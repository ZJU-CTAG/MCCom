# Python BoundlessBPE 对照组

[训练与加载方式](../../training/README.md#faster-superword-tokenization-对照组)。使用普通 BBPE 组同一批
142,765 份 Python 文件，清单 SHA-256 为 `a3305d1b966a0e59de5f89d406207f444f859fdf48d55cae139c9bddf68a5c93`。
原生 [boundless.model](boundless.model) 包含 243 个初始字节、14,905 次普通合并、
1,097 次跨预分词边界合并和 11 个特殊标记。恢复时可将此文件复制到 preprocessed/boundless_2b/。
[跨界词表](supermerges.csv) 使用映射后的模型 ID，text_repr 用 Python repr 保留空格，
stored_count 为上游模型 vocabulary 段记录的计数，不代表最终编码后的使用频率。

逐条单独编码仓库 data/repoeval 下对应层级所有测试 parquet 中的 groundtruth，保留首尾空白，
不加 FIM 标记。每条均通过两组解码还原检查。降幅按两组 token 总数计算。

| RepoEval | 条数 | 普通 BBPE | BoundlessBPE | 降幅 |
| --- | ---: | ---: | ---: | ---: |
| line_level | 1,600 | 20,785 | 20,430 | 1.71% |
| api_level | 1,600 | 42,858 | 42,780 | 0.18% |

只统计参考答案长度。该结果不能用来推断模型生成质量、生成长度或耗时。
