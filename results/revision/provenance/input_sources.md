# absMX 修回实验输入记录

## 模型

下载目录为 `/data/models`。模型文件来自 ModelScope 同名仓库，权重和大文件的 SHA-256 按 Hugging Face 文件清单校验。五个 tokenizer 和权重已用 Transformers 4.51.3 进行离线 BF16 CUDA 短前向验证。

| 本地目录 | 上游仓库 | 对应 Hugging Face 提交 | 权重格式 |
| --- | --- | --- | --- |
| opt-125m | facebook/opt-125m | `27dcfa74d334bc871f3234de431e71c6eeba5dd6` | PyTorch |
| opt-350m | facebook/opt-350m | `08ab08cc4b72ff5593870b5d527cf4230323703c` | PyTorch |
| opt-1.3b | facebook/opt-1.3b | `3f5c25d0bc631cb57ac65913f76e22c2dfb61d62` | PyTorch |
| qwen3-4b | Qwen/Qwen3-4B | `1cfa9a7208912126459214e8b04321603b3df60c` | safetensors |
| qwen3-8b | Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` | safetensors |

## 数据

- 扫参使用包内 `traces/wikitext2_test.txt`，表 II 的 WikiText-2 使用包内 `traces/wikitext2_uniform_8x1024_texts.json` 中的八个固定文本窗口。
- HellaSwag 使用 `/data/absmx_inputs/hellaswag_val.jsonl`。发布者 Rowan 的 validation Parquet 共有 10,042 条带标签记录，保留了原始行顺序和字段。按 `source_id` 与 `ind` 检查记录唯一性。原始 Parquet SHA-256 为 `899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd`。[发布版本](https://huggingface.co/datasets/Rowan/hellaswag/tree/218ec52e09a7e7462a5400043bb9a69a41d06b76)
- 表 II 的 LAMBADA 使用 `/data/absmx_inputs/lambada_original_test.jsonl`。CIMeC 原版 test Parquet 含 5,153 篇完整测试文字，保留发布顺序。原始 Parquet SHA-256 为 `9ec8a3b32099a8bb590515352e09a9fc790e044162c6d1af35c26efd810860e9`。工程按默认规则使用其中前八篇可评分文本。[发布版本](https://huggingface.co/datasets/cimec/lambada/tree/5953bd97664b64b95754f299b2309ecfbfbe81b9) [原始数据记录](https://zenodo.org/records/2630551)
- 输入 JSONL 和包内 WikiText-2 文件的 SHA-256 见同目录 `datasets.log`。若论文旧实验使用另外一份已固定的 LAMBADA 八样本文件，需用该原样本文件核对复现口径。
