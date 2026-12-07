# 安装、模型配置与 Excel 批量标注

本指南使用当前的图文证据融合 A：全库词项候选、文本与图片特征、LightGBM 排序、LLM 描述证据复核、VLM 图片复核，最后按固定策略输出有序正例。默认不按 LLM 选择的目录裁掉其余图库，也不调用平台的自定义粗筛服务。

LLM 和 VLM 分别配置，模型名及服务地址可自行选择。接口需要兼容 OpenAI Chat Completions；VLM 还必须支持 `image_url` 图片输入和有效 JSON 输出。原生 Anthropic、Gemini 等不同协议需要先使用兼容网关，不能只更换 URL 就直接调用。

## 1. 下载最新代码

仓库默认分支为 `main`，不是 `master`。GitHub 页面选择 `main` 后点击 **Code → Download ZIP**，下载的就是当前主分支。也可直接下载：

https://github.com/icarus0309/picfoundskills/archive/refs/heads/main.zip

```powershell
git clone https://github.com/icarus0309/picfoundskills.git
cd picfoundskills
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r skills/image-case-retrieval/scripts/requirements.txt
python -m pip install onnxruntime tokenizers huggingface_hub
```

建议 Python 3.12。Linux 使用 `source .venv/bin/activate`。以下命令均从仓库根目录执行。脚本独立运行，不要求安装 Codex，也不要求启动 iCAP 网站。

## 2. 准备图库与元信息

公开数据仓库：https://huggingface.co/datasets/wzyes97/picfound-image-dataset 。原始图片与 Excel 保留目录结构，完整文件以该仓 `files.jsonl` 清单为准。

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='wzyes97/picfound-image-dataset', repo_type='dataset', local_dir='private-data')"
```

数据布局：

```text
private-data/
  图片/分类/原文件名.jpg
  ES_byFileType_user10_20261117170358.xlsx
  E2E_1321cases_1w_data_v19.xlsx
```

ES 表负责提供已有描述、OCR、标签、拍摄时间地点，以及 `fid`、`fileName`、`fileSize` 映射。图片按名称及大小匹配 fid；歧义或缺失不猜测。OCR 来自已有元信息或另行建设的 OCR 数据，本工程不会凭空给没有 OCR 的图片生成文字字段。

查询输入可以是自己的两列表格，不要求包含 D/F 等答案列。图库准备和新查询检索不需要读取答案。

## 3. 配置任意兼容 LLM 与 VLM

创建不纳入 Git 的 `private-data/.secrets/`，分别保存两个配置。模型名填写供应商实际部署 ID，不要求是 DeepSeek 或 Qwen。

`llm.json`：

```json
{
  "base_url": "https://your-llm-service.example/v1",
  "model": "your-text-model",
  "provider": "openai",
  "api_key_env": "PICFOUND_LLM_API_KEY"
}
```

`vlm.json`：

```json
{
  "base_url": "https://your-vlm-service.example/v1",
  "model": "your-vision-model",
  "provider": "openai",
  "api_key_env": "PICFOUND_VLM_API_KEY"
}
```

在当前终端设置环境变量后运行；不要把真实值提交到仓库或写入命令历史。也可删除 `api_key_env`，改为 `"key_file":"llm.key"` 或 `"key_file":"vlm.key"`，文件路径相对配置 JSON 解析。两种凭据方式必须且只能选一种。

`provider` 只控制协议扩展字段，不限制模型名称：

| provider | 附加字段 | 适用情况 |
|---|---|---|
| `openai` | 无供应商思考开关 | 通用兼容服务 |
| `deepseek` | `thinking: {type: disabled}` | 服务明确支持该字段 |
| `qwen` | `enable_thinking: false` | 服务明确支持该字段 |

例如选择 DeepSeek 文本服务时，LLM 可设置 `base_url` 为 `https://api.deepseek.com`、`model` 为账户实际可用型号、`provider` 为 `deepseek`。选择 Qwen3.8-27B 或 Flash 时，把 VLM 的模型名和 URL 改为对应服务的实际值，并设置其支持的 provider。

个别模型不支持 `temperature`、`response_format`，或将 `max_tokens` 改名为 `max_completion_tokens`，可增加配置：

```json
{
  "request_options": {
    "temperature": null,
    "response_format": null,
    "max_tokens": null,
    "max_completion_tokens": 1200
  }
}
```

这里是向完整配置增加的字段，不能单独替代完整配置。`null` 表示删除该默认参数。即使关闭服务端 JSON 模式，脚本仍校验返回 JSON。禁止通过 options 覆盖消息、模型、鉴权和流式传输。修改模型、端点、provider 或请求参数后必须使用新的运行目录，不能沿用其他模型的判断缓存。只轮换密钥不改变模型身份。

## 4. 首次建立索引

```powershell
$S = 'skills/image-case-retrieval/scripts'
python -X utf8 "$S/download_encoders.py" --out ./private-data/models
python -X utf8 "$S/lexical_facts.py" --root ./private-data --out ./runs/gallery
```

随包语义排序器需要已有视觉事实特征。新图库首次可运行以下命令补充视觉事实；这一步会调用配置的 VLM、产生费用，之后重复查询可复用同一图库事实：

```powershell
python -X utf8 "$S/lexical_facts.py" --root ./private-data --out ./runs/gallery --vlm-config ./private-data/.secrets/vlm.json --workers 2 --focus 大门 入口 门楼 鸟居 牌坊 园门 动物园 水族馆 水族箱 鱼群
python -X utf8 "$S/semantic_index.py" --gallery ./runs/gallery --model ./private-data/models/bge --out ./runs/gallery/text-index
python -X utf8 "$S/clip_index.py" --root ./private-data --inventory ./runs/gallery/inventory.json --model-dir ./private-data/models/clip --out ./runs/gallery/clip-index
```

本地 BGE 和 Chinese-CLIP 是随 LightGBM 训练特征固定的编码器，与可更换的服务端 LLM/VLM 是两件事。更换这些特征编码器通常需要重训排序器；不能随意替换后沿用原权重。下载脚本固定模型 revision，并把 ONNX 与 tokenizer 放在预期位置。

图库或元信息更换后使用新 gallery 目录。第三方下载会改变文件时间戳，不能直接照搬原机器的 `inventory.json`；按以上命令重建当前清单。完全相同的图片也不代表新模型或新索引已经取得历史分数。

## 5. Excel 两列输入，一条命令输出 fid

创建 `cases.xlsx`，首个工作表第一行为表头：

| 用例编号 | 原始Query |
|---|---|
| Q001 | 找红色汽车 |
| Q002 | 找两个人在海边散步的照片 |

编号应非空、唯一，带前导零的编号请保存为文本。兼容查询表头 `原始 Query`、`原始输入`；多个查询列同时存在会报错，避免读错列。原表其他列保留，但不进入推理。

```powershell
python -X utf8 "$S/run_excel_labeling.py" `
  --input ./cases.xlsx `
  --data-root ./private-data `
  --gallery ./runs/gallery `
  --llm-config ./private-data/.secrets/llm.json `
  --vlm-config ./private-data/.secrets/vlm.json `
  --text-model ./private-data/models/bge `
  --clip-model ./private-data/models/clip `
  --out ./runs/excel-labeling-001 `
  --allow-gallery-update
```

`--allow-gallery-update` 明确允许在当前图库上迁移运行，不代表经过新图库质量验收。首次配置的运行 recipe 标记 `unvalidated_model_or_endpoint_transfer`：它采用已发布 A 的决策策略，不能借用历史分数证明任意新模型同样准确。

结果位于 `runs/excel-labeling-001/标注结果.xlsx`：保留原行序与原列，新增 `fid返回列表`、`处理状态`、`返回图片数`、`无fid图片数`、`异常类型`。fid 顺序与最终排名一致。零返回且成功的用例状态为“已完成”；服务错误为“失败”，尚未运行的用例为“待处理”。服务异常立即停止本批新派发，已完成结果保留。

还会导出 `返回关系明细.csv`，每行列出一个查询—图片关系、排名、fid、内部编号和相对路径。无法确认 fid 时 Excel 列表使用 `[无fid]相对路径`，不会伪造 fid；CSV 的 fid 留空。超过 Excel 单元格容量的列表按完整 fid 拆到续列，合并时列间补一个英文逗号。

默认每批 8 条问题（`--batch-size` 可配置 1–64），同一图片可合并多个独立查询复核，保留融合流程的共享视觉请求能力。状态按批落盘到每条用例；批次故障时本批没有最终结果的用例标记失败，后续批次保持待处理，不把失败当作零返回。

中断后用相同命令续跑；已完成题目核对封存结果后跳过，未完成批次复用同模型的有效中间缓存。变更输入表、模型、批大小或配置后使用新的 `--out`。输出是相关图片列表，不是对全库所有负类逐张进行人工认证；`three_labels` 分支另有难负类入口。

## 6. JSON 查询与高级接口

已有 `{ "Q001": "问题文本" }` 格式 JSON 时，可先用 `initialize_evidence.py --llm-config ... --vlm-config ... --out ./runs/runtime` 生成本地 `policy.json` 和 `recipe.json`，再调用 `evidence_search.py` 的 `--text-config`、`--vision-config`、`--policy`、`--recipe` 等参数。运行 `python "$S/evidence_search.py" --help` 查看完整接口。

已完成独立校准的项目应使用 `freeze_evidence_recipe.py` 绑定校准观察和当前模型契约，而不是把未校准迁移配置写成已验证方案。算法、模型和数据身份均记录在每个任务自己的 recipe 与封存结果中。

## 7. 核验历史结果与故障处理

```powershell
python -X utf8 -m unittest discover -s skills/image-case-retrieval/tests -v
python -X utf8 skills/image-case-retrieval/scripts/ranking_metrics.py --benchmark benchmarks/2026-12-06-evidence-v21/benchmark.json --out ./runs/historical-metrics.json
```

所有离线检查不需要真实模型 API；真实找图任务则需要有效凭据和可用模型。

| 情况 | 处理 |
|---|---|
| 401 / 402 / 403 / 429 或传输失败 | 停止派发，修复授权或额度后由运行者明确续跑，不自动换模型 |
| JSON 无效或被截断 | 有界格式修复，仍无有效结论时保留弃权 |
| 图片被服务审核拒绝 | 登记并不重复发送，不把它当作负例 |
| 缺少模型索引或特征 | 按第 4 节准备，不能用空特征假装同一方法 |
| 文件、模型、参数与封存不一致 | 使用新目录，保留旧结果 |

修订参考上的 **88.82% / 89.70% / 75.32%** 来自指定历史图库和实际 `deepseek-flash + qwen3.8-flash` 的观测；不是 Qwen3.8-27B 或任意其他可配置模型的已测分数。NDCG 尚未到 90%。参考集由 AI 池化审图补全，非人工专家穷尽金标；完整条件见 [评测报告](evaluation-evidence-v21.md)。
