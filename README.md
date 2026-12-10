# PicFound Skills

本实验分支增加可选的四档视觉相关性 prompt，可配置任意兼容视觉模型。配置方法、分级映射及配对验收方式见[图片搜索四档视觉相关性](docs/visual-relevance-prompt.md)。

融合本地图片已有描述、OCR、拍摄时间、地点元信息与视觉检索的可复用 Skill。当前入口组合 LLM 规划、LightGBM 排序、文本证据与 VLM 视觉复核，输出可续跑、可追溯的图片关联结果。LLM 与 VLM 的模型、兼容接口和凭据分别配置，不锁定 DeepSeek、Qwen 或某个模型型号。

## 从 Excel 开始

直接提供包含 **“用例编号”＋“原始Query”** 的 Excel，运行 `run_excel_labeling.py`，即可导出保留原表、追加 **“fid返回列表”** 的新表。支持排名顺序、成功零返回、逐题状态和中断续跑，已有答案列不会进入推理。

- [完整启动指南：安装、下载图库、配置模型、建索引、Excel 标注](docs/quickstart.md)
- [下载当前 main 分支 ZIP](https://github.com/icarus0309/picfoundskills/archive/refs/heads/main.zip)；仓库默认分支是 `main`，不是 `master`。
- [原始图片、所有项目 Excel 与修订参考](https://huggingface.co/datasets/wzyes97/picfound-image-dataset)

当前随包提供融合 A 决策策略和 LightGBM 权重。更换 LLM/VLM 的运行记录会标为未验证迁移，不将历史成绩套用于新模型；平台现有任务使用的旧版本不因本仓更新而自动改变。

## 全库图文检索与高权重评测

2026-12-06 补充：[图文融合精排 A 与独立参考补全](docs/evaluation-evidence-v21.md)。在固定的 153 条可评分历史查询上，修订池化参考的 NDCG@10、微平均精确率、微平均召回率为 **88.82%、89.70%、75.32%**；原 F 成绩分别为 **85.24%、65.16%、73.83%**。NDCG 尚未达到 90% 目标。报告保留同一修订参考下的旧方案对比、匿名有序预测与标签、64 关系配对 token 证据及其局限。

最新补充：[Skill与外部接口的同题排序对照](docs/evaluation-ranking-comparison.md)。主组153条可评分查询，图文＋Qwen的NDCG@10为83.92%，同题外部uembed回放为77.99%；另一组115条重新留出查询，图文排序为74.09%，外部uembed为61.97%。原始汇总、同题归一口径、返回数量差异及历史诊断限制均在报告中列出，可离线重算。

`main`与`three_labels`共同维护检索、模型及评测，三分类差异保留在后者；iCAP固定绑定已发布版本。[维护与发布约定](docs/maintenance.md)

新版对全库生成候选，结合照片像素、标题、摘要、标签和困难负例训练排序器，对具名场馆要求可核对的地点证据。可选用 Qwen 在选择边界逐张复核。高权重覆盖率以修订工作簿 F 列为分母，清单外返回逐张计为多找。

| 查询范围 | 方法 | 精确率 | 高权重覆盖率 | F1 |
|---|---|---:|---:|---:|
| 155 条历史主题留出，153 条可计分 | 原发布模型 | 61.80% | 60.12% | 60.95% |
| 同组 | 新版图文排序＋场馆证据 | 67.90% | 64.92% | 66.38% |
| 同组 | 加 Qwen 单图复核 | 66.44% | 68.38% | 67.39% |
| 另留 120 条，115 条可计分 | 重新训练的词项基线 | 49.77% | 39.93% | 44.31% |
| 同组 | 重新训练的新版图文排序＋场馆证据 | 54.83% | 46.14% | 50.11% |

全自动检索尚未达到精确率和覆盖率同时 90% 的目标。主组已用于历史诊断，场馆开关在看过主组错误后做追加对照。第二组重新按相关查询成组留出并重训。报告给出盲审样本、向量召回增量、阈值上限及各模型的封存结果。[完整对比报告](docs/evaluation-multimodal-v20.md) · [运行指南](skills/image-case-retrieval/references/semantic-reranking.md) · [逐条计数](benchmarks/semantic-ranker/cases.csv)

## 无向量索引的词项模型

仓库随包提供无需向量索引的检索排序器。按主题留出的 155 条查询中，153 条有高权重图片可计分。以 v20 修订标注复评，全库候选覆盖率为 96.37%，最终精确率为 61.80%，覆盖率为 60.12%，F1 为 60.95%。具名场馆可选用逐组地点证据核验。[修订标注与能力复评](docs/evaluation-label-revision-v20.md) · [原实验报告（v19）](docs/evaluation-lexical-ranker.md) · [使用方法](skills/image-case-retrieval/references/lexical-ranker.md) · [逐用例计数（v20）](benchmarks/lexical-ranker/cases-v20.csv)

## 高权重图片检索复测

按 v20 高权重清单复评，前 10 条中，外部 DeepSeek 融合运行的精确率为 49.24%，覆盖率为 79.23%。上一版高权重检索的精确率为 79.04%，覆盖率为 80.65%。后者在第 11–20 条的精确率为 55.64%，覆盖率为 84.84%。每张清单外返回计一次多找。[修订后对比](docs/evaluation-label-revision-v20.md) · [原始评测（v19）](docs/evaluation-high-weight.md) · [运行说明](skills/image-case-retrieval/references/high-weight.md)

## 时间与地点查询

从未参与历史评测的后续查询中，根据 A/B 列筛选全部时间或具名地点条件，共 **162 条**：时间 56 条、地点 95 条、组合 11 条。图库包含 **10,489 张静态图片**。

| 方法 | 用例命中 | 用例命中率 | 已知fid微平均覆盖率 | 返回正关联 |
|---|---:|---:|---:|---:|
| V1 视觉策略＋Qwen | 125/160 | 78.1% | 22.8% | 3,285 |
| V2 描述/元信息/视觉融合＋Qwen | 154/160 | 96.3% | 46.1% | 7,420 |

用例命中只要求找到至少一个预期 fid；已知 fid 覆盖率更能反映是否找回更多已列正例，但仍不是完整语义召回率或真实精确率。V2 保留 V1 正关联，新增结果须由明确结构化条件或多模态复核确认；召回非下降是并集设计的性质，不代表精确率必然提高。

两组使用相同 Qwen 后端。历史 DeepSeek 在前 100 条上的 96% 命中率属于不同查询集，不能直接作为本次提升幅度。服务商图像审核拦截单列为待核实，不算负例。

- [完整时间地点对比报告](docs/evaluation-time-place.md)
- [逐条结果](benchmarks/2026-11-17-time-place/data/cases.csv)、[Excel 对比表](benchmarks/2026-11-17-time-place/comparison.xlsx)
- [V1 矩阵](benchmarks/2026-11-17-time-place/data/baseline_matrix.csv)、[V2 矩阵](benchmarks/2026-11-17-time-place/data/hybrid_matrix.csv)
- [匿名标签与预测集合](benchmarks/2026-11-17-time-place/data/benchmark.json)、[协议与溯源](benchmarks/2026-11-17-time-place/provenance.json)

## 历史 V1/V2 使用方法

- [Skill 入口](skills/image-case-retrieval/SKILL.md)
- [当前 Excel 与模型配置入口](docs/quickstart.md)
- [历史安装与运行说明](docs/usage.md)

在仓库根目录安装依赖，将数据放入 `private-data/`。文本规划密钥保存为 `private-data/.secrets/deepseek.key`；视觉配置通过私有 JSON 指定端点、模型与独立密钥文件，不将真实凭据写入仓库。

```powershell
python -m pip install -r skills/image-case-retrieval/scripts/requirements.txt
python skills/image-case-retrieval/scripts/hybrid_run.py --root ./private-data --out ./runs/demo --limit 10 --vlm-config ./private-data/.secrets/qwen.json
python skills/image-case-retrieval/scripts/score_completed.py --root ./private-data --out ./runs/demo
```

V2 同时使用 `tagIds` 年份、`shootingTime`、`country`、`province`、`city`、`business_terms` 和 `place_terms`。只有纯时间/地点条件且元信息明确匹配时才直接确认；存在视觉对象或属性条件时仍需图像复核。已有描述检索保留全部主题词命中与合格 BM25 候选，不采用固定 top-k 数量截断。

## 离线复核

无需私有照片或 API 密钥：

```powershell
python tools/verify_report.py
python tools/verify_hybrid_report.py
python -m unittest discover -s skills/image-case-retrieval/tests -v
```

公开材料使用稳定图片 ID 和 SHA-256 转换后的 fid，保留评分所需映射，不包含原图、原始 fid、图片文件名、完整描述、GPS 坐标、私有端点或密钥。读者可以独立复算指标；语义和元信息真实性审核仍需要原始数据。

## 历史实验

前 100 条原始验证：[完整报告](docs/evaluation-report.md)、[历史基准数据](benchmarks/2026-11-17)。该实验主视觉流程使用 DeepSeek，累计用例命中 96/100、已知 fid 覆盖 3,075/6,256（49.2%）；Codex 元数据辅助直接审图样本命中 94/100。两种历史方法的输入和覆盖范围不同。

原实验、冻结推理代码和当前成对验证均保留，未使用计分后的标签反向修改预测。
