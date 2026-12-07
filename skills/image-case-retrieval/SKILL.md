---
name: image-case-retrieval
description: 根据自然语言或 Excel 用例检索本地图片，融合描述、OCR、时间地点元信息与视觉特征，使用可配置 LLM 规划、LightGBM 排序和 VLM 复核，输出有序 fid 清单并在预测封存后独立评测。适用于批量图片匹配和召回优化。
---

# 本地图片用例检索

## three_labels 分支的三分类

图片与查询的关系使用三个标签，`1` 为正类，`0` 为普通负类，`H` 为难负类。难负类须有容易混淆的相似点，并有证据证明至少一个必要条件不满足。例如查询白猫时，清楚的黑猫可判为难负类。元信息缺失或看不清时保留 `?`，解码失败保留 `E`，范围之外保留 `S`。

新查询入口 `lexical_search.py` 加 `--three-labels-config <视觉配置> --photo-root <数据根目录>`，在检索完成后生成三分类输出。最终输出目录为 `three-labels/`。已有正类沿用封存标签；已有负类经独立单图复核拆分成普通负类和难负类，若视觉复核认为原负类应为正类则标记待核实并记录冲突。未判定图片可经复核得到三种标签中的任一种。保存原判定以便核对。

已有 V1/V2 或新版排序结果可直接运行下列命令。新版排序结果需要 `--gallery` 指向包含 `inventory.json` 和 `weighted_docs.json` 的图库索引。V1/V2 默认使用来源目录的清单；时间地点查询应提供带完整元信息的 `--gallery`。

```powershell
python scripts/three_labels.py --root <数据根目录> --source <已封存预测目录> --gallery <图库索引目录> --out <新三分类目录> --vlm-config <私有视觉配置>
python scripts/score_weighted.py --root <数据根目录> --out <新三分类目录> --legacy
```

默认复核来源中已处理的图片或排序候选。需要遍历全库时加 `--all-images`，调用规模为用例数乘以图片数。同目录可续跑，完整输出封存后复用。进程被强制终止遗留 `running.lock` 时，确认该目录对应进程已停止后删除此锁再续跑。

`labels.csv` 包含原状态、新标签、判定理由、相似点与排除条件；`hard_negatives.csv` 提供难负类清单；`matrix.csv` 包含三类及处理状态；`predictions.json` 和封存文件供评分使用。旧预测仅用于确定范围及差异审计，视觉判定请求只接收查询、原图及指定元信息。F 列只进入评分，正类计入检索返回，普通负类和难负类均不计入正类。F 列只有正例参考，三分类准确率需要另外提供三类人工标注。目前历史二分类指标不能作为难负类准确率。

## 当前 Excel 与可配置模型入口

用户提供“用例编号”和“原始Query”两列 Excel 时，使用 `scripts/run_excel_labeling.py`，通过 `--llm-config` 和 `--vlm-config` 分别指定模型名、兼容服务、provider 与私有凭据。模型不固定为 DeepSeek 或 Qwen；通用兼容服务使用 `provider=openai`，供应商扩展参数按实际服务配置。完整安装、下载图库、编码器与建索引步骤见[启动指南](https://github.com/icarus0309/picfoundskills/blob/main/docs/quickstart.md)。

此入口使用已发布 A 的决策策略，保留原表并追加“fid返回列表”和逐题状态。推理只接收编号与查询；不读取答案列作为检索条件。更换模型或请求参数使用新输出目录；不得继承其他模型缓存或历史分数。`initialize_evidence.py` 生成的迁移 recipe 明确标为尚未独立验证，不将其伪称为校准证明。服务异常时停止本批新派发，已完成记录保留，不能将失败填写为成功零返回。

将查询工作簿与本地图片库建立关联，输出相关图片、证据、矩阵和可复查页面。扩展说明见 [数据与运行文档](https://github.com/icarus0309/picfoundskills/blob/main/docs/usage.md)；独立安装的核心接口以本文件和 `scripts/` 为准。

## 多模态精排与单图复核

质量与 token 联合优化入口见 [预算控制与验收](references/budgeted-review.md)。该入口独立封存全候选排序、文本证据评分与视觉评分，命令行原默认行为保留。[精排 A 发布说明](https://github.com/icarus0309/picfoundskills/blob/main/docs/evaluation-evidence-v21.md) 保留使用者批准的平台发布范围、修订与原 F 双口径、匿名复算数据和未达成项。NDCG 未到 90%，整批成本和新增图库质量尚未完整认证；校准成绩、缓存重放和小样本 token 试验不能单独证明正式达标。其他候选仍按同范围质量与完整成本门禁检验，不将本次明确批准泛化为所有新策略获准上线。

按 F 列高权重清单交付图片时，先建立全库候选，再按已校准的模型比较查询与标题、摘要、标签或像素。直接运行新查询用 `scripts/lexical_search.py`，附加向量索引和随包模型按[多模态运行指南](references/semantic-reranking.md)配置。控制多找时同时报告微平均精确率、F 列覆盖率及实际多找数。随新图文模型默认核对具名场馆证据。需要提高覆盖时，对新查询命令同时传入 `--photo-root` 和 `--review-config`，可运行已经校准的 Qwen 复核流程。若需独立审查边界图片，可用 `scripts/boundary_review.py` 封存逐图判读，再应用固定决策。[实测结果与上线范围](https://github.com/icarus0309/picfoundskills/blob/main/docs/evaluation-multimodal-v20.md)

## 全库检索与高权重排序

按主题留出评测或要求尽量避免 embedding 时，可使用全库倒排索引和随包提供的轻量排序器。新查询入口为 `scripts/lexical_search.py`，按需一次性补充视觉事实。每个返回结果带有证据字段。已有视觉复核方法也保留作对照。[运行方法、训练和复测](references/lexical-ranker.md)

## 高权重检索

要求按“高权重预期fid”评分、扩大找图覆盖并处罚多找时，使用 `weighted_retrieval.py` 与 `score_weighted.py`。评分按表头识别高权重列，本地 v19 在 F 列。每张返回的清单外图片均计入精确率分母。默认历史 V1/V2 报表仍按 D 列复现。[高权重检索命令、证据来源与评测口径](references/high-weight.md)

## 输入与入口

数据根目录包含：

- `E2E_1321cases_1w_data_v19.xlsx`：首个工作表，A 列为用例 ID、B 列为查询、D 列为评测用已知正例 fid。
- `ES_byFileType_user10_20261117170358.xlsx`：至少包含 `fid`、`fileName`、`fileSize`；时间条件使用 `shootingTime`。
- `图片/`：按类别划分的图片目录；目录内 `.txt` 可提供目录说明。

时间同时参考 `tagIds` 的年份和 `shootingTime`；地点使用 `country`、`province`、`city`、`business_terms`、`place_terms`。字段缺失或冲突单列，不能默认画面外观能够证明拍摄地点。

先确定查询范围，通常每批十条。DeepSeek 文本规划凭据使用 `<root>/.secrets/deepseek.key` 或 `--llm-key-file`。Qwen 视觉配置文件包含 `base_url`、`model`、`key_file`，密钥单独存放于该文件所指向的私有文件，不能写入脚本、报告或版本库。配置示例：

```json
{"base_url":"https://<workspace>.cn-beijing.maas.aliyuncs.com/compatible-mode/v1","model":"qwen3.8-27b","key_file":"qwen.key"}
```

```powershell
python -m pip install -r scripts/requirements.txt
python scripts/hybrid_run.py --root <数据根目录> --out <输出目录> --offset 0 --limit 10 --vlm-config <私有配置文件>
python scripts/score_completed.py --root <数据根目录> --out <输出目录>
```

`--offset` 从零开始；`--limit` 是数量。非连续用例可通过 `--cases-file` 提供 `cases` 数组，每项保留原始 `id` 和 `query`；必须与 A/B 列一致，数量与 `--limit` 相同。默认文本模型 `deepseek-flash`，视觉模型由私有配置指定。替换服务后先验证视觉输入和 JSON 兼容性。

`run.py` 保留 V1 单批入口；`hybrid_run.py` 在同一 VLM 下生成 V1 视觉策略和 V2 混合策略的成对预测。两种方法共享已完成的视觉分支，不能当作独立双倍调用计算成本。

## V1/V2 检索约束

1. 推理只读取用例 A/B 列；D 列及其他答案列不进入目录规划、筛选、复核或候选规则。
2. 清点图片与非图片。HEIC/HEIF 由 pillow-heif 解码，LIVP 提取静态图，ARW/DNG 使用 rawpy。解码失败保留 `E`，不能转为负例。
3. 视觉分支根据目录和说明规划候选目录，以 12 图拼图筛选，再使用长边不超过 1200 像素的独立图片复核。Qwen 复核请求每次一张图，两种方法使用相同设置。
4. 含视觉条件的正式相关结果必须经过单图复核；纯结构化条件的例外见第 6 项。模糊细节、时间缺失或冲突保留 `uncertain`。年份不得由像素猜测；元数据本身也可能需要核查。
5. V1 视觉基线不读取已有图片语义描述；V2 对全库描述/OCR执行主题词与同义词精确检索，并加入中文双字 BM25 候选，取与视觉候选的并集。输入差异须在报告中披露。
6. 没有额外视觉条件且所有明确结构化年份/地点条件匹配时，可直接元信息确认；有对象、颜色、关系或未解析的时间条件时仍需复核。地点或年份明确不等于必须在画面出现文字招牌。
7. V2 保留基线正关联，因此正例召回非下降是并集性质，不代表精确率得到保证。不采用固定 top-k 数量截断；未搜索、描述缺失和模型筛选仍可漏召回。

## 续跑与失败处理

`hybrid_run.py` 仅推理与封存；`score_completed.py` 检查全部批次完成及预测哈希后，才读取 D 列进行成对评分。不得在其他批次预测未完成时提前评分或根据答案调整条件。

使用相同输出目录续跑；输入、用例范围、模型、端点或推理规则改变时使用新目录。冻结协议和代码快照在输出根目录。仅修复执行基础设施时，也必须保留修改前快照与变更说明，不能覆盖历史证据。不要并发启动两个主运行进程写入同一输出目录。

缓存保存成功响应、模型返回名称、用量与图像摘要。临时 JSON/JPEG 原子替换，缩略图按稳定图片 ID 加锁。鉴权、余额及普通非重试 HTTP 错误停止该 API 会话；传输错误最多三次。图像审核 `data_inspection_failed` 单独处理：不再提交被拦截图片，保守登记受影响图像并标待核实，其他请求继续。不能改图绕过拦截，也不能把拦截视为不相关。

单图响应先严格核对图片和查询编号；去除说明、输入回显及完全相同的重复记录，不改变判断状态。校正重试两次仍无有效结论时，登记 `schema_abstentions/` 并标待核实，不能从冲突结果中挑选有利判断。两组使用相同处理，并在报告中披露数量。

服务商明确报告 JSON 输出生成中止时，记录 `provider_generation_errors/` 并有限重试；不能将所有 HTTP 400 都视为可重试。目录规划的编号或目录名不合法时，只按原始输入校正，不手工替模型选择目录。

对于客户端自行构造的图像 data URI，服务若明确返回 URI 解析错误，可保持原图和查询不变有限重试，记录 `provider_media_errors/`。耗尽后单列为待核实，不执行编号校正重试，也不视为内容审核拦截。`runtime_diagnostics/` 保存已脱敏的服务错误，属于本地诊断材料，不直接发布。

拼图响应在普通编号校正后仍不合法、导致 `screen` 中止时，可执行下列辅助脚本，再用相同主命令续跑。它只处理已有失败响应，使用更清楚的编号与格子映射重筛，保存原缓存和修复日志；不会重做已成功图批或改动查询标准。加 `--watch` 可与主进程并行等待失败图批。

```powershell
python scripts/repair_screen_identifiers.py --root <数据根目录> --out <输出目录> --vlm-config <私有配置文件>
```

## 评测与交付

补算 NDCG、Top1、P@K、R@K 时，使用封存的有序返回列表和 `scripts/ranking_metrics.py`。不要将无序标签集合当作已有排名。查询范围、标签版本、图片身份与宏／微平均必须对齐后再比较。[排序评测格式与口径](references/ranking-evaluation.md)

预测封存后，评分阶段按文件名及字节大小建立 fid 映射。歧义或缺失映射单列。D 列允许多个逗号、分号或换行分隔的 fid；每个用例内去重。

- 用例命中率：至少一个预期 fid 出现在返回集合中的用例占比。
- 已知 fid 覆盖率：各用例已命中的预期 fid 数之和除以预期 fid 数之和。
- 同时报告返回关联数、待核实数、本地无法映射数量及输入范围。
- 只有正例标签时，不能据此计算真实 precision 或全部相关图片的完整 recall。
- 开发集与新增验证集分开统计；查询近义重复、人工候选辅助方式及审图覆盖范围必须披露。
- 计分后发现标签冲突应保留原始成绩，单独输出诊断，不删除困难项或回写答案提高分数。

混合运行根目录包含 `protocol.json`、`inventory.json`、`corpus_metadata.json`、`frozen_code/`、`prediction_completion.json` 和服务商拦截登记。各 `batch-*/visual-v1/`、`batch-*/hybrid-v2/` 保存预测、矩阵、封存与后续评分；`scoring_summary.json` 汇总两种方法。共享 `cache/` 位于批次目录，`metadata_candidates.json` 记录文本和结构化候选来源。

矩阵：`1`=视觉复核或明确结构化条件确认相关；`0`=拼图筛选或单图复核未命中；`?`=待核实；`E`=解码失败；`S`=目录未搜索；空白=该用例未运行。`0` 不能等同于精细人工负例，`S` 和空白不能改成 `0`。
