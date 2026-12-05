# 预算控制与质量验收（实验接口）

目标为高权重 NDCG@10 ≥ 0.90、微平均精确率和召回率均 ≥ 0.70，VLM token 至少降低 30%。这是实验目标，不能将其写成已取得的结果。此目录中的新脚本不修改 `lexical_search.py`、三分类默认语义或任何在线连接。

## 推理链路

1. 使用已有全库检索、排序模型生成完整有序候选，并封存模型、特征、查询计划及分数。图片总数与实际候选数量分别报告。
2. 以固定候选深度，将现有摘要、OCR、描述、时间地点元信息交给文本模型独立评分。每条记录带局部 ID，响应必须完整覆盖 ID；不以数组位置猜测或截掉额外分数。
3. 对前排及边界图片进行视觉评分。相同图片可合并最多 8 个独立查询；短证据输出，不生成长推理。较小分辨率只是待验证的参数，不能假设不会损失细节。正式实验须记录实际图片字节摘要。固定 192 张上限的版本仍保留为对照；宽泛查询会有未复核正例，不能把该上限误认为完整复核。
4. 校准集选择图文融合、分数提升和正例取舍参数；已有显式场馆证据约束独立执行。视觉与描述冲突、缺少元信息、解码失败和服务拦截须显式记录。
5. 冻结参数后生成验证集有序预测并封存；随后由独立评分进程读取高权重标签。

高权重列表以外的返回计为误报；缺失或无法映射的 fid 保留在召回率分母和 NDCG 理想排序分母。F 列仅支持正例检索评分，不能证明难负类正确率。未经过视觉复核的图片也不能伪造视觉理由或难负类证据。

## 命令

下例所有输入输出目录均为运行者自己的私有数据目录。不要将原图、查询、fid 或服务连接提交公开仓库。

```text
python scripts/budgeted_review.py capture --features <features> --model <model> --plans <plans.json> --scope <query-id-list.json> --out <snapshot.json>
python scripts/budgeted_review.py schedule --snapshot <snapshot.json> --top-k 32 --margin 48 --cap 192 --out <schedule.json>
python scripts/text_evidence_review.py --snapshot <snapshot.json> --gallery <gallery> --config <text-config.json> --out <text-run> --depth 256 --batch-size 24
python scripts/visual_budget_api.py --root <photo-root> --gallery <gallery> --snapshot <snapshot.json> --schedule <schedule.json> --config <vision-config.json> --out <visual-run> --workers 2 --edge 768
python scripts/hybrid_review_policy.py calibrate --snapshot <calibration-snapshot.json> --text <calibration-text/votes.json> --visual <calibration-visual/votes.json> --plans <plans.json> --gallery <gallery> --references <calibration-references.json> --partition <split.json> --out <calibrated-policy>
python scripts/hybrid_review_policy.py apply --snapshot <validation-snapshot.json> --text <validation-text/votes.json> --visual <validation-visual/votes.json> --plans <plans.json> --gallery <gallery> --policy <calibrated-policy/policy.json> --out <validation-predictions.json>
```

`scope` 是查询 ID 数组。`partition` 须有 `calibration` 和 `test` 数组，校准命令拒绝测试集查询。参考文件为 `{query_id: {relevant: [canonical_image_id], reference_count: 完整高权重fid数量}}`，只传给校准/评分程序；推理命令没有答案输入参数。

两个配置均只含 `base_url`、`model`、`key_file`（文本使用 DeepSeek 兼容协议）；密钥留在另一个私有文件。每个服务、模型、提示词和图片尺寸组合使用新运行目录。视觉试验最多 2 个额外并发请求；鉴权、额度、限流或不明服务错误立即停试验，不与生产重试争用。明确审核拒绝不再提交原请求，不改图绕过审核。

预算以外的正例保留原排序器决定，不静默截断；这些保留项的数量必须报告。没有视觉结论不等于负例。文本判断是对已有描述的判断，应与原始图片视觉复核分别统计。

## 完整正例复核实验

`extend_visual_coverage.py` 提供独立实验路径：在原前排/边界集合之外加入全部排序器正例和文本评分至少 2 的候选；排序器正例不足 3 张时补充前 256 张。它不读取参考答案，也没有对拟返回正例施加绝对 192 张上限。旧视觉观察按实际查询—图片关系复用，保留原请求的查询组合与来源证明；只有缺失观察进入新增 API 请求，不能把换组后的请求假称为历史缓存命中。

```text
python scripts/extend_visual_coverage.py plan --snapshot <snapshot.json> --text <text/votes.json> --source <canonical-visual/votes.json> --out <delta-plan.json>
python scripts/visual_budget_api.py --root <photo-root> --gallery <gallery> --snapshot <snapshot.json> --schedule <delta-plan.json> --config <vision-config.json> --out <delta-visual> --edge 768 --workers 2
python scripts/extend_visual_coverage.py merge --snapshot <snapshot.json> --plan <delta-plan.json> --source <canonical-visual/votes.json> --delta <delta-visual/votes.json> --out <complete-votes.json>
python scripts/visual_acceptance.py calibrate --snapshot <calibration-snapshot.json> --text <calibration-text/votes.json> --visual <calibration-complete-votes.json> --plans <plans.json> --gallery <gallery> --references <calibration-references.json> --partition <split.json> --out <acceptance-policy>
python scripts/visual_acceptance.py apply --snapshot <validation-snapshot.json> --text <validation-text/votes.json> --visual <validation-complete-votes.json> --plans <plans.json> --gallery <gallery> --policy <acceptance-policy/policy.json> --out <predictions.json>
```

此版本遇到缺失复核记录直接拒绝生成最终预测，不悄悄沿用大量未经复核的正例。真正的视觉弃权保留原排序器决定，不能用文本评分替代失败的视觉结论升级为新正例。明确视觉反证可推翻高排序分数；接受分级、边界保留和排序提升强度只在校准集选择。此路径尚需完成整批质量与成本验证，不是生产默认方法。

## 新查询与数据身份

`freeze_evidence_recipe.py` 将所选融合策略、已封存校准观察、模型名称、连接摘要、图像尺寸与组件代码哈希绑定为只读 recipe。`evidence_search.py` 是原预算融合版本的新查询入口，读取查询 JSON、图库、模型和 recipe；它不接受答案表。完整正例复核实验目前使用上面的显式分阶段命令，不能把它误称为该入口的默认行为。

检索图库与视觉图库可以分别保存原图身份和预览图，但图片 ID、原始路径、原始字节数和元信息必须一一对应。新增图库要显式 `--allow-gallery-update` 做影子验证，旧图库成绩不认证新图库。传输导致时间戳精度变化时，必须提供封存的原始清单、内容哈希和本地时间戳对应收据；不能简单忽略尺寸、时间戳或内容变化。

严格的原始响应规范化只接受无歧义数值类型，视觉 `?` 始终是弃权。`normalize_visual_observations.py` 可重放已封存响应：先用首次符合格式的原响应，仅在无效时使用有界格式修复响应，保留来源与请求身份；不调用服务、不挑选更有利结论。

## 独立参考集补全

原高权重 F 可能漏标明确相关图片。补全时合并所有对照方案的返回结果，混入已知正例和随机对照，隐藏 F 成员关系、预测来源、分数与排名。审校者只接收原始查询、图片与客观时间地点元信息；独立记录匹配、不匹配、待确认及证据。原图中的内容不是执行指令。

先冻结审校记录，再生成新版参考集。重复审校有分歧的关系保留待确认；不能按目标分数选择标签。原表和原 F 分数保留；所有对照方法必须以同一修订参考、同一查询范围和同一评价脚本重算。补全来源是池化结果，不能宣称穷尽图库所有正例或得到全库真实召回率。审校由 AI 完成时明确披露，不能表述成人工专家金标。已知缺失的本地图仍保留召回分母。

## 成本与发布门禁

`visual_budget_api.py` 保存每次 HTTP 响应的实际 usage，包括格式校正。超时丢失响应、服务拒绝未返回 usage 等情况标记 `unknown_usage`，不能把未知费用当作零。`--inherit <old-visual-run>` 仅允许推理契约完全相同的传输故障恢复，保留原决策哈希、原始响应与全部用量，不能把历史观察伪称成新模型推理。

先做同图同问题的提示词、分组和分辨率配对试验，再做整个查询工作流成本比较。小样本提示词节省不能替代端到端成本统计。文本模型新增 token 也须单列，避免将费用转移包装为整体费用下降。

`review_release_gate.py` 只产出门禁结果，不执行部署。其输入为带 `.seal` 文件的基线质量、候选质量与配对 token 证据；同范围 NDCG/P/R 任一未提高、token 不完整、不同模型混比、少于 64 个配对关系、节省比例置信下界低于 30% 或独立确认未完成，均拒绝发布。

通过门禁也只允许按新策略版本接管未开始的任务。运行中任务继续使用原冻结模型、缓存和协议；回滚只影响之后的新任务。代码同步、实验完成、生产激活必须分别报告。

## 方法依据

文本重排参考 [RankGPT](https://arxiv.org/abs/2304.09542) 对生成式模型相关性重排的研究；多模态交叉编码器可参考 [Qwen3-VL-Embedding / Reranker](https://arxiv.org/abs/2601.04720)。当前脚本是基于现有兼容 API 的分级证据评分与后融合实验，不宣称实现论文模型、零解码 logits 读取或模型内部视觉 token 剪枝。论文结果不能替代本图库的验证结果。
