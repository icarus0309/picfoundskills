"""Render the public comparison from verified, anonymized historical results."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'benchmarks/ranking-comparison-20261201'


def main():
    groups = json.loads((DATA/'summary.json').read_text(encoding='utf8'))
    peer = json.loads((DATA/'peer-reported.json').read_text(encoding='utf8'))
    labels = {'skill_lexical': '历史平台词项模型', 'skill_multimodal': '图文排序＋场馆证据',
              'skill_multimodal_qwen': '图文＋场馆证据＋Qwen单图复核',
              'skill_lexical_retrained': '重新训练的词项基线',
              'skill_multimodal_retrained': '重新训练的图文排序＋场馆证据',
              'api_default': '外部接口 default（历史回放）', 'api_uembed': '外部接口 uembed（历史回放）'}
    pct = lambda x: '—' if x is None else f'{100*x:.2f}%'
    a = groups['primary_v20']['skill_multimodal_qwen']
    b = groups['primary_v20']['api_uembed']
    c = groups['secondary_v20']['skill_multimodal_retrained']
    d = groups['secondary_v20']['api_uembed']
    n = lambda r: r['macro']['ndcg_at_10_high']['value']
    lines = ['# 图片搜索：本地Skill与外部服务的可复核对照', '',
             '## 结论', '',
             f"在相同历史主组、相同v20高权重标签及统一图片身份计分下，图文＋Qwen方案NDCG@10为{pct(n(a))}，外部uembed返回为{pct(n(b))}，相差{100*(n(a)-n(b)):.2f}个百分点。另组重新训练的115条可评分查询，图文排序为{pct(n(c))}，外部uembed为{pct(n(d))}，相差{100*(n(c)-n(d)):.2f}个百分点。",
             '结果支持本地方案在该图库和这两组查询中具有较好的排序与正例取舍能力。整体找全仍有明显提升空间，不能据此认定已达到双90%或对全新图库同样有效。', '',
             '## 数据与比较方式', '',
             '- 本地预测来自2026年11月的封存实验，核对固定提交77ae931所引用的预测哈希；没有重新生成结果。图库10,489张。',
             '- 外部服务预测来自2026-12-01封存的完整v19运行，default与uembed均请求top_k=99。这里按历史问题编号抽取全部对应问题，再用相同v20标签回放评分，没有重新请求接口。',
             '- 主组155条，153条高权重非空，4,604个F列fid关系；另组120条，115条高权重非空，5,249个关系。全部问题均保留，空高权重查询的排序指标为N/A。',
             '- 两组同题表按本地照片身份统一：可映射的fid变成相同图片ID；同一照片的多个返回保留首项并去重；无法映射的fid保留其SHA-256独立身份，未从结果或参考分母删除。参考分母仍是每题完整F列fid数量。主组39、另组192个参考关系无法映射到本地照片。',
             '- 该归一化用于对齐图片检索任务，区别于后文全量原始fid口径；并未证明两套服务的实际图库、索引、生成时间和查询理解版本完全相同。', '',
             '## 主组：153条可评分查询', '',
             '| 方法 | NDCG@10 | Top1 | P@10 | R@100 | Hit@10 | 精确率（微） | 召回率（微） | 平均返回/有效题 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def row(name, r):
        macro = r['macro']
        vals = [macro[k]['value'] for k in ['ndcg_at_10_high', 'top1_acc', 'p_at_10_high', 'r_at_100_high', 'hit_at_10']]
        vals += [r['micro']['precision'], r['micro']['recall']]
        return '| '+labels[name]+' | '+' | '.join(pct(v) for v in vals)+f" | {r['micro']['returned']/r['high_weight_queries']:.2f} |"
    for name, result in groups['primary_v20'].items():
        lines.append(row(name, result))
    lines += ['', '整体精确率也受到返回数量策略影响：Skill经过阈值选择返回正例，接口保留其实际返回集合。固定前10位的NDCG、Top1、P@10与Hit@10用于补充观察排序质量，不能只按整体精确率评优。', '',
              '## 另一组：重新留出并训练的115条可评分查询', '',
              '| 方法 | NDCG@10 | Top1 | P@10 | R@100 | Hit@10 | 精确率（微） | 召回率（微） | 平均返回/有效题 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, result in groups['secondary_v20'].items():
        lines.append(row(name, result))
    lines += ['', '本地两种模型均排除本组及相连核心词后重训。它衡量同图库中的主题迁移，仍不是全新客户图库测试。本组没有同配置Qwen单图复核成绩。', '',
              '## 全量v19：当前接口基线与外部参考汇总', '',
              '本表沿用原工程的fid身份和查询宏平均规则。共1,321条，1,294条有高权重。两轮真实响应已用原工程逐题判定及汇总函数复算一致。外部参考只有委托方提供的汇总，没有逐题返回、工作簿指纹、调用时间及并发数，因此标为参考值，未混入上面两张同题表。', '',
              '| 指标 | 本轮default | 本轮uembed | 外部参考uembed（仅汇总） |', '|---|---:|---:|---:|']
    fields = [('ndcg_at_10_high','NDCG@10'),('top1_acc','Top1准确率'),('top10_acc','Top10准确率'),
              ('top10_consistent','Top10连续正样本准确率'),('r_at_10_high','高权重R@10'),
              ('r_at_50_high','高权重R@50'),('r_at_100_high','高权重R@100'),('p_at_10_high','高权重P@10'),
              ('p_at_30_high','Top30精确率'),('precision_strict','严格精确率（查询宏平均）'),
              ('hit_at_10','Hit@10'),('function_pass','function通过率')]
    full = groups['full_api_v19']
    for key, title in fields:
        vals = [full[name]['macro'][key]['value'] for name in ['api_default','api_uembed']]
        vals.append(peer['metrics'][key])
        lines.append('| '+title+' | '+' | '.join(pct(v) for v in vals)+' |')
    for key, title in [('mean_ms','平均时延（ms）'),('p95_ms','P95时延（ms）')]:
        vals = [full[name]['latency'][key] for name in ['api_default','api_uembed']]+[peer['latency'][key]]
        lines.append('| '+title+' | '+' | '.join(f'{v:.1f}' for v in vals)+' |')
    lines += ['', '上面整体精确率/召回率是关系微平均；本表严格精确率是逐题宏平均，空返回的None依原工程规则排除。不同平均方式不能当成同一指标直接计算增益。Skill历史没有同口径的完整端到端时延记录，不用局部模型耗时或缓存耗时替代。', '',
              '## 适用范围', '',
              '- 主组已有历史诊断，场馆规则在审查主组错误后加入，故主组不属于全新盲测；另外一组的重新留出结果需同时呈现。',
              '- Qwen是qwen3.8-27b单图边界复核，主要增补正例，保留原目标排序；部分补回项无目标排序分并位于列表末尾。这不是Qwen3-VL-Reranker试验。',
              '- 截至11月30日的历史部署核对，iCAP原有图库入口使用词项排序器，不能把本地图文成绩冒充当时线上端到端成绩。仓库同步、配置完成和生产激活分别记录。',
              '- three_labels只把负例拆为普通负例和难负例。难负类需要专门标签验证，NDCG不是三分类准确率。',
              '- 964是旧模型实际参与训练的查询数，图库是10,489张；153是可评分查询数，不是只有153张图片参与检索。', '',
              '## 离线复核与数据保护', '',
              '公开数据仅含匿名图片ID、SHA-256 fid身份、查询编号、有序预测及评分参考；不包含原始查询文本、图片、原始fid、私有端点或凭据。', '',
              '```powershell', 'python tools/verify_ranking_report.py',
              'python tools/render_ranking_comparison.py', '```', '',
              '[匿名有序数据](../benchmarks/ranking-comparison-20261201/benchmark.json) · [全部指标](../benchmarks/ranking-comparison-20261201/summary.json) · [外部参考声明](../benchmarks/ranking-comparison-20261201/peer-reported.json) · [原图文实验](evaluation-multimodal-v20.md)']
    (ROOT/'docs/evaluation-ranking-comparison.md').write_text('\n'.join(lines)+'\n', encoding='utf8', newline='\n')
    print('Rendered docs/evaluation-ranking-comparison.md')


if __name__ == '__main__':
    main()
