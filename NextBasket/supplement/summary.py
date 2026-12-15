"""Write a concise Chinese lab note using only the verified validation tables."""
from measures import *
import re

names={'sasrec':'SASRec','semantic':'语义 ID','permuted':'置换 ID',
       'repurchase':'全历史复购 + 热门度补位','repurchase_sasrec':'全历史复购 + SASRec 补位',
       'repurchase_semantic_beam50':'全历史复购 + 语义 ID 补位',
       'recent20_frequency':'最近 20 篮频次','recent20_decay_id_tie':'时间衰减，同分按商品 ID',
       'recent20_decay_popularity_tie':'时间衰减，同分按热门度','history_popularity':'复购融合热门度',
       'history_semantic':'复购融合语义 ID','history_permuted':'复购融合置换 ID',
       'exact_semantic':'语义 ID 全目录','exact_permuted':'置换 ID 全目录',
       'semantic_minus_permuted':'语义 ID − 置换 ID','semantic_minus_sasrec':'语义 ID − SASRec'}
def interval(r):
    return f'{r.delta:+.5f} [{r.low:+.5f}, {r.high:+.5f}]'

def main():
    stage=HERE/'stage1'
    audit=read(OUT/'verified_grid.json')
    comp=read(OUT/'comparison.json')
    assert audit['checks']==11 and audit['passed'] and comp['total_epochs']==55
    assert comp['audit_sha256']==sha(OUT/'verified_grid.json')
    assert comp['analysis_sha256']==sha(HERE/'compare.py') and comp['measures_sha256']==sha(HERE/'measures.py')
    assert all(sha(OUT/f)==h for f,h in comp['derived'].items())
    for f in [stage/'checks.json',stage/'fusion/checks.json']:
        assert read(f)['passed']
    assert all(sha(stage/f)==h for f,h in read(stage/'checks.json')['derived_csv'].items())
    assert all(sha(stage/'fusion'/(f+'.jsonl'))==h for f,h in read(stage/'fusion/checks.json')['prediction_sha256'].items())
    w=pd.read_csv(OUT/'a2_5_minus_20.csv').set_index(['model','group','metric'])
    a=pd.read_csv(OUT/'a4_seeds.csv').set_index(['method','metric'])
    s=pd.concat([pd.read_csv(stage/'summary.csv'),pd.read_csv(stage/'fusion/summary.csv')]).set_index('method')
    f=pd.read_csv(stage/'fusion/paired.csv').set_index(['method','reference','metric'])
    p=pd.read_csv(stage/'paired.csv').query("group=='all'").set_index(['method','reference','metric'])
    curves=pd.read_csv(OUT/'learning_curves.csv')
    raw=pd.read_csv(OUT/'neural_validation.csv')
    pref=pd.read_csv(OUT/'a4_common_misses.csv')
    assert len(raw)==11 and len(curves)==55 and curves.selected.sum()==11
    assert len(pref)==6
    def wins(col):
        both=pref.pivot(index='seed',columns='method',values=col)
        return int((both.semantic>both.permuted).sum())
    lines=[]
    add=lines.append
    add('# SI 650｜第一、二阶段验证集实验记录\n')
    add('**结论**　语义 ID 在三个训练种子下都优于置换 ID。加入强复购分数后，种子 650 的两种编码差距明显缩小。缩短历史窗口有利于 SASRec，语义生成器没有表现出相同趋势。\n')
    add('本次新增 8 组训练，复用已核验的 3 组原结果。20,555 个训练样本，3,636 个验证篮，其中 70 篮没有目录内目标。总体指标基于 1,713 位顾客的 3,566 个有效篮。所有新增结果均为验证集补充分析，保留原正式测试协议。\n')
    add('## 第一阶段　语义编码、简单基线与复购补位\n')
    add('![两条排序路径](figures/ranking_paths.png)\n')
    add('### RQ1　语义 ID 在哪里有帮助？\n')
    add('固定种子 650。下表均为语义 ID 减置换 ID，方括号为按顾客配对的 95% 区间。\n')
    add('| 排序方式 | nDCG@10 差值 | Recall@20 差值 |\n|---|---:|---:|')
    for label,source,prefix in [('束搜索，宽度 20',p,''),('全目录联合概率',f,'exact_'),('相同复购公式',f,'history_')]:
        values=[interval(source.loc[prefix+'semantic',prefix+'permuted',m]) for m in ACCURACY[:2]]
        add(f'| {label} | {values[0]} | {values[1]} |')
    add('\n全目录打分覆盖 4,226 件商品。融合时固定最近 20 篮、衰减 0.9 和权重 0.1。复购项为 log(1 + 衰减频次)，再加 0.1 倍来源的对数分数。沿用原验证集选定的参数。融合后的区间跨零，现有数据不足以确认编码仍有额外收益。\n')
    add('### RQ2　复购与首次购买如何权衡？\n')
    add('| 方法 | nDCG@10 | Recall@20 | 复购召回 | 首购召回 | 首购命中篮 |\n|---|---:|---:|---:|---:|---:|')
    for k in ['repurchase','repurchase_sasrec','repurchase_semantic_beam50','recent20_frequency','recent20_decay_id_tie',
              'recent20_decay_popularity_tie','history_popularity','history_permuted','history_semantic','sasrec','permuted','semantic']:
        x=s.loc[k]
        add(f'| {names[k]} | {x.ndcg_at_10:.5f} | {x.recall_at_20:.5f} | {x.repeat_recall20:.2%} | {x.explore_recall20:.2%} | {int(x.baskets_hitting_new)} |')
    add('\n复购召回在 3,257 个含复购目标的篮上算，首购召回和首购命中率在 2,826 个含首次购买目标的篮上算。首购指该顾客在已观测的全部历史中未买过，同一篮可进入两组。所有召回和命中取前 20 名。\n')
    add('A3 完整保留买过商品的频次顺序，仅在候选不足时补位。有效篮中 358 个有余位，151 个可能影响前 10 名。与热门度补位相比，两种神经方法都实际改变了 350 份前 20 名列表。SASRec 补位新增 20 个、失去 11 个首购命中篮，语义补位新增 18 个、失去 10 个。两者的首购命中率差值区间都跨零。保留复购优先的规则限制了新商品的展示机会。\n')
    add('![复购与首次购买](figures/rq2_recall.png)\n')
    add('## 第二阶段　A2 历史长度消融\n')
    add('在训练和验证两端同时改变可见历史。保留相同的 20 个位置、填充宽度和模型规模。两组使用种子 650、相同训练样本和批次顺序。窗口截短到最近 5 篮后，9,904 个训练样本及 2,482 个验证样本的输入变短，其中 2,423 个验证篮有效。\n')
    add('| 模型与样本 | 5 篮 nDCG@10 | 20 篮 nDCG@10 | 5 减 20 及 95% 区间 | Recall@20 差值 |\n|---|---:|---:|---:|---:|')
    for model in ('sasrec','semantic'):
        for group,label in [('all','全部'),('gt5','历史 >5'),('le5','历史 ≤5')]:
            r=w.loc[model,group,'ndcg_at_10']
            q=w.loc[model,group,'recall_at_20']
            add(f'| {names[model]} · {label} | {r.left:.5f} | {r.right:.5f} | {interval(r)} | {q.delta:+.5f} |')
    add('\nSASRec 的复购召回增加 1.16 个百分点，首购召回仅增加 0.17 个百分点，后者区间跨零。语义生成器在长历史组的 nDCG@10 更偏向 20 篮。短历史组的预测输入相同，但两组模型分别训练，权重会不同。窗口结果只涵盖一个训练种子。\n')
    add('![历史长度消融](figures/a2_history.png)\n')
    add('## 第二阶段　A4 多随机种子\n')
    add('固定最近 20 篮、RQ-KMeans 码表及商品到码元组的置换。每个种子下两个生成器的初始参数和每轮训练顺序都已逐一核对。表中标准差为三个训练种子的样本标准差，差值先按同一个种子配对再汇总。\n')
    add('| 方法 | 指标 | 650 | 651 | 652 | 均值 ± 标准差 |\n|---|---|---:|---:|---:|---:|')
    for m,label in [('ndcg_at_10','nDCG@10'),('recall_at_20','Recall@20')]:
        for k in ['sasrec','semantic','permuted','semantic_minus_permuted','semantic_minus_sasrec']:
            row=a.loc[k,m]
            add(f'| {names[k]} | {label} | {row.seed650:.5f} | {row.seed651:.5f} | {row.seed652:.5f} | {row["mean"]:.5f} ± {row.sample_sd:.5f} |')
    add('\n语义模型的 nDCG@10 在三个种子下都低于 SASRec，平均低 0.00903。两者的 Recall@20 更接近，语义模型在种子 650 和 652 上略高，在种子 651 上较低。\n')
    add('三个种子只检查训练随机性。固定置换无法反映重新抽取置换或重新聚类的波动。原训练按种子加轮次打乱数据，因此不同种子在错开的轮次可能复用同一排列。\n')
    add('![训练种子比较](figures/a4_training_seeds.png)\n')
    add(f"共同漏检的商品按同一语义码表核算。语义 ID 第一位前缀覆盖率较高的种子有 {wins('first_token_rate')}/3 个，前两位同时匹配的覆盖率较高的种子有 {wins('two_token_rate')}/3 个。前缀相近不计为购买命中，也会受到簇大小和列表构成影响。详见[两种前缀结果](tables/a4_common_misses.csv)。\n")
    add('## 核验与限制\n')
    add('- 所有训练均为 5 轮，验证集 nDCG@10 最大者入选，同分选较早轮次。11 份验证排名均通过权重回放和独立重评分，均有 3,636 份完整前 20 名结果，商品有效且无重复。原始 SASRec 650 的初值按种子重建，原日志未记录其初始哈希。')
    add('- 区间使用 5,000 次顾客配对重采样，种子 650，按篮平均。区间未做多重比较校正，也未计入选择最佳轮次的影响。')
    outliers=[f'{names[r.model]} 种子 {r.seed} 第 {r.epoch} 轮' for r in curves[curves.timing_outlier].itertuples()]
    if outliers:
        add('- '+ '、'.join(outliers)+'的原始计时包含长时间停顿，已保留并标记。训练完整性按批次顺序、学习曲线和回放核验，未比较耗时。')
    add('- [复现说明](README.md) · [神经实验明细](tables/neural_validation.csv) · [全部独立核验记录](tables/verified_grid.json) · [A3 配对区间](stage1/paired.csv) · [固定融合对照](stage1/fusion/paired.csv) · [各个种子区间](tables/a4_paired.csv)')
    content='\n'.join(lines)+'\n'
    assert all((HERE/x).is_file() for x in re.findall(r'\]\(([^)]+)\)',content))
    (HERE/'results.md').write_text(content,encoding='utf8')
    print('Summary links verified')

if __name__=='__main__':
    main()
