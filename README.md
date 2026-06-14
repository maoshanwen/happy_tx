# 惨败后我的一些想法

tx_happy 这个项目本质上是一个类似 autoresearch 的探索：
把天池和 Kaggle 的优秀方案迁移到腾讯 baseline，然后做不同创新点的尝试和总结。

这次落地里，最大问题不是想法不够多，而是自动化链路没完全打通。
因为腾讯侧只能远程提交代码，最后这一段自动化没接上。

## 我们这次实际做了什么

1. 13 个单点创新。
2. 10 组组合创新。

## 这次溃败的核心原因

我们这次做的是横向组合。
按理更合理的路径是：先确认一个有效点，再在这个点上叠加下一个点，走树状创新，而不是平铺组合。

## 关键启发

1. 在有限尝试里（腾讯每天只有两次评估机会）进行不断的auto-research，通常只能拿到一个微小局部最优。最开始选中的创新点是一个大涨点，后续与其他点组合后并不一定继续涨。也许存在很多小涨点可以持续叠加并达到更优结果，但在尝试次数受限时，往往拿不到这个答案。反过来说，如果把尝试次数放到足够大，理论上会更接近最佳结果。
2. 放开尝试次数通常会更好，但时间成本怎么衡量？这也是为什么我认为大模型预判与剪枝很关键：沿着思维链条先判断哪些点一看就不太可能起作用，可以大幅缩短试错时间。但这个「不起作用的点」怎么判断，本质上又依赖数据源质量和模型是否具备足够深入的思考能力。
3. 假设我们烧了很多 token，而且每次实验都拿到小涨点（我们这次确实是这样），长期来看它到底值不值？。这里存在很强的隐性成本：1.高质量、可持续的长期数据并不容易获得。2.依赖大量试错堆出来的提升，在短期成本上往往高于有经验工程师的人工判断。但如果未来 agent 能深入现实推荐链路每一层（其实这才是真正难办到的）、像人一样持续追 badcase，这条路我依然认为未来可期。

---

# 项目实验结果总览

本 README 以 [EXPERIMENTS.md](./EXPERIMENTS.md) 为主，实验结果与组合建议请优先查看该文件。

---

# 实验结果记录表

> 本文件用于追踪各分支的创新点及远程训练结果，便于筛选有效创新点进行组合。  
> Loss 和 AUC 均为图片，请在对应列填写图片相对路径或外部链接。

## 分支列表

| 分支名 | 创新点描述 | 训练 Loss 图 | 验证 Loss 图 | AUC 图 | 评测分数 | 结果 | 组合建议 | 备注 |
|--------|-----------|-------------|-------------|--------|----------|------|----------|------|
| baseline/initial | 原始代码，无修改 | - | - | - | 0.808259 | 基线 | 基线对照 | - |
| a_1 | 商品区分冷热商品 | ![train](data_result/a_1_loss.png) | ![val](data_result/a_1_logloss.png) | ![auc](data_result/a_1_auc.png) | 0.813151 | 有效 | 可作为基座，与ai-03/09/10互补 | 分数最高，训练稳定 |
| feature/ai-01-post-IP1-20260430 | 历史感知衰减重排，购买行为加权 | ![train](data_result/ai_1_loss.png) | ![val](data_result/ai_1_logloss.png) | ![auc](data_result/ai_1_auc.png) | 0.806924 | 无效 | 避免使用，与ai-03互斥 | 低于基线 |
| feature/ai-02-arch-IP1-20260430 | 二阶特征交互层 | ![train](data_result/ai_2_loss.png) | ![val](data_result/ai_2_logloss.png) | ![auc](data_result/ai_2_auc.png) | 0.808644 | 微有效 | 不建议组合，训练有尖峰 | 提升极小，训练不稳定 |
| feature/ai-03-eval-IP2-20260430 | 最近K行为衰减重排 | ![train](data_result/ai_3_loss.png) | ![val](data_result/ai_3_logloss.png) | ![auc](data_result/ai_3_auc.png) | 0.812515 | 有效 | 可与a_1、ai-10组合 | 分数高，训练稳定 |
| feature/ai-04-post-IP2-20260430 | 低置信样本热门回拉门控 | ![train](data_result/ai_4_loss.png) | ![val](data_result/ai_4_logloss.png) | ![auc](data_result/ai_4_auc.png) | - | 待验证 | val指标不错，可尝试组合 | 待补评测分 |
| feature/ai-05-feature-IP2-20260430 | query-ad余弦相似度+二阶交互 | ![train](data_result/ai_5_loss.png) | ![val](data_result/ai_5_logloss.png) | ![auc](data_result/ai_5_auc.png) | 0.806618 | 无效 | 避免使用，训练不稳定 | 训练loss有尖峰(1.8) |
| feature/ai-06-post-IP3-20260430 | 分块推理内存保护 | ![train](data_result/ai_6_loss.png) | ![val](data_result/ai_6_logloss.png) | ![auc](data_result/ai_6_auc.png) | - | 待验证 | 待补评测分后再判断 | - |
| feature/ai-07-arch-IP3-20260430 | 稠密交叉特征注入 | ![train](data_result/ai_7_loss.png) | ![val](data_result/ai_7_logloss.png) | ![auc](data_result/ai_7_auc.png) | - | 待验证 | 待补评测分后再判断 | - |
| feature/ai-08-eval-IP4-20260430 | Row Group随机采样加载 | ![train](data_result/ai_8_loss.png) | ![val](data_result/ai_8_logloss.png) | ![auc](data_result/ai_8_auc.png) | - | 待验证 | 待补评测分后再判断 | - |
| feature/ai-09-feature-IP4-20260430 | 序列活跃度logit特征注入 | ![train](data_result/ai_9_loss.png) | ![val](data_result/ai_9_logloss.png) | ![auc](data_result/ai_9_auc.png) | 0.811485 | 有效 | 可与a_1、ai-03、ai-10组合 | 分数高，训练稳定 |
| feature/ai-10-post-IP5-20260430 | 置信度感知评估平滑 | ![train](data_result/ai_10_loss.png) | ![val](data_result/ai_10_logloss.png) | ![auc](data_result/ai_10_auc.png) | 0.811179 | 有效 | 可与a_1、ai-03组合 | 分数高，训练稳定 |
| feature/ai-11-feature-IP2-20260502 | 序列域上下文特征 | ![train](data_result/ai_11_loss.png) | ![val](data_result/ai_11_logloss.png) | ![auc](data_result/ai_11_auc.png) | 0.802091 | 无效 | 避免使用，任何组合都不建议加入 | 分数最低，引入噪声 |
| feature/ai-12-feature-IP1-20260502 | 长度统计特征注入 | ![train](data_result/ai_12_loss.png) | ![val](data_result/ai_12_logloss.png) | ![auc](data_result/ai_12_auc.png) | 0.812229 | 有效 | 可与a_1、ai-03组合（对比ai-09） | 评测分高但AUC最低，高方差 |
| feature/ai-13-feature-IP1-20260502 | 哈希ID桶归一化特征 | ![train](data_result/ai_13_loss.png) | ![val](data_result/ai_13_logloss.png) | ![auc](data_result/ai_13_auc.png) | - | 待验证 | 训练有尖峰，待补评测分 | - |

## 结果标记说明

- `结果` 列填写：**有效** / **无效** / **待验证**
- `组合建议` 列填写：该创新点是否适合与其他分支组合，以及推荐组合的分支
- `备注` 列填写：训练观察、问题记录、改进方向等

## 最终组合方案

| 方案名 | 包含分支 | 组合后评测分数 | 备注 |
|--------|----------|---------------|------|
| 待填写 | - | - | - |
