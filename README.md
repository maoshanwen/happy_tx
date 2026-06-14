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
