# 13个分支创新点说明

生成日期：2026-05-04

本文档汇总 `feature/ai-*` 下 13 个分支的创新点。
信息来源为各分支最新提交主题与代码中的 `AI_INNOVATION` 注释。

## 总览表

| 序号 | 分支 | 提交主题 | Innovation ID | 主要方向 | 消融开关 |
|---|---|---|---|---|---|
| 1 | feature/ai-01-post-IP1-20260430 | feat(eval): add history-aware decay rerank switch (IP1) | IP1 | eval/post | `--enable_hist_decay_rerank --hist_decay_alpha 0.92 --type_boost_click 1.0 --type_boost_buy 1.25` |
| 2 | feature/ai-02-arch-IP1-20260430 | fix(train): correct second-order arg indentation | IP1 | arch/model | `--enable_second_order_interaction --second_order_self_interaction false` |
| 3 | feature/ai-03-eval-IP2-20260430 | feat(eval): implement innovation-3 recent-k history decay rerank (IP2) | IP2 | eval | `--enable_hist_decay_rerank --hist_decay_alpha 0.90 --hist_recent_k 30` |
| 4 | feature/ai-04-post-IP2-20260430 | feat(post): add low-confidence popular fallback gate (IP2) | IP2 | post | `--enable_popular_fallback --popular_fallback_ratio 0.05` |
| 5 | feature/ai-05-feature-IP2-20260430 | fix(train): correct query-ad cosine arg indentation | IP1 + IP2 | feature/model | `--enable_second_order_interaction --second_order_self_interaction false`; `--enable_query_ad_cosine --cosine_scale 0.15` |
| 6 | feature/ai-06-post-IP3-20260430 | feat(eval): add chunked inference memory guard (IP3) | IP3 | eval/post | `--enable_chunked_inference --inference_chunk_size 1024` |
| 7 | feature/ai-07-arch-IP3-20260430 | feat(model): add dense cross feature injection (IP2) | IP2 | arch/model | `--enable_dense_cross_features --dense_cross_scale 0.20` |
| 8 | feature/ai-08-eval-IP4-20260430 | feat(data): add row-group sampling loader switch (IP3) | IP3 | data/loader | `--train_rg_sample_ratio 0.5` |
| 9 | feature/ai-09-feature-IP4-20260430 | feat(model): inject sequence activity logit feature (IP4) | IP4 | feature/model | `--enable_seq_activity_logit --seq_activity_scale 0.05` |
| 10 | feature/ai-10-post-IP5-20260430 | feat(post): add confidence-aware eval smoothing switch (IP5) | IP5 | post | `--enable_confidence_smoothing --confidence_smoothing_alpha 0.08` |
| 11 | feature/ai-11-feature-IP2-20260502 | feat(model): add sequence-domain context feature (IP2) | IP2 | feature/model | `--enable_seq_domain_context --seq_domain_context_scale 0.15` |
| 12 | feature/ai-12-feature-IP1-20260502 | feat(model): add length-statistics feature injection (IP1) | IP1 | feature/model | `--enable_length_statistics_feature --length_statistics_scale 0.10` |
| 13 | feature/ai-13-feature-IP1-20260502 | feat(model): add hashed id bucket normalization feature (IP1) | IP1 | feature/model | `--enable_hashed_id_bucket_feature --hashed_id_bucket_size 4096 --hashed_id_feature_scale 0.10` |

## 分支逐条说明

### 1) feature/ai-01-post-IP1-20260430
- 创新ID：IP1
- 创新假设：使用指数衰减的历史重排，并对购买类行为给予更高权重，提升排序质量。
- 主要文件（分支最新提交）：`dataset.py`、`train.py`、`trainer.py`

### 2) feature/ai-02-arch-IP1-20260430
- 创新ID：IP1
- 创新假设：加入二阶特征交互层，并支持是否包含自交互。
- 主要文件（分支最新提交）：`train.py`

### 3) feature/ai-03-eval-IP2-20260430
- 创新ID：IP2
- 创新假设：最近K行为的衰减重排可强调新近行为，提高预测相关性。
- 主要文件（分支最新提交）：`train.py`、`trainer.py`

### 4) feature/ai-04-post-IP2-20260430
- 创新ID：IP2
- 创新假设：对低置信样本启用热门回拉门控，提高结果稳定性。
- 主要文件（分支最新提交）：`train.py`、`trainer.py`

### 5) feature/ai-05-feature-IP2-20260430
- 创新ID：IP1 + IP2
- 创新假设A：保留二阶交互分支。
- 创新假设B：注入 query-ad 余弦相似度，作为轻量相关性信号。
- 主要文件（分支最新提交）：`train.py`

### 6) feature/ai-06-post-IP3-20260430
- 创新ID：IP3
- 创新假设：分块推理可降低显存压力并提升评估稳定性。
- 主要文件（分支最新提交）：`train.py`、`trainer.py`

### 7) feature/ai-07-arch-IP3-20260430
- 创新ID：IP2
- 创新假设：加入显式 user-item dense 交叉特征，增强交互建模。
- 主要文件（分支最新提交）：`model.py`、`train.py`

### 8) feature/ai-08-eval-IP4-20260430
- 创新ID：IP3
- 创新假设：Row Group 随机采样能降低IO/内存压力，同时尽量保持效果。
- 主要文件（分支最新提交）：`dataset.py`、`train.py`

### 9) feature/ai-09-feature-IP4-20260430
- 创新ID：IP4
- 创新假设：序列活跃度强度可作为额外意图信号，对logit进行校正。
- 主要文件（分支最新提交）：`model.py`、`train.py`

### 10) feature/ai-10-post-IP5-20260430
- 创新ID：IP5
- 创新假设：置信度感知平滑可降低过置信尾部误差，稳定logloss。
- 主要文件（分支最新提交）：`train.py`、`trainer.py`

### 11) feature/ai-11-feature-IP2-20260502
- 创新ID：IP2
- 创新假设：序列域上下文强度可提供粗粒度来源域信号。
- 主要文件（分支最新提交）：`model.py`、`train.py`

### 12) feature/ai-12-feature-IP1-20260502
- 创新ID：IP1
- 创新假设：长度统计（活跃ID计数、序列长度统计）可补充样本复杂度信息。
- 主要文件（分支最新提交）：`model.py`、`train.py`

### 13) feature/ai-13-feature-IP1-20260502
- 创新ID：IP1
- 创新假设：哈希桶归一化可缓解稀疏性并提升泛化。
- 主要文件（分支最新提交）：`model.py`、`train.py`

## 备注

- 分支名与提交主题不一定完全等价于最终有效特性，因为可能包含继承提交。
- 创新语义最可靠的信息源仍是各分支代码内的 `AI_INNOVATION` 注释。
- 多数开关是 opt-in，不在训练参数中显式开启时，效果可能接近 baseline。