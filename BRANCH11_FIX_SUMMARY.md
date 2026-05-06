# 分支11（feat(model): add sequence-domain context feature）修复总结

## 问题
分支11评估报错，原因是 `eval/model.py` 缺少序列域上下文特性的实现，导致模型加载时参数不匹配。

## 解决方案

### 1. eval/model.py - PCVRHyFormer 类修改（4处）

**第1228-1229行：添加构造参数**
```python
enable_seq_domain_context: bool = False,
seq_domain_context_scale: float = 0.15,
```

**第1253-1254行：初始化实例属性**
```python
self.enable_seq_domain_context = enable_seq_domain_context
self.seq_domain_context_scale = seq_domain_context_scale
```

**第1434-1438行：定义投影层**
```python
self.seq_domain_context_proj = nn.Sequential(
    nn.Linear(self.num_sequences * 2, d_model),
    nn.LayerNorm(d_model),
    nn.SiLU(),
)
```

**第1697-1710行：添加辅助方法**
```python
def _compute_seq_domain_context(self, seq_lens: dict) -> Optional[torch.Tensor]:
    """Build a coarse domain-context vector from per-domain activity."""
    if not self.enable_seq_domain_context:
        return None
    
    active_parts = []
    length_parts = []
    for domain in self.seq_domains:
        lengths = seq_lens[domain].float()
        active_parts.append((lengths > 0).float().unsqueeze(1))
        length_parts.append(torch.log1p(lengths).unsqueeze(1))
    
    context = torch.cat(active_parts + length_parts, dim=1)
    return self.seq_domain_context_proj(context)
```

**第1754-1762行和第1836-1839行：在forward()和predict()中应用**
```python
domain_context = self._compute_seq_domain_context(inputs.seq_lens)
if domain_context is not None:
    output = output + self.seq_domain_context_scale * domain_context
```

### 2. eval/infer.py - fallback配置修改（1处）

**第41-42行：在_FALLBACK_MODEL_CFG中添加**
```python
"enable_seq_domain_context": False,
"seq_domain_context_scale": 0.15,
```

## 验证结果
✓ 所有修改已验证通过：
- 参数定义完整
- 方法实现正确
- forward/predict 正确调用
- 与主 model.py 的分支11实现保持一致
- 语法检查通过

## 分支11创新内容
- **来源**：Google Landmark Retrieval Challenge
- **创新假设**：通过序列域的活跃度和长度统计来近似源域上下文
- **消融开关**：`--enable_seq_domain_context --seq_domain_context_scale 0.15`
- **实现**：在output后添加加权的域上下文向量

## 相关文件调用链
1. `train.py`: 定义并保存参数到 train_config.json
2. `eval/infer.py`: 从 train_config.json 加载配置，使用 resolve_model_cfg
3. `eval/model.py`: PCVRHyFormer 接收参数并构建模型
4. 评估时加载checkpoint时参数完整匹配
