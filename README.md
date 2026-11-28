# pairwise-sph-surface-tension

## 领域

游戏、图形与多媒体

## 主题

SPH 流体表面张力与重采样

## 说明

固定子步平流、自适应核半径、邻居哈希版本。

初始状态下 `graphics/sph.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
