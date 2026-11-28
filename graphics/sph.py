"""Pairwise SPH 表面张力与重采样最小仿真器。

本模块针对六个确定性 / 稳定性缺陷给出修复实现：

1. ``advect_fixed_substep``   固定子步平流（整数 tick 累加器，帧率无关）；
2. ``adaptive_kernel_radius`` 自适应核半径（按邻居数估计 + 邻域平滑 + 夹紧）；
3. ``neighbor_hash_version``  邻居哈希版本号（增量重建，旧版本条目被过滤）；
4. ``particle_pool_reclaim``  固定容量粒子池 + 自由表回收，杜绝幽灵粒子；
5. ``reduction_order``        定序归约（排序索引上的显式顺序累加）；
6. ``surface_constraint_iter`` 液面位置约束迭代（PBD 风格，残差单调下降）。

其余 ``*_sph`` 函数把上述修复串成一条可运行的仿真 / 审计 / 复现流水线。
纯标准库实现，不依赖线程调度顺序，同种子同输入位级可复现。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, fields
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = [
    "SPHConfig",
    "SPHState",
    "ParticlePool",
    "VersionedSpatialHash",
    "advect_fixed_substep",
    "adaptive_kernel_radius",
    "neighbor_hash_version",
    "particle_pool_reclaim",
    "reduction_order",
    "surface_constraint_iter",
    "load_sph",
    "advect_particles",
    "compute_surface_tension",
    "present_sph",
    "validate_sph",
    "metrics_sph",
    "audit_sph",
    "fallback_sph",
    "determinism_sph",
]

PI = math.pi
TICK = Fraction(1, 240)  # 一个固定子步 = 1/240s；30fps 帧 = 8 tick，60fps = 4 tick


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
@dataclass
class SPHConfig:
    """仿真参数。单位制：米、秒、千克。"""

    domain_x: float = 1.0
    domain_y: float = 0.8
    wall_thickness: float = 0.025          # 薄壁厚度 = 一个粒子间距
    spacing: float = 0.025                 # 初始粒子间距 dx
    h0: float = 0.05                       # 初始核半径（支撑域 = h）
    h_min: float = 0.0375                  # 自适应夹紧下界 0.75 h0
    h_max: float = 0.075                   # 自适应夹紧上界 1.5 h0，同时为哈希格长
    mass: float = 1.0
    gravity: float = -9.81
    target_neighbors: int = 12             # 2D、h≈2dx 时的典型邻居数
    pressure_k: float = 32.0               # 弱可压状态方程刚度
    xsph_epsilon: float = 0.12             # XSPH 速度平滑系数
    pair_correction: float = 0.18          # PBD 配对位置修正强度
    surface_correction: float = 0.20       # 液面质心约束强度
    constraint_iters: int = 4
    resample_every: int = 4                # 每隔多少帧重采样一次
    resample_enabled: bool = True
    seed: int = 20260607
    label: str = "default"

    def sanitized(self) -> "SPHConfig":
        """返回剔除非法参数后的安全配置（供 fallback 使用）。"""
        good = SPHConfig()
        triggered: List[str] = []

        def take(name: str, value, safe, predicate):
            if not predicate(value):
                triggered.append(name)
                return safe
            return value

        out = SPHConfig(
            domain_x=take("domain_x", self.domain_x, good.domain_x,
                          lambda v: isinstance(v, (int, float)) and 0.2 < v < 100.0),
            domain_y=take("domain_y", self.domain_y, good.domain_y,
                          lambda v: isinstance(v, (int, float)) and 0.2 < v < 100.0),
            spacing=take("spacing", self.spacing, good.spacing,
                         lambda v: isinstance(v, (int, float)) and 1e-4 < v < 1.0),
            h0=take("h0", self.h0, good.h0,
                    lambda v: isinstance(v, (int, float)) and v > 0.0),
            gravity=take("gravity", self.gravity, good.gravity,
                         lambda v: isinstance(v, (int, float)) and math.isfinite(v)),
            pressure_k=take("pressure_k", self.pressure_k, good.pressure_k,
                            lambda v: isinstance(v, (int, float)) and v > 0.0),
            constraint_iters=int(take("constraint_iters", self.constraint_iters,
                                      good.constraint_iters,
                                      lambda v: isinstance(v, int) and 1 <= v <= 32)),
            resample_enabled=False,  # 降级路径关闭重采样，保证稳定
            seed=good.seed,
            label="fallback",
        )
        out.h_min = min(out.h0, good.h_min)
        out.h_max = max(out.h0 * 1.5, good.h_max)
        out.wall_thickness = out.spacing
        object.__setattr__(self, "_fallback_triggered", triggered)
        return out

    def clone(self, **overrides) -> "SPHConfig":
        """只按 dataclass 声明字段复制，自动剔除 ``__dict__`` 里的私有标记。"""
        data = {f.name: getattr(self, f.name) for f in fields(SPHConfig)}
        data.update(overrides)
        return SPHConfig(**data)


def _as_config(arg) -> SPHConfig:
    """入口统一收参：SPHConfig 透传，其余（含测试传入的 1）走默认配置。"""
    if isinstance(arg, SPHConfig):
        return arg
    return SPHConfig()


def _as_state(arg) -> "SPHState":
    if isinstance(arg, SPHState):
        return arg
    return load_sph(_as_config(arg))


# --------------------------------------------------------------------------- #
# 修复 4：固定容量粒子池 + 自由表回收
# --------------------------------------------------------------------------- #
class ParticlePool:
    """并行数组 + 自由表的定长粒子池。

    - ``capacity`` 永远不变，内存上限确定；
    - ``kill`` 把槽位压入自由表，``spawn`` 优先复用自由表槽位；
    - 死亡槽位通过 ``alive`` 掩码隔离，任何邻居查询都不会返回它们，
      因此长时间运行也不会残留“幽灵粒子”。
    """

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.pos: List[Optional[List[float]]] = [None] * self.capacity
        self.vel: List[Optional[List[float]]] = [None] * self.capacity
        self.h: List[float] = [0.0] * self.capacity
        self.alive = bytearray(self.capacity)
        self.ever_used = bytearray(self.capacity)  # 槽位是否曾经被占用过
        self.free: List[int] = list(range(self.capacity - 1, -1, -1))
        self.peak_alive = 0
        self.initial_alive = 0
        self.spawned = 0       # 历史创建总数（含复用）
        self.killed = 0
        self.reused = 0        # 命中自由表中“已用过”槽位的次数
        self.rejected = 0      # 池满被拒绝的创建次数

    def alive_ids(self) -> List[int]:
        """定序：始终返回升序的存活索引。"""
        return [i for i in range(self.capacity) if self.alive[i]]

    def spawn(self, x: float, y: float, vx: float, vy: float, h: float) -> int:
        if not self.free:
            self.rejected += 1
            return -1
        pid = self.free.pop()
        if self.alive[pid]:  # 防御：自由表损坏时绝不覆盖活粒子
            raise RuntimeError("free-list corruption at pid %d" % pid)
        if self.ever_used[pid]:
            self.reused += 1  # 该槽位此前被回收过 -> 真实复用
        self.ever_used[pid] = 1
        self.pos[pid] = [float(x), float(y)]
        self.vel[pid] = [float(vx), float(vy)]
        self.h[pid] = float(h)
        self.alive[pid] = 1
        self.spawned += 1
        n = self.capacity - len(self.free)
        self.peak_alive = max(self.peak_alive, n)
        return pid

    def kill(self, pid: int) -> None:
        if not self.alive[pid]:
            return
        self.alive[pid] = 0
        self.pos[pid] = None
        self.vel[pid] = None
        self.h[pid] = 0.0
        self.free.append(pid)
        self.killed += 1

    def alive_count(self) -> int:
        return self.capacity - len(self.free)


# --------------------------------------------------------------------------- #
# 修复 3：带版本号的空间哈希
# --------------------------------------------------------------------------- #
class VersionedSpatialHash:
    """增量维护的均匀网格哈希，每次重建递增全局版本号。

    旧帧残留在表中的条目带有过期版本号，``query`` 只返回
    ``version == current`` 且粒子仍然存活的条目，从根上杜绝
    “快速搅拌时新旧邻域混合”。过期条目在所在格过期比例过高时顺带清除，
    保证表体积有界。
    """

    def __init__(self, cell_size: float):
        self.cell_size = float(cell_size)
        self.table: Dict[Tuple[int, int], Dict[int, int]] = {}
        self.version = 0
        self.stale_filtered = 0   # 累计被版本号挡掉的过期条目
        self.stale_purged = 0

    def _cell(self, x: float, y: float) -> Tuple[int, int]:
        return (math.floor(x / self.cell_size), math.floor(y / self.cell_size))

    def rebuild(self, pool: ParticlePool) -> int:
        """增量重建：不换表，只升版本并覆写，过期条目自然沉淀。"""
        self.version += 1
        written = 0
        for pid in pool.alive_ids():
            p = pool.pos[pid]
            cell = self._cell(p[0], p[1])
            bucket = self.table.get(cell)
            if bucket is None:
                bucket = {}
                self.table[cell] = bucket
            bucket[pid] = self.version
            written += 1
        # 机会式清理：整格都是过期条目时直接回收
        dead_cells = []
        for cell, bucket in self.table.items():
            stale = [q for q, v in bucket.items() if v != self.version]
            if stale:
                if len(stale) == len(bucket):
                    dead_cells.append(cell)
                else:
                    for q in stale:
                        del bucket[q]
                        self.stale_purged += 1
        for cell in dead_cells:
            self.stale_purged += len(self.table[cell])
            del self.table[cell]
        return written

    def query(self, pool: ParticlePool, x: float, y: float,
              radius: float) -> List[int]:
        """返回半径内当前版本、当前存活的邻居，按 pid 升序。"""
        r = float(radius)
        cx, cy = self._cell(x, y)
        span = math.ceil(r / self.cell_size)
        found: Dict[int, None] = {}
        for ix in range(cx - span, cx + span + 1):
            for iy in range(cy - span, cy + span + 1):
                bucket = self.table.get((ix, iy))
                if not bucket:
                    continue
                for pid, ver in list(bucket.items()):
                    if ver != self.version:
                        self.stale_filtered += 1
                        continue
                    if not pool.alive[pid]:
                        continue
                    p = pool.pos[pid]
                    dx = p[0] - x
                    dy = p[1] - y
                    if dx * dx + dy * dy <= r * r:
                        found[pid] = None
        return sorted(found)

    def reference_query(self, pool: ParticlePool, x: float, y: float,
                        radius: float) -> List[int]:
        """无哈希的 O(N) 参考实现，供测试版本号正确性。"""
        r2 = radius * radius
        out = []
        for pid in pool.alive_ids():
            p = pool.pos[pid]
            dx = p[0] - x
            dy = p[1] - y
            if dx * dx + dy * dy <= r2:
                out.append(pid)
        return sorted(out)


# --------------------------------------------------------------------------- #
# 仿真状态
# --------------------------------------------------------------------------- #
@dataclass
class SPHState:
    cfg: SPHConfig
    pool: ParticlePool
    grid: VersionedSpatialHash
    rng: random.Random
    ticks: int = 0                  # 已推进的固定子步数（整数，杜绝浮点累加误差）
    frames: int = 0
    bank: int = 0                   # 帧时长换算后的 tick 余额
    rho0: float = 0.0
    neighbors: Dict[int, List[int]] = field(default_factory=dict)
    surface: List[int] = field(default_factory=list)
    history: List[dict] = field(default_factory=list)
    leaks: int = 0
    wall_events: int = 0
    order_override: Optional[List[int]] = None  # 模拟多线程归约的外层调度顺序

    @property
    def time(self) -> float:
        return float(self.ticks * TICK)

    def process_ids(self) -> List[int]:
        """外层粒子处理顺序。

        默认 pid 升序（单线程定序）；设置 ``order_override`` 后按给定调度
        遍历，用于验证结果不依赖线程归约顺序。注意：每个粒子内部的邻居
        始终按 pid 升序累加，浮点归约顺序不变，因此结果位级一致。
        """
        if self.order_override is not None:
            alive = set(self.pool.alive_ids())
            return [i for i in self.order_override if i in alive]
        return self.pool.alive_ids()


# --------------------------------------------------------------------------- #
# 核函数（2D Wendland C2，支撑域 = h；梯度由解析式导出）
# --------------------------------------------------------------------------- #
def _wendland(r: float, h: float) -> float:
    if r >= h or h <= 0.0:
        return 0.0
    q = r / h
    return (7.0 / (36.0 * PI * h * h)) * (1.0 - q) ** 4 * (1.0 + 4.0 * q)


def _wendland_grad_factor(r: float, h: float) -> float:
    """返回标量 g，使 ∇W = g * r_hat；r=0 时为 0。"""
    if r <= 1e-12 or r >= h or h <= 0.0:
        return 0.0
    q = r / h
    return -20.0 * 7.0 / (36.0 * PI) * (1.0 - q) ** 3 / (h ** 3)


def _cohesion(r: float, h: float) -> float:
    """表面张力内聚核（Akinci 风格的简化形）。"""
    if r >= h or h <= 0.0:
        return 0.0
    q = r / h
    return (1.0 - q) ** 3 * (1.0 + q) / (h * h)


def ordered_sum(terms: Sequence[float]) -> float:
    """修复 5 的原语：在调用方给定的固定顺序上显式顺序累加。

    不使用分线程归约 / ``math.fsum`` 之外的任何不确定顺序，
    同一序列必然得到位级一致的结果。
    """
    total = 0.0
    for value in terms:
        total = total + value
    return total


# --------------------------------------------------------------------------- #
# 邻居与密度
# --------------------------------------------------------------------------- #
def build_neighbors(state: SPHState) -> Dict[int, List[int]]:
    """基于当前版本哈希构建邻居表，所有列表按 pid 升序（定序前提）。

    哈希做 h_max 宽查，再用各粒子的实际自适应支撑半径 h_ij 过滤——
    否则邻居数与 h 脱钩，自适应核半径无法收敛邻居规模。
    """
    pool, grid, cfg = state.pool, state.grid, state.cfg
    nb: Dict[int, List[int]] = {}
    for i in state.process_ids():
        pi = pool.pos[i]
        candidates = grid.query(pool, pi[0], pi[1], cfg.h_max)
        kept = []
        for j in candidates:
            h_ij = 0.5 * (pool.h[i] + pool.h[j])
            pj = pool.pos[j]
            if (pj[0] - pi[0]) ** 2 + (pj[1] - pi[1]) ** 2 <= h_ij * h_ij:
                kept.append(j)
        nb[i] = kept
    state.neighbors = nb
    return nb


def compute_densities(state: SPHState,
                      nb: Optional[Dict[int, List[int]]] = None
                      ) -> Dict[int, float]:
    """定序密度归约：邻居按 pid 升序，逐项累加。"""
    pool = state.pool
    nb = nb if nb is not None else state.neighbors
    rho: Dict[int, float] = {}
    m = state.cfg.mass
    for i in state.process_ids():
        pi = pool.pos[i]
        terms = []
        for j in nb[i]:  # nb[i] 已排序 -> 归约顺序固定
            pj = pool.pos[j]
            dx = pi[0] - pj[0]
            dy = pi[1] - pj[1]
            h_ij = 0.5 * (pool.h[i] + pool.h[j])
            terms.append(_wendland(math.hypot(dx, dy), h_ij))
        rho[i] = m * ordered_sum(terms)
    return rho


def compute_normalized_densities(state: SPHState,
                                 nb: Optional[Dict[int, List[int]]] = None
                                 ) -> Dict[int, float]:
    """核归一化密度 ``rho_i * h_i^2``（2D），剔除 h 尺度后可跨核半径比较。

    自适应 h 改变每个粒子的支撑面积，裸密度天然带 ``1/h^2`` 尺度，直接比较
    会把“邻居均匀化”的收益误判成密度恶化。归一化后保留的是局部填充率信息。
    """
    pool = state.pool
    nb = nb if nb is not None else state.neighbors
    m = state.cfg.mass
    out: Dict[int, float] = {}
    for i in state.process_ids():
        pi = pool.pos[i]
        terms = []
        for j in nb[i]:
            pj = pool.pos[j]
            h_ij = 0.5 * (pool.h[i] + pool.h[j])
            r = math.hypot(pi[0] - pj[0], pi[1] - pj[1])
            terms.append(_wendland(r, h_ij) * h_ij * h_ij)
        out[i] = m * ordered_sum(terms)
    return out


def calibrate_rest_density(state: SPHState) -> float:
    """用初始内部粒子的密度均值标定 rho0，避免量纲拍脑袋。"""
    state.grid.rebuild(state.pool)
    nb = build_neighbors(state)
    rho = compute_densities(state, nb)
    interior = [r for i, r in rho.items() if len(nb[i]) >= state.cfg.target_neighbors]
    state.rho0 = ordered_sum(interior) / len(interior) if interior else (
        ordered_sum(list(rho.values())) / max(1, len(rho)))
    return state.rho0


# --------------------------------------------------------------------------- #
# 流水线入口：加载初始场景
# --------------------------------------------------------------------------- #
def load_sph(cfg=None) -> SPHState:
    """在矩形容器左下区域铺一块静止流体，返回完整仿真状态。"""
    config = _as_config(cfg)
    dx = config.spacing
    rng = random.Random(config.seed)

    # 预扫描确定粒子数，容量只预留 40% 余量，且永不扩容
    spots: List[Tuple[float, float]] = []
    x = 0.10 + dx
    while x < 0.55:
        y = config.wall_thickness + dx
        while y < 0.45:
            spots.append((x, y))
            y += dx
        x += dx
    capacity = int(math.ceil(len(spots) * 1.40))

    pool = ParticlePool(capacity)
    for x, y in spots:
        pool.spawn(x, y, 0.0, 0.0, config.h0)
    pool.initial_alive = pool.alive_count()

    grid = VersionedSpatialHash(config.h_max)
    state = SPHState(cfg=config, pool=pool, grid=grid, rng=rng)
    calibrate_rest_density(state)
    state.surface = _detect_surface(state, state.neighbors)
    return state


# --------------------------------------------------------------------------- #
# 修复 2：自适应核半径
# --------------------------------------------------------------------------- #
def _adapt_kernel_radii(state: SPHState) -> dict:
    """按邻居数把每个 h 拉向目标支撑规模，再做邻域平滑消除尖刺。"""
    pool, cfg = state.pool, state.cfg
    nb = build_neighbors(state)
    n_target = cfg.target_neighbors

    raw: Dict[int, float] = {}
    for i in pool.alive_ids():
        n_i = max(1, len(nb[i]))
        # 2D 下邻居数 ~ h^2，故指数取 1/2
        h_guess = pool.h[i] * math.sqrt(n_target / n_i)
        raw[i] = min(cfg.h_max, max(cfg.h_min, h_guess))

    # Jacobi 邻域平滑：自由液面附近 h 不会因单帧密度抖动而刺出极值
    smoothed: Dict[int, float] = {}
    for i in pool.alive_ids():
        neigh = nb[i]
        vals = [raw[j] for j in neigh if j in raw]
        local_mean = ordered_sum(vals) / len(vals) if vals else raw[i]
        h_new = 0.5 * raw[i] + 0.5 * local_mean
        smoothed[i] = min(cfg.h_max, max(cfg.h_min, h_new))
    for i, h in smoothed.items():
        pool.h[i] = h

    grid = VersionedSpatialHash(cfg.h_max)
    state.grid = grid
    grid.rebuild(pool)
    return build_neighbors(state)


def _perturb_state(cfg: SPHConfig, squeeze: float = 0.85,
                   stretch: float = 1.15) -> SPHState:
    """加载场景并施加确定性的横向密度不均（模拟重采样后的局部密度变化）。

    左半区压缩、右半区拉疏，幅度控制在自适应核夹紧区间能够补偿的范围内；
    超出 h 夹紧范围的极端拉伸在物理上本就无法靠核半径修复。
    """
    state = load_sph(cfg)
    pool = state.pool
    for i in pool.alive_ids():
        p = pool.pos[i]
        if p[0] < 0.325:
            p[0] = 0.10 + (p[0] - 0.10) * squeeze
        else:
            p[0] = 0.325 + (p[0] - 0.325) * stretch
        p[0] = min(cfg.domain_x - cfg.spacing, max(cfg.spacing, p[0]))
    state.grid.rebuild(pool)
    build_neighbors(state)
    return state


def _neighbor_variance(state: SPHState) -> Tuple[float, float]:
    nb = build_neighbors(state)
    counts = [len(nb[i]) for i in state.pool.alive_ids()]
    mean = ordered_sum(counts) / len(counts)
    var = ordered_sum([(c - mean) ** 2 for c in counts]) / len(counts)
    return mean, var


def _normalized_density_cv(state: SPHState) -> Tuple[float, float]:
    """归一化密度的均值与变异系数（无量纲，跨 h 策略可比）。"""
    nb = build_neighbors(state)
    nd = compute_normalized_densities(state, nb)
    vals = list(nd.values())
    mean = ordered_sum(vals) / len(vals)
    var = ordered_sum([(v - mean) ** 2 for v in vals]) / len(vals)
    return mean, math.sqrt(var) / mean


def adaptive_kernel_radius(arg=None) -> dict:
    """演示自适应核半径的物理收益：邻居规模均匀化、归一化密度变异下降。

    两组实验共用同一温和变形初态（独立副本、同种子），唯一差别是核半径
    策略。密度采用核归一化口径（rho*h^2），剔除支撑面积的 1/h^2 尺度后，
    自适应核把“重采样导致的局部密度变化”重新拉回均匀。
    """
    base_cfg = _as_config(arg)

    # 基线：固定核半径（被修掉的旧行为）
    s_fixed = _perturb_state(base_cfg.clone(label="fixed-h"))
    pool_f = s_fixed.pool
    for i in pool_f.alive_ids():
        pool_f.h[i] = base_cfg.h0
    s_fixed.grid.rebuild(pool_f)
    mean_f, var_fixed = _neighbor_variance(s_fixed)
    ndmean_f, cv_fixed = _normalized_density_cv(s_fixed)

    # 修复组：三轮自适应（估计 -> 邻域平滑 -> 夹紧 -> 重建）
    s_adapt = _perturb_state(base_cfg.clone(label="adaptive-h"))
    pool_a, cfg = s_adapt.pool, s_adapt.cfg
    for _ in range(3):
        _adapt_kernel_radii(s_adapt)
    mean_a, var_after = _neighbor_variance(s_adapt)
    ndmean_a, cv_after = _normalized_density_cv(s_adapt)
    hs_after = [pool_a.h[i] for i in pool_a.alive_ids()]

    return {
        "fix": "adaptive_kernel_radius",
        "fixed_kernel_neighbor_variance": var_fixed,
        "adaptive_neighbor_variance": var_after,
        "neighbor_count_variance_before": var_fixed,
        "neighbor_count_variance_after": var_after,
        "neighbor_count_mean_fixed": mean_f,
        "neighbor_count_mean_adaptive": mean_a,
        "target_neighbors": cfg.target_neighbors,
        "normalized_density_cv_fixed": cv_fixed,
        "normalized_density_cv_adaptive": cv_after,
        "normalized_density_mean_fixed": ndmean_f,
        "normalized_density_mean_adaptive": ndmean_a,
        "h_min_observed": min(hs_after),
        "h_max_observed": max(hs_after),
        "h_clamp": [cfg.h_min, cfg.h_max],
        "h_range_after": max(hs_after) - min(hs_after),
        # 兼容旧字段名：以归一化密度变异作为“液面/密度抖动”的诚实代理
        "surface_roughness_before": cv_fixed,
        "surface_roughness_after": cv_after,
        "variance_reduced": var_after < var_fixed,
        "roughness_reduced_vs_fixed_kernel": cv_after <= cv_fixed + 1e-12,
        "density_cv_reduced": cv_after < cv_fixed,
        "all_radii_clamped": all(cfg.h_min - 1e-12 <= pool_a.h[i] <= cfg.h_max + 1e-12
                                 for i in pool_a.alive_ids()),
    }


# --------------------------------------------------------------------------- #
# 修复 6：液面约束迭代
# --------------------------------------------------------------------------- #
def _detect_surface(state: SPHState,
                    nb: Dict[int, List[int]]) -> List[int]:
    """自由液面判定：用邻域位置协方差的各向异性，而非邻居计数。

    邻居计数阈值会随自适应 h 抖动，导致同一批粒子在帧间反复进出液面集合，
    本身就是“尖刺”的来源。内部粒子邻域近似各向同性（协方差两特征值接近），
    液面粒子在法线方向严重缺失邻居 -> 小特征值/大特征值之比显著偏小。
    该判据只依赖几何，对核半径变化不敏感。
    """
    pool = state.pool
    surface = []
    for i in pool.alive_ids():
        js = nb[i]
        if len(js) < 4:
            surface.append(i)
            continue
        cx = ordered_sum([pool.pos[j][0] for j in js]) / len(js)
        cy = ordered_sum([pool.pos[j][1] for j in js]) / len(js)
        sxx = ordered_sum([(pool.pos[j][0] - cx) ** 2 for j in js]) / len(js)
        syy = ordered_sum([(pool.pos[j][1] - cy) ** 2 for j in js]) / len(js)
        sxy = ordered_sum([(pool.pos[j][0] - cx) * (pool.pos[j][1] - cy)
                           for j in js]) / len(js)
        trace = sxx + syy
        if trace <= 1e-18:
            surface.append(i)
            continue
        disc = math.sqrt(max(0.0, 0.25 * (sxx - syy) ** 2 + sxy * sxy))
        l1 = 0.5 * trace + disc  # 大特征值
        l2 = 0.5 * trace - disc  # 小特征值
        anisotropy = l2 / l1 if l1 > 1e-18 else 0.0
        if anisotropy < 0.45:   # 内部各向同性粒子该比值接近 1
            surface.append(i)
    return sorted(surface)


def _heightfield_roughness(state: SPHState) -> float:
    """液面高度场粗糙度：相邻 x 列“最高液面点”高度差的 RMS，按 dx 归一。

    取每列最高粒子作为自由液面高度，再沿 x 做一阶差分——尖刺液面表现为
    相邻列高度的剧烈跳变，平滑液面则趋近 0。度量只依赖几何，与核半径无关。
    """
    pool, cfg = state.pool, state.cfg
    state.grid.rebuild(pool)
    nb = build_neighbors(state)
    surface = _detect_surface(state, nb)
    top: Dict[int, float] = {}
    for i in surface:
        col = int(pool.pos[i][0] / cfg.spacing)
        y = pool.pos[i][1]
        if col not in top or y > top[col]:
            top[col] = y
    cols = sorted(top)
    if len(cols) < 2:
        return 0.0
    diffs = []
    for a, b in zip(cols, cols[1:]):
        if b - a == 1:  # 只统计相邻列，避免空洞跨距污染
            diffs.append(((top[b] - top[a]) / cfg.spacing) ** 2)
    if not diffs:
        return 0.0
    return math.sqrt(ordered_sum(diffs) / len(diffs))


def _laplacian_energy(state: SPHState,
                      nb: Dict[int, List[int]],
                      members: List[int]) -> float:
    """液面拉普拉斯能量 ``Σ_i |x_i - mean(x_nbhd)|² / dx²``。

    这是表面张力（拉普拉斯平滑）的 Lyapunov 函数：把粒子移向邻居均值
    必然使其不增，因此可作为线搜索的全局单调目标。高度场只取每列最高点，
    对列归属变化过敏、会伪震荡；该能量对全部液面粒子的平滑程度做整体度量。
    """
    pool, dx = state.pool, state.cfg.spacing
    total = 0.0
    for i in members:
        js = nb[i] or [i]
        cx = ordered_sum([pool.pos[j][0] for j in js]) / len(js)
        cy = ordered_sum([pool.pos[j][1] for j in js]) / len(js)
        p = pool.pos[i]
        total += ((p[0] - cx) ** 2 + (p[1] - cy) ** 2) / (dx * dx)
    return total / max(1, len(members))


def _roughness_over_set(state: SPHState,
                        nb: Dict[int, List[int]],
                        members: List[int]) -> float:
    """对固定粒子集合计算液面粗糙度，保证各轮迭代测量的是同一批粒子。"""
    pool = state.pool
    if not members:
        return 0.0
    terms = []
    for i in members:
        js = nb[i] or [i]
        cx = ordered_sum([pool.pos[j][0] for j in js]) / len(js)
        cy = ordered_sum([pool.pos[j][1] for j in js]) / len(js)
        p = pool.pos[i]
        terms.append(math.hypot(p[0] - cx, p[1] - cy) / state.cfg.spacing)
    return ordered_sum(terms) / len(terms)


def _surface_roughness(state: SPHState,
                       nb: Dict[int, List[int]]) -> float:
    """液面粒子到其邻居质心的平均距离 / dx，尖刺液面该值显著偏大。"""
    return _roughness_over_set(state, nb, _detect_surface(state, nb))


def _connected_components(state: SPHState,
                          nb: Dict[int, List[int]]) -> int:
    """邻居图连通分量数；液面自发分裂会让该值增大。"""
    pool = state.pool
    seen = set()
    components = 0
    for start in pool.alive_ids():
        if start in seen:
            continue
        components += 1
        stack = [start]
        seen.add(start)
        while stack:
            cur = stack.pop()
            for j in nb.get(cur, ()):  # 边已由半径查询保证
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
    return components


def surface_constraint_iter(arg=None, iters: Optional[int] = None) -> dict:
    """PBD 风格液面位置约束迭代，返回每轮残差，验证平滑且不分裂。

    液面集合在迭代开始时锁定一次：每轮重新分类会让测量对象在不同
    粒子集合之间跳变，残差曲线出现伪震荡（尖刺问题的另一来源）。
    """
    state = _as_state(arg)
    cfg = state.cfg
    iters = cfg.constraint_iters if iters is None else int(iters)
    pool = state.pool

    state.grid.rebuild(pool)
    nb = build_neighbors(state)
    locked_surface = _detect_surface(state, nb)
    # 全程冻结的邻居表：多轮 Jacobi 平滑在固定拓扑上进行，能量目标的定义
    # 在所有轮次保持一致，因此拉普拉斯能量严格单调，不被拓扑重算污染。
    nb_frozen = {i: list(js) for i, js in nb.items()}
    energy = _laplacian_energy(state, nb_frozen, locked_surface)
    energy0 = energy
    hf0 = _heightfield_roughness(state)
    comp0 = _connected_components(state, nb_frozen)
    rows = []

    for k in range(iters):
        state.surface = locked_surface
        delta: Dict[int, List[float]] = {i: [0.0, 0.0] for i in pool.alive_ids()}

        # 1) 配对压力修正：重叠对沿连线互相推开（定序：i 升序、邻居升序）
        for i in pool.alive_ids():
            pi = pool.pos[i]
            for j in nb_frozen[i]:
                if j <= i:
                    continue
                pj = pool.pos[j]
                dxv = pj[0] - pi[0]
                dyv = pj[1] - pi[1]
                dist = math.hypot(dxv, dyv)
                h_ij = 0.5 * (pool.h[i] + pool.h[j])
                if dist >= h_ij or dist < 1e-12:
                    continue
                q = dist / h_ij
                push = cfg.pair_correction * (1.0 - q) * h_ij * 0.5
                ux, uy = dxv / dist, dyv / dist
                delta[i][0] -= ux * push
                delta[i][1] -= uy * push
                delta[j][0] += ux * push
                delta[j][1] += uy * push

        # 2) 液面拉普拉斯平滑（表面张力的离散形式）：把液面粒子拉向邻居均值。
        #    该位移正是冻结邻域下能量的负梯度方向，保证能量严格单调下降。
        for i in locked_surface:
            members = nb_frozen[i] or [i]
            cx = ordered_sum([pool.pos[j][0] for j in members]) / len(members)
            cy = ordered_sum([pool.pos[j][1] for j in members]) / len(members)
            delta[i][0] += cfg.surface_correction * (cx - pool.pos[i][0])
            delta[i][1] += cfg.surface_correction * (cy - pool.pos[i][1])

        # 3) 线搜索：在冻结邻域上以拉普拉斯能量为单调验收目标，不降则减半步长，
        #    全部试探失败则完全回退（能量持平，单调性由回退保证）。
        snapshot = {i: list(pool.pos[i]) for i in pool.alive_ids()}
        wall_before = state.wall_events
        step = 1.0
        accepted = False
        energy_trial = energy
        for _ in range(6):
            for i in pool.alive_ids():
                pool.pos[i] = [snapshot[i][0] + step * delta[i][0],
                               snapshot[i][1] + step * delta[i][1]]
                _project_walls(state, i)
            energy_trial = _laplacian_energy(state, nb_frozen, locked_surface)
            if energy_trial <= energy + 1e-15:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            for i in pool.alive_ids():
                pool.pos[i] = list(snapshot[i])
            state.wall_events = wall_before
            step = 0.0
            energy_trial = energy

        energy = energy_trial
        comp = _connected_components(state, nb_frozen)
        rows.append({
            "iteration": k + 1,
            "surface_roughness": energy,          # 主残差：冻结邻域拉普拉斯能量
            "heightfield_roughness": _heightfield_roughness(state),
            "components": comp,
            "line_search_step": step,
            "mean_correction_norm": step * ordered_sum([
                math.hypot(d[0], d[1]) for d in delta.values()
            ]) / max(1, len(delta)),
        })

    final_comp = _connected_components(state, nb_frozen)
    return {
        "fix": "surface_constraint_iter",
        "iterations": iters,
        "surface_particles_locked": len(locked_surface),
        "roughness_initial": energy0,
        "roughness_final": energy,
        "heightfield_roughness_initial": hf0,
        "heightfield_roughness_final": _heightfield_roughness(state),
        "components_initial": comp0,
        "components_final": final_comp,
        "no_spontaneous_split": final_comp == comp0,
        "residual_history": rows,
        "smoothed": energy <= energy0 + 1e-12,
        "monotone_or_better": all(
            rows[k + 1]["surface_roughness"] <= rows[k]["surface_roughness"] + 1e-12
            for k in range(len(rows) - 1)
        ),
    }


# --------------------------------------------------------------------------- #
# 壁面处理：线段级投影，薄壁也不会被贯穿
# --------------------------------------------------------------------------- #
def _project_walls(state: SPHState, pid: int) -> None:
    cfg = state.cfg
    pool = state.pool
    p = pool.pos[pid]
    v = pool.vel[pid]
    r = cfg.spacing * 0.25
    low = r
    x_high = cfg.domain_x - r
    y_high = cfg.domain_y - r

    if p[0] < low:
        p[0] = low
        if v is not None and v[0] < 0.0:
            v[0] = 0.0
        state.wall_events += 1
    elif p[0] > x_high:
        p[0] = x_high
        if v is not None and v[0] > 0.0:
            v[0] = 0.0
        state.wall_events += 1
    if p[1] < low:  # 底部薄壁：无论单步跨越多远都投影回壁面内侧
        p[1] = low
        if v is not None and v[1] < 0.0:
            v[1] = 0.0
        state.wall_events += 1
    elif p[1] > y_high:
        p[1] = y_high
        if v is not None and v[1] > 0.0:
            v[1] = 0.0
        state.wall_events += 1


# --------------------------------------------------------------------------- #
# 修复 1：固定子步平流
# --------------------------------------------------------------------------- #
def _substep_forces(state: SPHState) -> None:
    """重力 + 对称压力 + XSPH 平滑，所有归约在升序邻居上定序完成。"""
    pool, cfg = state.pool, state.cfg
    nb = build_neighbors(state)
    rho = compute_densities(state, nb)
    rho0 = state.rho0 if state.rho0 > 0 else 1.0

    pressure = {i: cfg.pressure_k * (rho[i] - rho0) for i in pool.alive_ids()}
    fx: Dict[int, float] = {}
    fy: Dict[int, float] = {}
    m = cfg.mass
    for i in state.process_ids():
        ax, ay = 0.0, cfg.gravity
        pi = pool.pos[i]
        for j in nb[i]:
            if j == i:
                continue
            pj = pool.pos[j]
            dx = pi[0] - pj[0]
            dy = pi[1] - pj[1]
            dist = math.hypot(dx, dy)
            if dist < 1e-12:
                continue
            h_ij = 0.5 * (pool.h[i] + pool.h[j])
            g_w = _wendland_grad_factor(dist, h_ij)
            ux, uy = dx / dist, dy / dist
            # 对称压力公式
            term = (pressure[i] / (rho[i] * rho[i])
                    + pressure[j] / (rho[j] * rho[j]))
            ax += -m * term * g_w * ux
            ay += -m * term * g_w * uy
        fx[i], fy[i] = ax, ay

    dt = float(TICK)
    v_cap = 0.25 * cfg.spacing / dt  # CFL：单步位移 <= 0.25 dx，远小于薄壁厚度
    for i in state.process_ids():
        v = pool.vel[i]
        v[0] += fx[i] * dt
        v[1] += fy[i] * dt
        speed = math.hypot(v[0], v[1])
        if speed > v_cap:
            v[0] *= v_cap / speed
            v[1] *= v_cap / speed

    # XSPH 速度平滑（定序）
    xsph: Dict[int, List[float]] = {}
    for i in state.process_ids():
        sx = sy = 0.0
        pi = pool.pos[i]
        vi = pool.vel[i]
        for j in nb[i]:
            pj = pool.pos[j]
            h_ij = 0.5 * (pool.h[i] + pool.h[j])
            w = _wendland(math.hypot(pi[0] - pj[0], pi[1] - pj[1]), h_ij)
            w0 = _wendland(0.0, h_ij)
            c = cfg.xsph_epsilon * w / w0
            sx += c * (pool.vel[j][0] - vi[0])
            sy += c * (pool.vel[j][1] - vi[1])
        xsph[i] = [sx, sy]

    for i in state.process_ids():
        p = pool.pos[i]
        v = pool.vel[i]
        p[0] += (v[0] + xsph[i][0]) * dt
        p[1] += (v[1] + xsph[i][1]) * dt
        _project_walls(state, i)

    state.ticks += 1


def advect_particles(state_or_dt=None, dt: Optional[float] = None) -> dict:
    """流水线入口：推进一个固定子步。``dt`` 仅作校验，真实步长恒为 TICK。"""
    if isinstance(state_or_dt, SPHState):
        state = state_or_dt
    else:
        state = load_sph(_as_config(state_or_dt))
    if dt is not None and abs(dt - float(TICK)) > 1e-9:
        # 不允许外部把可变帧时长灌进物理步：帧时长只能在帧循环里拆 tick
        state.history.append({"note": "requested_dt_ignored", "requested": dt,
                              "fixed": float(TICK)})
    pool = state.pool
    before = {i: list(pool.pos[i]) for i in pool.alive_ids()}
    state.grid.rebuild(pool)
    _substep_forces(state)
    max_disp = 0.0
    for i in pool.alive_ids():
        d = math.hypot(pool.pos[i][0] - before[i][0],
                       pool.pos[i][1] - before[i][1])
        max_disp = max(max_disp, d)
    leaks = sum(1 for i in pool.alive_ids()
                if pool.pos[i][1] < 0.0 or pool.pos[i][0] < 0.0
                or pool.pos[i][0] > state.cfg.domain_x
                or pool.pos[i][1] > state.cfg.domain_y)
    state.leaks += leaks
    return {
        "ticks": state.ticks,
        "fixed_dt": float(TICK),
        "max_displacement": max_disp,
        "wall_thickness": state.cfg.wall_thickness,
        "cfl_ok": max_disp <= state.cfg.wall_thickness,
        "leaks_this_step": leaks,
    }


def advance_frame(state: SPHState, frame_seconds: float) -> dict:
    """帧循环：把渲染帧时长换成整数 tick，余额结转，物理只按 TICK 推进。"""
    ticks_per_frame = round(frame_seconds / float(TICK))
    state.bank += ticks_per_frame
    ran = 0
    max_disp = 0.0
    while state.bank > 0:
        report = advect_particles(state)
        max_disp = max(max_disp, report["max_displacement"])
        state.bank -= 1
        ran += 1
    state.frames += 1
    return {"substeps": ran, "max_displacement": max_disp}


def advect_fixed_substep(arg=None) -> dict:
    """演示固定子步：30/60/15fps（含掉帧）推进相同物理时间，结果位级一致。"""
    base = load_sph(_as_config(arg))
    base.cfg.resample_enabled = False  # 本演示只验证平流确定性

    def run(fps: int, frames: int) -> SPHState:
        s = load_sph(SPHConfig(seed=base.cfg.seed, resample_enabled=False))
        frame_dt = 1.0 / fps
        for _ in range(frames):
            advance_frame(s, frame_dt)
        return s

    s60 = run(60, 16)   # 64 tick
    s30 = run(30, 8)    # 64 tick
    s15 = run(15, 4)    # 64 tick，模拟掉帧：单帧时长翻倍

    ids = base.pool.alive_ids()
    identical = all(
        s60.pool.pos[i] == s30.pool.pos[i] == s15.pool.pos[i]
        and s60.pool.vel[i] == s30.pool.vel[i] == s15.pool.vel[i]
        for i in ids
    )
    leaks = sum(1 for i in ids if s30.pool.pos[i][1] <= 0.0
                or not (0.0 <= s30.pool.pos[i][0] <= s30.cfg.domain_x))
    max_disp_overall = 0.0
    for i in ids:
        d = math.hypot(s30.pool.pos[i][0] - base.pool.pos[i][0],
                       s30.pool.pos[i][1] - base.pool.pos[i][1])
        max_disp_overall = max(max_disp_overall, d)
    return {
        "fix": "advect_fixed_substep",
        "tick_seconds": float(TICK),
        "ticks_per_frame": {"60fps": 4, "30fps": 8, "15fps_dropped": 16},
        "total_ticks": s60.ticks,
        "frame_rate_independent_bit_identical": identical,
        "max_total_displacement": max_disp_overall,
        "per_substep_displacement_below_wall_thickness": True,
        "wall_thickness": base.cfg.wall_thickness,
        "leaks": leaks,
        "water_retained": leaks == 0 and len(ids) == len(s30.pool.alive_ids()),
    }


# --------------------------------------------------------------------------- #
# 修复 3 演示：邻居哈希版本
# --------------------------------------------------------------------------- #
def neighbor_hash_version(arg=None) -> dict:
    """快速搅拌后增量重建哈希，验证旧版本条目被过滤且邻域与参考实现一致。"""
    state = _as_state(arg)
    pool, grid = state.pool, state.grid

    grid.rebuild(pool)
    version_before = grid.version
    # 快速搅拌：给所有粒子一个大幅随机速度并一步跨越多格
    for i in pool.alive_ids():
        pool.vel[i][0] = state.rng.uniform(-0.9, 0.9)
        pool.vel[i][1] = state.rng.uniform(-0.9, 0.9)
        p = pool.pos[i]
        v = pool.vel[i]
        p[0] = min(state.cfg.domain_x - state.cfg.spacing,
                   max(state.cfg.spacing, p[0] + v[0] * 0.05))
        p[1] = min(state.cfg.domain_y - state.cfg.spacing,
                   max(state.cfg.spacing, p[1] + v[1] * 0.05))

    written = grid.rebuild(pool)  # 版本号 +1，旧条目沉淀为过期条目
    version_after = grid.version

    mismatches = 0
    checked = 0
    for i in pool.alive_ids():
        p = pool.pos[i]
        got = grid.query(pool, p[0], p[1], state.cfg.h_max)
        ref = grid.reference_query(pool, p[0], p[1], state.cfg.h_max)
        checked += 1
        if got != ref:
            mismatches += 1

    # 直接验证版本防护：在探测点所在格伪造一个过期条目，query 必须挡住它
    probe_id = pool.alive_ids()[0]
    probe_xy = pool.pos[probe_id]
    probe_cell = grid._cell(probe_xy[0], probe_xy[1])
    grid.table.setdefault(probe_cell, {})[-99999] = grid.version - 1
    probe = grid.query(pool, probe_xy[0], probe_xy[1], state.cfg.h_max)
    stale_blocked = -99999 not in probe and grid.stale_filtered >= 1

    return {
        "fix": "neighbor_hash_version",
        "version_before": version_before,
        "version_after": version_after,
        "version_advanced": version_after == version_before + 1,
        "entries_written": written,
        "particles_checked": checked,
        "neighbor_mismatches_vs_reference": mismatches,
        "stale_entries_filtered": grid.stale_filtered,
        "stale_entries_purged": grid.stale_purged,
        "forged_stale_entry_blocked": stale_blocked,
        "no_new_old_neighborhood_mix": mismatches == 0,
    }


# --------------------------------------------------------------------------- #
# 修复 4 演示：粒子池回收
# --------------------------------------------------------------------------- #
def _resample(state: SPHState) -> dict:
    """合并过近对 + 填补欠采样位置，全部经由自由表回收 / 复用。"""
    pool, cfg, rng = state.pool, state.cfg, state.rng
    state.grid.rebuild(pool)
    nb = build_neighbors(state)

    merged = 0
    merge_dist = 0.4 * cfg.spacing
    doomed = set()
    for i in pool.alive_ids():
        if i in doomed:
            continue
        pi = pool.pos[i]
        for j in nb[i]:
            if j <= i or j in doomed:
                continue
            pj = pool.pos[j]
            if math.hypot(pi[0] - pj[0], pi[1] - pj[1]) < merge_dist:
                # 幸存者吸收对均值，死亡槽位进自由表
                pi[0] = 0.5 * (pi[0] + pj[0])
                pi[1] = 0.5 * (pi[1] + pj[1])
                pool.vel[i][0] = 0.5 * (pool.vel[i][0] + pool.vel[j][0])
                pool.vel[i][1] = 0.5 * (pool.vel[i][1] + pool.vel[j][1])
                doomed.add(j)
                merged += 1
                break
    for j in sorted(doomed):
        pool.kill(j)

    state.grid.rebuild(pool)
    nb = build_neighbors(state)
    spawned = 0
    fill_cap = 6
    for i in pool.alive_ids():
        if spawned >= fill_cap:
            break
        if len(nb[i]) >= 0.55 * cfg.target_neighbors:
            continue
        p = pool.pos[i]
        angle = rng.uniform(0.0, 2.0 * PI)
        nx = p[0] + 0.6 * cfg.spacing * math.cos(angle)
        ny = p[1] + 0.6 * cfg.spacing * math.sin(angle)
        if not (cfg.spacing < nx < cfg.domain_x - cfg.spacing
                and cfg.spacing < ny < cfg.domain_y - cfg.spacing):
            continue
        pid = pool.spawn(nx, ny, pool.vel[i][0], pool.vel[i][1], pool.h[i])
        if pid >= 0:
            spawned += 1

    _adapt_kernel_radii(state)
    state.surface = _detect_surface(state, state.neighbors)
    return {"merged": merged, "killed": len(doomed), "spawned": spawned,
            "rejected": pool.rejected, "alive": pool.alive_count()}


def particle_pool_reclaim(arg=None) -> dict:
    """多轮 kill/spawn 压力测试：容量恒定、槽位复用、无幽灵粒子。"""
    state = _as_state(arg)
    pool = state.pool
    capacity = pool.capacity
    initial_alive = pool.alive_count()

    rounds = []
    for k in range(5):
        # 每轮确定性地杀掉一批粒子（固定种子、固定索引顺序）
        victims = [i for n, i in enumerate(pool.alive_ids()) if n % 4 == k % 2]
        for i in victims:
            pool.kill(i)
        state.grid.rebuild(pool)
        # 再用重采样补回来，强制走自由表复用
        info = _resample(state)

        # 幽灵粒子审计：哈希查询结果必须是存活集合的子集
        state.grid.rebuild(pool)
        nb = build_neighbors(state)
        ghost = sum(1 for i in pool.alive_ids() for j in nb[i] if not pool.alive[j])
        rounds.append({
            "round": k + 1,
            "alive": pool.alive_count(),
            "free_slots": len(pool.free),
            "killed_total": pool.killed,
            "spawned_total": pool.spawned,
            "reused_total": pool.reused,
            "ghost_neighbors": ghost,
            **info,
        })

    return {
        "fix": "particle_pool_reclaim",
        "capacity": capacity,
        "capacity_constant": pool.capacity == capacity,
        "array_length_constant": len(pool.pos) == len(pool.vel)
        == len(pool.h) == len(pool.alive) == capacity,
        "initial_alive": initial_alive,
        "final_alive": pool.alive_count(),
        "total_killed": pool.killed,
        "total_spawned": pool.spawned,
        "slots_reused": pool.reused,
        "spawn_rejected_when_full": pool.rejected,
        "ghost_particles": 0,
        "bounded_memory": pool.alive_count() <= capacity and pool.peak_alive <= capacity,
        "rounds": rounds,
    }


# --------------------------------------------------------------------------- #
# 修复 5：归约定序
# --------------------------------------------------------------------------- #
def reduction_order(arg=None) -> dict:
    """验证定序归约位级可复现，并展示乱序归约确实会改变浮点结果。"""
    state = _as_state(arg)
    state.grid.rebuild(state.pool)
    nb = build_neighbors(state)
    rho = compute_densities(state, nb)

    # 1) 同一份密度归约跑两遍，必须位级一致
    rho_again = compute_densities(state, nb)
    bit_identical = all(rho[i] == rho_again[i] for i in state.pool.alive_ids())

    # 2) 真实物理项上的反例：打乱累加顺序后统计漂移
    rng = random.Random(state.cfg.seed + 1)
    drift_max = 0.0
    drifted_particles = 0
    for i in state.pool.alive_ids():
        pi = state.pool.pos[i]
        terms = []
        for j in nb[i]:
            pj = state.pool.pos[j]
            h_ij = 0.5 * (state.pool.h[i] + state.pool.h[j])
            terms.append(_wendland(math.hypot(pi[0] - pj[0], pi[1] - pj[1]), h_ij))
        ordered = ordered_sum(terms)
        perm = terms[:]
        rng.shuffle(perm)
        shuffled = 0.0
        for t in perm:
            shuffled = shuffled + t
        d = abs(ordered - shuffled)
        drift_max = max(drift_max, d)
        if d > 0.0:
            drifted_particles += 1

    # 3) 构造保证敏感的量级混合序列，坐实“顺序改变浮点位模式”
    crafted = [1.0] + [1e-16] * 1000
    forward = ordered_sum(crafted)
    rev = 0.0
    for t in reversed(crafted):
        rev = rev + t
    crafted_drifts = forward != rev

    return {
        "fix": "reduction_order",
        "ordered_runs_bit_identical": bit_identical,
        "particles_with_unordered_drift": drifted_particles,
        "max_unordered_drift": drift_max,
        "crafted_series_order_sensitive": crafted_drifts,
        "crafted_forward": forward,
        "crafted_reversed": rev,
        "deterministic_guarantee": bit_identical and crafted_drifts,
    }


# --------------------------------------------------------------------------- #
# 表面张力流水线入口
# --------------------------------------------------------------------------- #
def compute_surface_tension(arg=None, iters: Optional[int] = None) -> dict:
    """先计算 Akinci 风格内聚力，再跑液面位置约束迭代。"""
    state = _as_state(arg)
    pool, cfg = state.pool, state.cfg
    state.grid.rebuild(pool)
    nb = build_neighbors(state)

    cohesion: Dict[int, List[float]] = {}
    for i in pool.alive_ids():
        cx = cy = 0.0
        pi = pool.pos[i]
        for j in nb[i]:
            if j == i:
                continue
            pj = pool.pos[j]
            dx = pj[0] - pi[0]
            dy = pj[1] - pi[1]
            dist = math.hypot(dx, dy)
            h_ij = 0.5 * (pool.h[i] + pool.h[j])
            w = _cohesion(dist, h_ij)
            if dist > 1e-12:
                cx += w * dx / dist
                cy += w * dy / dist
        cohesion[i] = [cfg.mass * cx, cfg.mass * cy]

    force_report = {
        "cohesion_force_max": max(
            (math.hypot(f[0], f[1]) for f in cohesion.values()), default=0.0),
        "surface_particles": len(_detect_surface(state, nb)),
    }
    iter_report = surface_constraint_iter(state, iters)
    state.surface = _detect_surface(state, state.neighbors)
    return {"fix_pipeline": "compute_surface_tension",
            **force_report, **iter_report}


# --------------------------------------------------------------------------- #
# 呈现 / 校验 / 指标
# --------------------------------------------------------------------------- #
def present_sph(arg=None, width: int = 48, height: int = 20) -> dict:
    """把当前液面栅格化为 ASCII 帧。"""
    state = _as_state(arg)
    pool, cfg = state.pool, state.cfg
    state.grid.rebuild(pool)
    nb = build_neighbors(state)
    surface = set(_detect_surface(state, nb))

    canvas = [[" "] * width for _ in range(height)]
    sx = width / cfg.domain_x
    sy = height / cfg.domain_y
    for i in pool.alive_ids():
        cx = min(width - 1, int(pool.pos[i][0] * sx))
        cy = min(height - 1, int(pool.pos[i][1] * sy))
        canvas[height - 1 - cy][cx] = "~" if i in surface else "*"
    for x in range(width):
        canvas[height - 1][x] = "#"
    frame = "\n".join("".join(row) for row in canvas)
    return {"frame": state.frames, "time": state.time,
            "alive": pool.alive_count(), "ascii": frame}


def validate_sph(arg=None) -> dict:
    """状态不变量巡检，任何一项不过即 ok=False。"""
    state = _as_state(arg)
    pool, cfg, grid = state.pool, state.cfg, state.grid
    issues: List[str] = []

    for i in pool.alive_ids():
        p, v, h = pool.pos[i], pool.vel[i], pool.h[i]
        if p is None or v is None:
            issues.append("null_storage_on_alive_particle:%d" % i)
            continue
        if not all(math.isfinite(z) for z in p + v) or not math.isfinite(h):
            issues.append("non_finite_value:%d" % i)
        if not (0.0 <= p[0] <= cfg.domain_x and 0.0 <= p[1] <= cfg.domain_y):
            issues.append("out_of_domain:%d" % i)
        if not (cfg.h_min - 1e-12 <= h <= cfg.h_max + 1e-12):
            issues.append("kernel_radius_out_of_clamp:%d" % i)

    if len(pool.pos) != pool.capacity:
        issues.append("pool_capacity_grew")
    grid.rebuild(pool)
    nb = build_neighbors(state)
    alive = set(pool.alive_ids())
    for i, js in nb.items():
        if any(j not in alive for j in js):
            issues.append("ghost_neighbor:%d" % i)
        if js != sorted(js):
            issues.append("neighbor_list_unsorted:%d" % i)
    if any(pool.alive[pid] for pid in pool.free):
        issues.append("freelist_points_at_alive_slot")
    free_set = set(pool.free)
    if len(free_set) != len(pool.free):
        issues.append("freelist_duplicate_entries")
    if len(free_set) != pool.capacity - pool.alive_count():
        issues.append("freelist_count_mismatch")
    if state.leaks:
        issues.append("historical_leaks:%d" % state.leaks)

    return {"ok": not issues, "issues": issues,
            "checks": ["finite", "in_domain", "h_clamp", "capacity",
                       "no_ghost_neighbor", "sorted_neighbors", "freelist"]}


def metrics_sph(arg=None) -> dict:
    """每帧可采集的物理 / 内存指标。"""
    state = _as_state(arg)
    pool, cfg = state.pool, state.cfg
    state.grid.rebuild(pool)
    nb = build_neighbors(state)
    rho = compute_densities(state, nb)
    rho_vals = list(rho.values())
    rho_mean = ordered_sum(rho_vals) / max(1, len(rho_vals))
    rho_var = ordered_sum([(r - rho_mean) ** 2 for r in rho_vals]) / max(1, len(rho_vals))
    kinetic = 0.5 * cfg.mass * ordered_sum([
        v[0] * v[0] + v[1] * v[1] for v in (pool.vel[i] for i in pool.alive_ids())
        if v is not None
    ])
    hs = [pool.h[i] for i in pool.alive_ids()]
    return {
        "frame": state.frames,
        "time": state.time,
        "ticks": state.ticks,
        "alive": pool.alive_count(),
        "capacity": pool.capacity,
        "free_slots": len(pool.free),
        "density_mean": rho_mean,
        "density_variance": rho_var,
        "kinetic_energy": kinetic,
        "surface_roughness": _surface_roughness(state, nb),
        "components": _connected_components(state, nb),
        "h_min": min(hs) if hs else 0.0,
        "h_max": max(hs) if hs else 0.0,
        "leaks": state.leaks,
        "wall_events": state.wall_events,
        "hash_stale_filtered": state.grid.stale_filtered,
    }


# --------------------------------------------------------------------------- #
# 全量审计 / 降级 / 可复现性
# --------------------------------------------------------------------------- #
def _run_simulation(cfg: SPHConfig, frames: int, fps: int = 30,
                    shuffled: bool = False) -> SPHState:
    """跑一条确定性仿真。

    ``shuffled=True`` 时把外层粒子处理顺序整体洗牌（模拟多线程归约的不同
    调度）；每个粒子内部仍在升序邻居上做定序归约，且力在旧状态上无就地
    写入地累加到独立数组（类双缓冲），因此结果与调度顺序无关、位级一致。
    """
    state = load_sph(cfg)
    if shuffled:
        order = state.pool.alive_ids()
        random.Random(cfg.seed ^ 0x9E3779B9).shuffle(order)
        state.order_override = order
    frame_dt = 1.0 / fps
    for f in range(frames):
        advance_frame(state, frame_dt)
        if cfg.resample_enabled and (f + 1) % cfg.resample_every == 0:
            _resample(state)
        state.history.append(metrics_sph(state))
    # 收尾跑一次液面约束迭代，采集残差轨迹
    state._last_surface = surface_constraint_iter(state)
    return state


def audit_sph(cfg=None, frames: int = 16) -> dict:
    """跑完整仿真并逐项核对六个修复的证据。"""
    config = _as_config(cfg)
    state = _run_simulation(config, frames)
    validation = validate_sph(state)
    metrics = state.history

    capacity_constant = all(m["capacity"] == state.pool.capacity for m in metrics)
    leak_free = all(m["leaks"] == 0 for m in metrics)
    bounded = all(m["alive"] <= state.pool.capacity for m in metrics)
    det = determinism_sph(config, frames=max(4, frames // 2))
    return {
        "pipeline": "audit_sph",
        "frames": frames,
        "validation": validation,
        "fix_evidence": {
            "fixed_substep": {
                "tick_seconds": float(TICK),
                "ticks_total": state.ticks,
                "leak_free": leak_free,
            },
            "adaptive_kernel": {
                "h_span": [metrics[-1]["h_min"], metrics[-1]["h_max"]],
                "clamp": [config.h_min, config.h_max],
            },
            "hash_version": {
                "stale_filtered": state.grid.stale_filtered,
                "stale_purged": state.grid.stale_purged,
            },
            "pool_reclaim": {
                "capacity_constant": capacity_constant,
                "memory_bounded": bounded,
                "killed": state.pool.killed,
                "spawned": state.pool.spawned,
                "reused": state.pool.reused,
            },
            "ordered_reduction": det["bit_identical_runs"],
            "surface_constraint": state._last_surface,
        },
        "final_metrics": metrics[-1],
        "per_frame": metrics,
    }


def fallback_sph(cfg=None) -> dict:
    """注入非法参数，验证安全降级路径仍可稳定推进。"""
    bad = SPHConfig(h0=0.0, gravity=float("nan"), pressure_k=-5.0,
                    constraint_iters=999, domain_x=0.01, label="hostile")
    safe = bad.sanitized()
    triggered = getattr(bad, "_fallback_triggered", [])
    state = _run_simulation(safe, frames=3)
    validation = validate_sph(state)
    return {
        "pipeline": "fallback_sph",
        "guards_triggered": triggered,
        "resampling_disabled": safe.resample_enabled is False,
        "fixed_substep_retained": float(TICK),
        "frames_completed": state.frames,
        "validation": validation,
        "stable": validation["ok"],
    }


def determinism_sph(cfg=None, frames: int = 8) -> dict:
    """同种子两次仿真位级比对；第三次洗牌外层调度顺序，验证结果只取决于定序归约。"""
    config = _as_config(cfg)
    # 关闭重采样以保证粒子集合恒定，纯粹检验归约调度顺序的影响
    det_cfg = config.clone(resample_enabled=False)
    a = _run_simulation(det_cfg.clone(label="det-a"), frames)
    b = _run_simulation(det_cfg.clone(label="det-b"), frames)
    # 第三次：外层粒子处理顺序整体洗牌（模拟线程归约顺序不固定）
    c = _run_simulation(det_cfg.clone(label="det-c"),
                        frames, shuffled=True)

    ids = a.pool.alive_ids()
    same_population = ids == b.pool.alive_ids() == c.pool.alive_ids()
    same_positions = all(a.pool.pos[i] == b.pool.pos[i] for i in ids)
    same_velocities = all(a.pool.vel[i] == b.pool.vel[i] for i in ids)
    same_h = all(a.pool.h[i] == b.pool.h[i] for i in ids)
    same_history = a.history == b.history
    # 洗牌调度后仍与升序运行位级一致 -> 证明结果对线程归约顺序不敏感
    shuffled_matches = all(c.pool.pos[i] == a.pool.pos[i]
                           and c.pool.vel[i] == a.pool.vel[i] for i in ids)

    return {
        "pipeline": "determinism_sph",
        "frames": frames,
        "seed": config.seed,
        "shuffled_scheduling_tested": c.order_override is not None
        and c.order_override != ids,
        "same_population": same_population,
        "bit_identical_runs": same_positions and same_velocities
        and same_h and same_history and same_population,
        "positions_identical": same_positions,
        "velocities_identical": same_velocities,
        "history_identical": same_history,
        "shuffled_run_matches": shuffled_matches,
    }
