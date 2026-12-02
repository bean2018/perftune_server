"""统计稳健的测量与比较。

这是整个系统的地基。压测噪声实测可高达 ±5-10%，TPC-DS 跨版本噪声甚至达 72.7%。
如果不做统计处理，"优化"出来的多半是测量漂移而不是真实改进。

方法参考：
- SWE-Perf (ICML 2026)：单核/定容环境、每测试跑 20 次、IQR 去离群、Mann-Whitney U 检验
- BenchBox：跨版本噪声量化、median 报告
- inference-optimisation-skill：交错对照 (control -> candidate -> control)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .types import ComparisonResult, Direction, Measurement, Objective

# Mann-Whitney U 临界值表（双尾，alpha=0.05），n1 <= n2
_U_CRITICAL_005 = {
    (5, 5): 2, (5, 6): 3, (5, 7): 3, (5, 8): 4, (5, 9): 4, (5, 10): 5,
    (6, 6): 3, (6, 7): 4, (6, 8): 5, (6, 9): 5, (6, 10): 6,
    (7, 7): 5, (7, 8): 6, (7, 9): 7, (7, 10): 8,
    (8, 8): 7, (8, 9): 8, (8, 10): 9,
    (9, 9): 9, (9, 10): 10,
    (10, 10): 12,
}


def percentile(values: list[float], q: float) -> float:
    """线性插值分位数，q ∈ [0, 100]。"""
    if not values:
        raise ValueError("empty values")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * (q / 100.0)
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return ordered[int(pos)]
    return ordered[low] * (high - pos) + ordered[high] * (pos - low)


def median(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def iqr_outliers(values: list[float], k: float = 1.5) -> tuple[list[float], list[float]]:
    """按 IQR 规则分离离群点。

    返回 (保留值, 离群值)。
    """
    if len(values) < 4:
        return list(values), []
    q1 = percentile(values, 25)
    q3 = percentile(values, 75)
    iqr = q3 - q1
    if iqr <= 0:
        return list(values), []
    low = q1 - k * iqr
    high = q3 + k * iqr
    kept = [v for v in values if low <= v <= high]
    dropped = [v for v in values if not (low <= v <= high)]
    return (kept if kept else list(values)), dropped


def mad(values: list[float]) -> float:
    """中位数绝对偏差——比标准差更抗离群点的离散度量。"""
    if not values:
        return 0.0
    med = median(values)
    return median([abs(v - med) for v in values])


def relative_mad(values: list[float]) -> float:
    """相对 MAD，常用作噪声带估计。"""
    med = median(values)
    if med == 0:
        return 0.0
    return mad(values) / abs(med)


def noise_band(values: list[float], factor: float = 1.4826, min_rel: float = 0.02) -> float:
    """估计指标的噪声带（绝对值）。

    用 MAD × 1.4826 近似标准差（正态假设下一致），并设置下限避免除零爆炸。
    """
    if len(values) < 3:
        return 0.0
    kept, _ = iqr_outliers(values)
    sigma = mad(kept) * factor
    med = median(kept)
    floor = abs(med) * min_rel
    return max(sigma, floor)


def mann_whitney_u(a: list[float], b: list[float]) -> tuple[float, float]:
    """Mann-Whitney U 检验，返回 (U 统计量, p 值近似)。

    采用正态近似 + 连续性校正。样本量小时回退到临界值查表。
    这里的策略是"悲观"的——无法判定显著时不认为有改进。
    """
    if len(a) < 3 or len(b) < 3:
        return 0.0, 1.0

    combined = [(v, 0) for v in a] + [(v, 1) for v in b]
    # 平均值用于处理并列
    indexed = sorted(range(len(combined)), key=lambda i: combined[i][0])
    ranks = [0.0] * len(combined)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and combined[indexed[j + 1]][0] == combined[indexed[i]][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k]] = avg_rank
        i = j + 1

    rank_sum_a = sum(ranks[i] for i in range(len(combined)) if combined[i][1] == 0)
    n1, n2 = len(a), len(b)
    u_a = rank_sum_a - n1 * (n1 + 1) / 2.0
    u = min(u_a, n1 * n2 - u_a)

    key = (min(n1, n2), max(n1, n2))
    if key in _U_CRITICAL_005:
        critical = _U_CRITICAL_005[key]
        # 超出临界值即显著（双尾 alpha=0.05）
        return u, (0.0 if u <= critical else 1.0)

    mean_u = n1 * n2 / 2.0
    n = n1 + n2
    tie_correction = 0.0
    # 修正因子
    sigma = math.sqrt(n1 * n2 / 12.0 * ((n + 1) - tie_correction / (n * (n - 1))))
    if sigma <= 0:
        return u, 1.0
    z = (abs(u - mean_u) - 0.5) / sigma
    p = 2.0 * (1.0 - _norm_cdf(z))
    return u, max(0.0, min(1.0, p))


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


@dataclass
class ComparisonSettings:
    """比较策略配置。"""

    alpha: float = 0.05
    """显著性水平。默认 0.05。"""

    noise_factor: float = 1.4826
    """噪声带的 MAD 转换系数。"""

    min_relative_improvement: float = 0.03
    """最小相对改进阈值。低于此值即使统计显著也不换基线（收益太小不值得冒风险）。"""

    require_significance: bool = True
    """是否要求统计显著。"""

    effect_size_gate: float = 3.0
    """效应量门槛（改进幅度 / 噪声带的倍数）。

    样本量小时统计检验效能低——n=3 时即使改进 10 倍噪声带也可能 p > 0.05。
    因此 p 值不显著时，只有当效应量低于此门槛才否决；
    超过门槛则认为改进足够明显，不被小样本的 p 值拖累。
    """

    interleave_control: bool = True
    """是否采用交错对照。"""


class Comparator:
    """配置比较器。

    判定一个候选是否"真的更好"需要三道关：
      1. 满足硬约束（Objective.constraints）
      2. 超出噪声带
      3. 统计显著（可选但推荐开启）

    只过第一关是不够的——这是绝大多数"假优化"的来源。
    """

    def __init__(self, settings: ComparisonSettings | None = None):
        self.settings = settings or ComparisonSettings()

    def compare(
        self,
        baseline: Measurement,
        candidate: Measurement,
        objective: Objective,
    ) -> ComparisonResult:
        base_vals = baseline.summary()
        cand_vals = candidate.summary()

        # --- 第一关：硬约束 ---
        violated = objective.violated_constraints(cand_vals)
        if violated:
            return ComparisonResult(
                better=False,
                reason=f"违反约束: {', '.join(violated)}",
                delta=self._deltas(base_vals, cand_vals),
            )

        # --- 计算噪声带与差值 ---
        delta: dict[str, float] = {}
        ratio: dict[str, float] = {}
        bands: dict[str, float] = {}
        within_noise = False

        for metric in objective.metrics:
            if metric not in base_vals or metric not in cand_vals:
                continue
            b, c = base_vals[metric], cand_vals[metric]
            delta[metric] = c - b

            base_samples = baseline.samples.get(metric, [])
            band = noise_band(base_samples, self.settings.noise_factor) if base_samples else 0.0
            bands[metric] = band

            if abs(delta[metric]) <= band:
                within_noise = True

            direction = objective.direction_of(metric)
            if direction == Direction.MAXIMIZE:
                ratio[metric] = (c - b) / abs(b) if b else 0.0
            elif direction == Direction.MINIMIZE:
                ratio[metric] = (b - c) / abs(b) if b else 0.0
            else:
                ratio[metric] = 0.0

        if not delta:
            return ComparisonResult(better=False, reason="无可比较的指标")

        # --- 第二关：噪声带 ---
        if within_noise:
            return ComparisonResult(
                better=False,
                within_noise=True,
                delta=delta,
                improvement_ratio=ratio,
                noise_band=bands,
                reason="变化落在噪声带内，视为测量漂移",
            )

        # --- 第三关：统计显著 ---
        # 关键：不能只看 p 值。样本量小时（如 n=3）Mann-Whitney 的检验效能很低，
        # 一个 50 倍噪声带的巨大改进也可能 p > 0.05。因此先看效应量：
        # 只有当"改进幅度不够大"时，p 值才有否决权。
        p_value: float | None = None
        if self.settings.require_significance:
            p_values = []
            effect_ratios = []
            for metric in objective.metrics:
                b_samples = baseline.samples.get(metric, [])
                c_samples = candidate.samples.get(metric, [])
                if len(b_samples) >= 3 and len(c_samples) >= 3:
                    _, p = mann_whitney_u(b_samples, c_samples)
                    p_values.append(p)
                    band = bands.get(metric, 0.0)
                    delta_abs = abs(delta.get(metric, 0.0))
                    # 效应量 = 改进幅度相对于噪声带的倍数
                    effect_ratios.append(delta_abs / band if band > 0 else 0.0)

            if p_values:
                p_value = max(p_values)
                max_effect = max(effect_ratios) if effect_ratios else 0.0
                if p_value > self.settings.alpha and max_effect < self.settings.effect_size_gate:
                    return ComparisonResult(
                        better=False,
                        delta=delta,
                        improvement_ratio=ratio,
                        noise_band=bands,
                        p_value=p_value,
                        reason=(
                            f"统计不显著 (p={p_value:.4f} > {self.settings.alpha}) "
                            f"且效应量仅 {max_effect:.1f} 倍噪声带"
                        ),
                    )

        # --- 最小收益门槛 ---
        primary = objective.metrics[0]
        primary_ratio = ratio.get(primary, 0.0)
        if abs(primary_ratio) < self.settings.min_relative_improvement:
            return ComparisonResult(
                better=False,
                delta=delta,
                improvement_ratio=ratio,
                noise_band=bands,
                p_value=p_value,
                reason=(
                    f"相对改进 {primary_ratio:+.2%} 低于阈值 "
                    f"{self.settings.min_relative_improvement:.2%}"
                ),
            )

        return ComparisonResult(
            better=True,
            delta=delta,
            improvement_ratio=ratio,
            within_noise=False,
            noise_band=bands,
            p_value=p_value,
            reason=(
                f"满足约束，改进 {primary_ratio:+.2%} 超出噪声带"
                + (f" (p={p_value:.4f})" if p_value is not None else "")
            ),
        )

    @staticmethod
    def _deltas(base: dict[str, float], cand: dict[str, float]) -> dict[str, float]:
        out = {}
        for key in set(base) & set(cand):
            out[key] = cand[key] - base[key]
        return out

    def interleaved_compare(
        self,
        runs: list[tuple[bool, Measurement]],
        objective: Objective,
    ) -> dict[str, float]:
        """交错对照分析。

        把 control/candidate/control 三类运行按时间序混合，用配对差值消除
        随时间漂移的环境噪声（温度、后台负载、邻居干扰）。

        参数 runs 是 (is_control, measurement) 的时间序列表。
        返回每个指标的配对中位数差值。
        """
        if len(runs) < 3:
            return {}
        controls = [m for is_ctrl, m in runs if is_ctrl]
        candidates = [m for is_ctrl, m in runs if not is_ctrl]
        if not controls or not candidates:
            mid = len(runs) // 2
            controls = [m for _, m in runs[:mid]]
            candidates = [m for _, m in runs[mid:]]

        out: dict[str, float] = {}
        for metric in objective.metrics:
            base_samples = [v for v in (m.median(metric) for m in controls) if v is not None]
            cand_samples = [v for v in (m.median(metric) for m in candidates) if v is not None]
            if base_samples and cand_samples:
                out[metric] = median(cand_samples) - median(base_samples)
        return out


def bootstrap_ci(
    values: list[float],
    confidence: float = 0.95,
    iterations: int = 1000,
    seed: int | None = None,
) -> tuple[float, float]:
    """Bootstrap 置信区间。用于噪声较小的场景下补充统计显著性。"""
    if len(values) < 3:
        return (min(values), max(values)) if values else (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(iterations):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    lo_idx = int(alpha * iterations)
    hi_idx = int((1 - alpha) * iterations) - 1
    return (means[max(0, lo_idx)], means[min(iterations - 1, max(0, hi_idx))])
