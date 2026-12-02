# 架构设计文档

本文说明 perftune_server 的分层设计、层间契约、关键算法与工程取舍。

---

## 0. 设计出发点

### 0.1 为什么是压测场景

同样叫"性能调优"，生产调优和压测调优的约束完全不同：

| 维度 | 生产调优 | 压测调优（本项目） |
|---|---|---|
| 目标 | 模糊（"别那么慢"） | 明确（QPS ≥ 2万，P99 ≤ 50ms） |
| 环境 | 不可重建 | 完全隔离、可重建 |
| 试错代价 | 高（影响真实用户） | 低（沙箱内） |
| 反馈周期 | 分钟到小时 | 秒到分钟 |
| 瓶颈 | 环境噪声、系统状态漂移 | 主要来自测量噪声 |

压测场景是 agent 的理想战场：目标明确、闭环天然、试错便宜。
本项目全部设计围绕这一前提。

### 0.2 核心威胁：把噪声当收益

实测噪声水平（公开基准数据）：

| 来源 | 噪声 |
|---|---|
| 通用压测 | ±5–10% |
| TPC-H 跨版本 | 2.7% |
| ClickBench 跨版本 | 54.1% |
| TPC-DS 跨版本 | 72.7% |

在这个量级下，"单次跑测快 20%"完全可能是纯漂移。
**本项目 70% 的工程量花在"让测量可信"上，而不是"让搜索更快"。**

---

## 1. 分层与契约

### 1.1 L0 隔离层

**职责**：让所有变更可撤销、让实验可重建。

**核心接口**（`IsolationStrategy`）：

```python
snapshot(session_id) -> Snapshot      # 建立可还原的状态
restore(snapshot)                     # 还原；失败必须抛 RollbackError
apply_config(patch: ConfigPatch)      # 施加单次变更
current_config() -> dict              # 回读当前生效配置
is_config_applied(patch) -> bool      # 校验变更真的生效了
cleanup(snapshot)                     # 释放资源
```

**三种策略**：

| 策略 | 隔离方式 | 适用 |
|---|---|---|
| `local_process` | 独立配置目录 + 环境变量 | 开发、CI、同机多版本对比 |
| `docker` | 镜像快照 + 配置备份 | 标准做法，容器化部署 |
| `remote_host` | SSH 备份还原 | 物理机 / 裸金属 |

**为什么必须有 L0**：没有可还原的环境，"调优"就无法排除环境漂移的影响。
一个改了参数、跑完压测、发现"快了 3%"的场景——你无法证明这 3% 是参数带来的还是邻居机器的负载变化。

**`RollbackManager` 的额外保证**：
- 每次变更前自动快照（回滚能力的前提）
- 变更失败自动回滚，不留半成品
- 回滚失败抛 `RollbackError` 而非静默继续——环境状态不可信时必须立刻人工介入
- 变更历史落盘，支持断点恢复

### 1.2 L1 执行层

**职责**：产出可信的测量。

**`LoadEngine` 抽象**：

```python
build_command(spec) -> list[str]
parse_output(stdout, stderr, spec) -> dict[str, float]
run(spec) -> Measurement
```

**`MeasurementPipeline` 的关键设计**：

```python
statistical_runs = []   # 只放候选规格的运行 → 进 samples
runs = []              # 全部运行（含预热、对照）→ 只做审计
```

预热运行（冷缓存）和交错对照运行（基线配置）**不得进入统计池**。
否则会把基线数据和冷启动噪声混进候选的统计——这是实现过程中实际踩到的 bug。

**默认参数**（参照 SWE-Perf）：

| 参数 | 默认 | 依据 |
|---|---|---|
| `repeats` | 20 | SWE-Perf 每测试跑 20 次 |
| `warmup_runs` | 1 | 排除冷缓存 |
| `interleave_control` | true | 消除时间维度漂移 |
| `discard_outliers` | true | IQR 规则 |
| `metric_aggregation` | median | 中位数抗离群 |
| `min_success_ratio` | 0.8 | 失败率过高则整轮不可信 |

### 1.3 L2 归因层

**职责**：把观测数据变成可执行的瓶颈结论。

**三个采集器**：

| 采集器 | 数据源 | 特点 |
|---|---|---|
| `SystemCollector` | `/proc`、`/proc/stat`、`diskstats` | 零依赖、不需 root |
| `DBMetricCollector` | `SHOW GLOBAL STATUS` / `pg_stat_*` / `system.events` | 对应 OtterTune 的 Workload Characterization |
| `EBPFCollector` | bcc / tracepoint | 内核级透视，**不可用时优雅降级** |

**归因原则**：

1. **证据驱动**——每个结论必须附带支撑证据
2. **置信度分级**——低置信度结论不应触发激进配置变更
3. **优先级排序**——多瓶颈并存时指引先处理哪个

**归因结果结构**：

```python
Attribution(
    kind=BottleneckKind.MEMORY,
    confidence=0.85,
    summary="缓冲池命中率仅 91.2%，大量请求落到磁盘",
    evidence=["buffer_hit_ratio=0.912"],
    layer_hint="increase_buffer_pool",   # 指向上层的动作方向
)
```

`layer_hint` 是关键——它把"发现了什么"翻译成"接下来该做什么"，
供 L3 的空间缩减器把调优方向聚焦到相关参数组。

### 1.4 L3 寻优层

**职责**：在受约束的搜索空间里找到更好的配置，且改进是真实的。

**流程**：

```
KnobSpace（旋钮 + 黑名单）
    ↓ SpaceReducer
ReductionResult（选中的旋钮 + 收敛后的范围）
    ↓ 搜索器
候选配置 → L0 施加 → L1 测量 → Comparator 比较 → 正确性门禁 → 采纳/回滚
    ↓
TunerResult（含人类可读报告）
```

#### 空间缩减（GPTuner 思路）

```
LLM 知识打分 ──┐
历史 Lasso 排序 ─┼→ 加权合并 → 分组保底 → 黑名单过滤 → 范围收缩
分组多样性 ────┘
```

**分组保底**的作用：避免所有旋钮都来自同一组（比如全是 memory），
保证搜索空间覆盖不同维度。

**范围收缩**：只保留原范围中间 `(1 - shrink_ratio)` 的区间，两端留余量。
以 `innodb_buffer_pool_size` 为例，原范围 64MB–16GB，收缩 50% 后变成约 4GB–8GB——
搜索效率大幅提升，同时仍保留调整空间。

#### 约束优化（ResTune 的 CEI）

```python
class ConstrainedObjective:
    def check(metrics) -> ConstraintInfo      # 可行性检查
    def score(metrics) -> float               # 标量评分，不可行时给极小惩罚
```

**CEI 采集函数**：

```python
def constrained_expected_improvement(baseline, candidate, constraint_info):
    if not constraint_info.is_feasible():
        return 0.0            # 违反约束 → 效用置 0
    ...
```

标准 EI 会把"违反约束但数值更大"的点当成巨大改进。CEI 修正了这一点：
**不满足约束的"更快"一律不算改进**。

#### 三种搜索策略

| 策略 | 特点 | 适用 |
|---|---|---|
| `hill_climbing` | 一次只改一个旋钮 | 旋钮耦合弱、需要可归因 |
| `bayesian` | GP 建模 + CEI 采集 | 评估预算有限、旋钮有相互作用 |
| `random` | 纯随机 | **对照组**——证明算法确实优于随机 |

`random` 策略不是玩具，它是对照基线。报告里应该带上它。

#### 正确性门禁

| 层 | 检查 | 拦住什么 |
|---|---|---|
| 参数合法性 | 变更分类；黑名单拦截 | 类型错误、危险参数 |
| 结果一致性 | 校验和 / 结果集比对 | 优化出行为不同的系统 |
| 配置生效性 | 回读配置 | 参数写了但没效果 |

**变更分类**：

```python
NUMERIC     数值变更      100 → 200
PLACEMENT   位置变更      同值不同作用域
EQUIVALENT  等数学替换    等价写法
UNKNOWN     无法分类      → 拒绝
```

无法分类的变更一律拒绝。这是保守但正确的选择。

### 1.5 L4 编排层

**职责**：组织流程、提供人机协同界面、对 AI 客户端暴露统一接口。

#### Pilot + Copilot

```
Pilot（编排）
  ├── ScriptCopilot      生成/校验压测规格
  ├── BaselineCopilot    建立基线
  ├── DiagnosisCopilot   瓶颈归因
  ├── TuningCopilot      参数寻优
  ├── VerificationCopilot 独立复核
  └── ReportingCopilot   生成报告
```

**Pilot 的职责边界**：
- 制定阶段序列
- 委派与协调
- 保持人类掌控（审批门禁）
- 状态持久化（断点恢复）

**它不负责**：具体逻辑——那些在 Copilot 里。

#### MCP 统一网关

复刻 PerfPilot-Hub 的关键决策：**不要为每个工具单独接一个 MCP server**。

```
一个 MCP 端点
  ├── list_capabilities      能力总览
  ├── start_session          开启会话
  ├── describe_knob_space    查看旋钮空间与黑名单
  ├── reduce_search_space    搜索空间缩减
  ├── compare_measurements   改进判定
  ├── estimate_noise_band    噪声带估计
  ├── get_session_status     会话状态
  └── list_sessions          历史会话
```

收益：
- 客户端只配一个端点
- 编排逻辑留在网关侧，不泄露给客户端
- 权限、审计、限流只需一处实现

**审计日志**：每次工具调用都记录参数、耗时、结果。

#### HITL 审批门禁

```python
gate.request("apply_config", "将 buffer_pool 调到 8GB", risk_level="high")
# → pending
gate.approve(action_id, by="dba")
```

风险级别 `low` / `medium` / `high`，可配置自动批准阈值。

#### 驾驶舱

纯标准库实现的单页 UI：流程进度、待审批项、报告、推荐配置。
每 3 秒轮询 `/api/state`。

---

## 2. 跨层数据流

```
用户/LLM
   ↓
MCP 网关  ──── tools/call
   ↓
Pilot
   ↓ 逐阶段委派
Copilot
   ↓
L3 Tuner
   ↓
SpaceReducer → 搜索器 → 候选
   ↓ evaluator
L1 MeasurementPipeline
   ↓ Measurement
L2 采集器 + 归因器
   ↓ Attribution
Comparator（约束 → 噪声带 → 统计显著）
   ↓
CorrectnessGate（参数 → 一致性 → 生效性）
   ↓
采纳 / 回滚 → L0 RollbackManager
```

**层间只通过 `common/types.py` 的数据结构通信**，不共享内部状态。
这样每层都可以独立测试和替换。

---

## 3. 关键工程取舍

### 3.1 为什么用纯 Python 实现 GP 而不是 sklearn

`BayesianOptimizer` 里的 `_GaussianProcess` 是手写的（~80 行），只用标准库。

**理由**：
- 避免为一个类引入 sklearn 这种重量级依赖
- GP 的核函数与推断逻辑透明可改（调 length_scale、换核函数很容易）
- 评估预算小（几十到几百次），朴素实现足够快

**代价**：没有自动超参优化 length_scale。当前固定 0.3，在归一化空间上是合理起点。

### 3.2 为什么 eBPF 要做优雅降级

`EBPFCollector` 在缺少 bcc 或未挂载 tracefs 时**不报错**，而是返回 `ok=False` 并说明原因。

**理由**：内核权限不是可用前提。系统级指标 + DB 内部指标 + 执行计划已经能覆盖大部分归因场景。
eBPF 是增强项，不是必需项。

### 3.3 为什么并行用参数数据库而不是几何搜索

**理由**：参数之间有强耦合。
`innodb_buffer_pool_size` 和 `innodb_buffer_pool_instances` 必须匹配，
`max_connections` 和 `thread_cache_size` 相互影响。
贝叶斯优化通过历史样本学到这些耦合，比网格搜索更高效。

**代价**：需要更多初始采样点（默认 8 个）。

### 3.4 为什么黑名单是硬拦截而不是警告

`innodb_flush_log_at_trx_commit=2` 能让写入吞吐提升数倍——这正是它危险的地方。
如果只给警告，一个激进的调优流程很可能就会去动它。

**硬拦截的代价**：偶尔会拦掉一些"确实安全"的场景（比如测试环境）。
**收益**：不会因为一次配置写入造成数据丢失。

### 3.5 效应量门槛为什么必要

实现过程中发现的真实问题：3 个样本时，一个 **50 倍噪声带** 的改进，p 值是 0.081 > 0.05，
按纯 p 值标准会被拒绝。

但这显然不对——改进幅度远超噪声，样本量小只是统计功效不足。

**解法**：p 值不显著时，看效应量：

```python
if p_value > alpha and max_effect < effect_size_gate:
    reject()
```

`effect_size_gate` 默认 3.0，即"改进幅度至少是噪声带的 3 倍"才认可。

---

## 4. 扩展指南

### 4.1 加一个新的压测引擎

```python
from perftune.L1_execution.engines.base import LoadEngine, LoadTestSpec
from perftune.common.types import EngineType

class MyEngine(LoadEngine):
    engine_type = EngineType.CUSTOM
    name = "my-loadgen"

    def build_command(self, spec: LoadTestSpec) -> list[str]:
        return [self.binary, "--target", spec.target, "--duration", str(spec.duration_sec)]

    def parse_output(self, stdout, stderr, spec) -> dict[str, float]:
        return {"throughput": self.extract_number(stdout, r"throughput:\s*([\d.]+)")}

# 注册
from perftune.L1_execution.engines import _ENGINES
_ENGINES[EngineType.CUSTOM] = MyEngine
```

或直接用 `GenericEngine` + 正则模板，无需写类。

### 4.2 加一个新的目标系统

1. 在 `common/types.py` 的 `TargetType` 加枚举
2. 在 `L2/collectors/db_metrics.py` 加对应的指标采集器
3. 在 `examples/knobs/` 加对应的旋钮空间 JSON

### 4.3 接入 LLM

```python
class MyLLM:
    def complete(self, prompt: str, system: str = "", **kwargs) -> str:
        # 返回 OpenAI 兼容格式的文本
        ...

tuner = Tuner(objective, space, config, llm=MyLLM())
```

`SpaceReducer` 会用它构建 Tuning Lake（提炼调优知识）。

### 4.4 接入结果校验器

```python
from perftune.L3_optimizer.gate import ChecksumVerifier, ConsistencyGate, CorrectnessGate

verifier = ChecksumVerifier(checksum_provider=lambda: {
    "orders": "sha256:...",
    "users": "sha256:...",
})
gate = CorrectnessGate(consistency_gate=ConsistencyGate(verifier=verifier))
tuner = Tuner(objective, space, config, correctness_gate=gate)
```

---

## 5. 已知限制

1. **DB 指标采集需要数据库连接**——目前未内置连接池管理，由上层注入
2. **eBPF 需要内核权限**——无权限时降级为系统级分析
3. **BO 的 GP 无自动超参优化**——length_scale 固定 0.3
4. **多目标加权和依赖手动权重**——未实现 Pareto 前沿搜索（SCARF 的做法）
5. **尚无真实数据库的端到端验证**——现有集成测试用假引擎验证架构正确性
6. **驾驶舱无鉴权**——默认只监听 127.0.0.1

---

## 6. 参考文献

| 论文 | 会议 | 借鉴内容 |
|---|---|---|
| OtterTune | SIGMOD 2019 | 工作负载表征 + Lasso 旋钮识别 + 增量式调优 |
| ResTune | SIGMOD 2021 | CEI 约束采集函数 + 元学习迁移 |
| DBTune | VLDB 2022 | 多目标统一框架 |
| GPTuner | VLDB 2024 | Tuning Lake + 结构化视图 + Coarse-to-Fine BO |
| AgentTune | SIGMOD 2026 | 多阶段缩小搜索空间 |
| SCARF | VLDB 2026 | 离线 Pareto 前沿 + 多目标 RL |
| Swift | USENIX ATC 2025 | GAN 加速搜索收敛 |
| — | — | ATTUNE 的正确性门禁与噪声带判定 |
| PerfBench / SWE-Perf | ICML 2026 | 性能优化 agent 的评测方法与能力基线 |
