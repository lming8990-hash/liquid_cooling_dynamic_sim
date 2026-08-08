# 第一性原理对抗审查：26轮整改与证据

日期：2026-07-17
对象：霜衡液冷系统瞬态仿真与控制分析软件
基线：整改前全量回归 `212 passed，89 subtests passed`。

> 未经实测标定，仅用于趋势与控制研究；不作为厂家选型、性能承诺或安全认证依据。

## 审查方法

每轮都按同一闭环执行：提出可证伪假设 → 构造反例 → 定位代码原因 → 修改实现或收紧失效安全边界 → 新增定向自动测试 → 生成PNG证据卡。审查优先级依次为：守恒与热力学方向、保护不可旁路、控制时序、求解器真实性、结果解释不越界、网页批次可复现。

总览效果图：

![26轮审查总览](../artifacts/adversarial_review/overview.png)

## 逐轮闭环

| 轮次 | 第一性原理/反例 | 审查后修改 | 定向证据 | 效果图 |
|---:|---|---|---|---|
| 01 | 温度上升代表制冷需求增大，旧D项却输出负方向。 | 修正测量微分方向；仍保持设定值阶跃无微分冲击。 | `test_rising_temperature_derivative_increases_cooling_demand` | [PNG](../artifacts/adversarial_review/round_01.png) |
| 02 | NaN比较可能全部为假，从而旁路控制或保护。 | 控制入口finite门禁；安全传感器非有限时不可旁路地触发`sensor_fault`。 | `test_nonfinite_inputs_fail_fast_across_control_entry_points` | [PNG](../artifacts/adversarial_review/round_02.png) |
| 03 | 历史“预警带保持计时”会把相隔很久的严格越限片段拼接成一次跳机。 | 当前改为只累计连续严格越限；退回预警带保留预警但清零跳机计时。 | `test_low_flow_warning_band_breaks_continuous_trip_dwell`、`test_freeze_warning_band_breaks_continuous_trip_dwell` | [PNG](../artifacts/adversarial_review/round_03.png) |
| 04 | 正常一阶执行器跟随不等于硬饱和。 | 抗饱和仅在PID硬限幅、真实阀速率限幅或最小开停锁定时冻结。 | `test_normal_first_order_following_does_not_freeze_integral` | [PNG](../artifacts/adversarial_review/round_04.png) |
| 05 | 原始报警消失不等于保护锁存已清除。 | 清除延时全程输出`protection_latched`。 | `test_latched_alarm_remains_visible_after_raw_alarm_clears` | [PNG](../artifacts/adversarial_review/round_05.png) |
| 06 | 阀门满开有效面积不能超过定义的Cv。 | 有效开度改为`leak+(1-leak)×opening`。 | `test_valve_leakage_interpolates_to_but_never_above_full_cv` | [PNG](../artifacts/adversarial_review/round_06.png) |
| 07 | 标准化转速不得产生超过100%排量，压缩机不得在反压比下工作。 | 转速夹在`[0,1]`；非有限输入和`Pdis≤Psuc`结构化失败。 | `test_compressor_clamps_speed_fraction_to_closed_unit_interval` | [PNG](../artifacts/adversarial_review/round_07.png) |
| 08 | 密度、阻力和泵速必须符合物理输入域。 | 拒绝非正/非有限密度和负/非有限阻力、速度；零转速严格零流量。 | `test_pump_rejects_invalid_density_resistance_and_speed` | [PNG](../artifacts/adversarial_review/round_08.png) |
| 09 | 区段比例含NaN时“和为1”没有物理意义。 | 区段值、最小比例和归一化总量均增加finite门禁。 | `test_zone_normalization_rejects_non_finite_values_and_minimum` | [PNG](../artifacts/adversarial_review/round_09.png) |
| 10 | 病态质量矩阵不能靠无声最小二乘产生巨大导数。 | 4×4矩阵按量纲缩放，增加rank、condition和残差硬门禁。 | `test_rank_deficient_mass_matrix_fails_structurally` | [PNG](../artifacts/adversarial_review/round_10.png) |
| 11 | 运行初压位于保护阈值外会在`t=0`制造伪跳机。 | 高低压运行锚点必须严格处于保护包络内。 | `test_round_11_running_pressure_anchors_must_be_inside_trip_envelope` | [PNG](../artifacts/adversarial_review/round_11.png) |
| 12 | 启停阈值落入温控死区会形成控制歧义。 | 启动/停止阈值必须严格位于死区正、负两侧。 | `test_round_12_compressor_hysteresis_must_be_outside_deadband` | [PNG](../artifacts/adversarial_review/round_12.png) |
| 13 | 默认3600 s会把首次用户直接带入已知长阻塞路径。 | 默认演示时长改为已重新验收的180 s；长时验收仍单列。 | `test_round_13_default_duration_is_the_verified_180_second_demo` | [PNG](../artifacts/adversarial_review/round_13.png) |
| 14 | `success=True`但没有到积分终点不是成功。 | 校验`t[-1]≈end`，否则仅重试一次Radau。 | `test_round_14_success_without_reaching_endpoint_retries_radau` | [PNG](../artifacts/adversarial_review/round_14.png) |
| 15 | 求解器返回NaN终态不能进入投影后才失败。 | 终态形状与finite门禁纳入BDF/Radau重试契约。 | `test_round_15_nonfinite_solver_state_is_not_accepted_as_success` | [PNG](../artifacts/adversarial_review/round_15.png) |
| 16 | 失败诊断必须指向最后实际RHS评估时刻。 | 每次尝试记录最后RHS时间；0.6 s反例不再回报0 s。 | `test_round_16_rhs_failure_reports_last_evaluated_time` | [PNG](../artifacts/adversarial_review/round_16.png) |
| 17 | 请求1 s输出却只保存5 s控制点会漏掉峰值与冻结谷值。 | 用`t_eval`在控制段内生成精确保存网格，投影仍只发生在控制边界。 | `test_round_17_output_period_creates_the_requested_grid` | [PNG](../artifacts/adversarial_review/round_17.png) |
| 18 | CoolProp成功时，修改fallback密度/比热不应改变物理轨迹。 | 以真实初态密度固定液体质量，能量使用真实`h/cp`；黏度进入阻力修正。 | `test_round_18_successful_coolprop_path_does_not_use_fallback_rho_or_cp` | [PNG](../artifacts/adversarial_review/round_18.png) |
| 19 | 蒸发器热流方向应由温差/UA决定，循环焓差不能覆盖成反向吸热。 | 分区UA分别计算热流方向，正向热流再受循环容量与显式配置容量限制。 | `test_round_19_evaporator_heat_respects_direction_and_capacity` | [PNG](../artifacts/adversarial_review/round_19.png) |
| 20 | 对外公开的冷凝器流量指数必须影响方程。 | 新增外部流量比，并按`UA∝flow^n`缩放空气侧散热。 | `test_round_20_condenser_external_flow_parameter_changes_rejection` | [PNG](../artifacts/adversarial_review/round_20.png) |
| 21 | 投影后的漂亮守恒量不能证明投影前轨迹守恒，也不能证明初态稳态。 | 时序和诊断独立输出投影前M/U误差、修正范数、缩放导数；非稳态初态明确报警。 | `test_round_21_projection_and_initialization_are_independently_observable` | [PNG](../artifacts/adversarial_review/round_21.png) |
| 22 | 数值到达终点不等于启动降温目标达成。 | 当时先拆成轨迹完整性、场景目标、保护观察、数值质量四维状态；当前版本已追加独立“物理一致性”形成五维。 | `test_startup_goal_is_not_conflated_with_trajectory_completion` | [PNG](../artifacts/adversarial_review/round_22.png) |
| 23 | 质量/能量误差超限时不得继续给出正常工程判定。 | 质量漂移、能量残差、充注误差和投影前误差进入独立数值否决。 | `test_numerical_quality_failure_downgrades_report` | [PNG](../artifacts/adversarial_review/round_23.png) |
| 24 | 全局关闭保护必须在运行前而不是报告后提醒。 | 每页红色横幅、运行二次确认、ZIP manifest写入`protection_disabled`。 | `test_global_protection_disable_is_visible_on_every_page_and_requires_confirmation` | [PNG](../artifacts/adversarial_review/round_24.png) |
| 25 | 场景切换后继续显示旧云图会造成截图错配。 | 旧批次默认隐藏，必须明确确认后才展示。 | `test_scenario_switch_hides_old_batch_until_explicitly_confirmed` | [PNG](../artifacts/adversarial_review/round_25.png) |
| 26 | 结果没有批次身份就不能复现或可靠转述。 | 固定显示场景、预设/配置哈希、`run_id`、UTC时间；当时的四维可信矩阵已在后续复审扩为五维。 | `test_result_page_shows_identity_and_four_independent_statuses` | [PNG](../artifacts/adversarial_review/round_26.png) |

## 自动证据

- 26轮证据清单：[`review_manifest.json`](../artifacts/adversarial_review/review_manifest.json)
- pytest原始JUnit：[`junit.xml`](../artifacts/adversarial_review/junit.xml)
- 全项目回归原始JUnit：[`full_regression_junit.xml`](../artifacts/adversarial_review/full_regression_junit.xml)
- 新增定向套件：`40 passed，40 subtests passed`。
- R410A标准容差180 s启动与180 s负载阶跃重新运行：`2 passed`。
- 2026-07-17 最终组合全项目回归：核心套件 `250 passed，130 subtests passed in 267.10s`，R410A 慢速验收 `2 passed in 260.74s`，合计 `252 passed，130 subtests passed`。合并 JUnit 的 `tests` 属性为 382（252 个主测试 + 130 个 subtests），`0 failures / 0 errors / 0 skipped`。

复现命令：

```powershell
.\.venv\Scripts\python.exe -m pytest -q `
  tests\test_adversarial_controls.py `
  tests\test_adversarial_physics.py `
  tests\test_adversarial_engine.py `
  tests\test_adversarial_ui.py `
  --junitxml=artifacts\adversarial_review\junit.xml
.\.venv\Scripts\python.exe scripts\generate_adversarial_evidence.py
.\.venv\Scripts\python.exe -m pytest -q `
  --ignore=tests\test_r410a_preset.py `
  --junitxml=artifacts\adversarial_review\core_regression_junit.xml
.\.venv\Scripts\python.exe -m pytest -q tests\test_r410a_preset.py `
  --junitxml=artifacts\adversarial_review\r410a_regression_junit.xml
.\.venv\Scripts\python.exe scripts\merge_junit_reports.py `
  artifacts\adversarial_review\core_regression_junit.xml `
  artifacts\adversarial_review\r410a_regression_junit.xml `
  --output artifacts\adversarial_review\full_regression_junit.xml
```

保持 Streamlit 服务同时在线时，单进程全量命令曾在 604 s 外部上限被终止，因此没有把该次尝试记作通过；上述两段在相同代码上分别完整退出为 0，再无损合并 JUnit。拆分只隔离两个已知慢速验收文件，没有删减测试项。

## 仍然不能越界声称的事项

1. 当前区段仍是固定维数经验区段；本轮增加了矩阵病态门禁，但没有把它冒充成已完成的真实拓扑切换和物理状态重映射。
2. 后续版本已改为按场景语义让负载阶跃、水箱扫描、最小开停时间、PID 对比和低流量工况执行闭环稳态根求解，不再由定速/变速决定；这仍只是集总缩减方程内的数值平衡，不证明真实机组稳态容量。
3. 180 s通过只证明数值轨迹到达请求终点；是否进入温控带、连续保持300 s、恢复或出现风险由独立“场景目标”状态判断。
4. 1小时守恒、双锚点容量标定、厂家机组实测拟合、真实 EEV/传感器动态、空间 CFD 与安全认证仍未完成。

## 后续第一性原理复审

本文件保留 2026-07-17 的 26 轮历史证据与当时测试名称。当前代码又对闭环初始化、解析保持的保护计时、控制周期内高低压/冻结安全根、停机高低侧因果性，以及启动瞬态/持续运行物理门槛进行了追加对抗审查。最新机制、定向测试和剩余欠定边界见[第一性原理对抗复审](first_principles_adversarial_review.md)。
