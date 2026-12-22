# DECA：跨机器人执行语义差分与最小反例研究规格

状态：研究设计 / 尚未报告实验结果（2026-12-18）
目标：CPU-first、零付费 API；先构造可证伪的算法与仿真基准，再决定是否扩展真实机器人。

## 1. 问题定义

同一个 policy 输出相同数值 action，不代表不同机器人执行栈产生相同物理行为。差异可能来自坐标系、单位、关节顺序、动作归一化、限幅、插值、控制频率、延迟、夹爪约定和 reset 状态。

DECA（Deployment Execution Contract Audit）研究：给定 policy、任务目标、机器人描述、控制器配置和执行轨迹，自动判断两个部署栈是否满足声明的语义契约；若不满足，定位最小可复现反例，并区分策略差异、适配器差异与控制器差异。

边界：软件审计和仿真不等于真实机器人安全认证；任何实机结论必须独立验证。

## 2. 执行语义契约

定义一个执行契约 C = (F, U, J, L, I, T, D, R)：
- F：坐标系与变换链（base / tool / camera / world）；
- U：位置、角度、速度、力矩等单位；
- J：关节名称、顺序、方向与零位偏置；
- L：位置、速度、加速度、力矩及夹爪约束；
- I：动作插值与保持策略（zero-order hold / linear / spline）；
- T：控制周期、时间戳和时钟基准；
- D：通信与执行延迟模型；
- R：reset、终止、碰撞和异常恢复语义。

每个字段必须携带来源、版本和可信状态 KNOWN / UNKNOWN / CONFLICT。未知字段不得从数组长度、变量名或默认配置猜测。

## 3. 轨迹统一表示

每个执行事件表示为 e_i = (t_i, q_i, x_i, a_i, u_i, m_i)，分别记录时间、关节状态、末端状态、策略动作、控制器实际命令和元数据。

跨栈比较前先执行语义规范化：
1. 验证 frame transform 是否完整且可组合；
2. 统一 SI 单位，但不覆盖原始数据；
3. 按显式 joint-name mapping 对齐关节，不按数组位置猜测；
4. 对时间戳执行单调性、时钟偏移和采样率检查；
5. 保留控制器限幅、插值和延迟作为语义的一部分，而不是预处理时抹掉。

规范化失败必须返回 UNKNOWN / INCOMPATIBLE，而不是强行对齐。

## 4. 差分算法

### 4.1 多层差分

对两执行栈 A、B 计算：
- Contract delta：字段级契约不一致；
- State delta：相同语义时刻的状态差；
- Action delta：策略输出与实际控制命令差；
- Event delta：接触、夹爪、终止、碰撞等离散事件差；
- Temporal delta：延迟、抖动、事件顺序与持续时间差。

连续状态差异使用带单位和尺度的归一化度量；离散事件采用时序逻辑违例；时间对齐只允许在声明容差内做有界匹配，不允许 unrestricted DTW 掩盖延迟故障。

### 4.2 约束违例

把每个任务写成可执行约束集合，例如：
- workspace：末端必须位于指定工作空间；
- joint limits：关节状态始终位于硬约束内；
- velocity / acceleration：动作变化率受限；
- event order：抓取前必须到达预抓取状态；
- temporal bound：指定事件必须在时间窗内发生；
- terminal condition：两栈必须对成功 / 失败 / 超时使用一致定义。

输出违例类型、首次违例区间、相关契约字段和最小轨迹片段。

### 4.3 风险加权语义距离

候选指标：D = w_c D_contract + w_s D_state + w_a D_action + w_e D_event + w_t D_time。

权重不能手工挑选后宣称普适。第一阶段分别报告各分量；融合权重仅在独立 validation tasks 上拟合，并在 held-out tasks 上评估。

## 5. 最小反例生成

目标是在保持同一语义违例的条件下，缩短轨迹并减少无关事件。

比较三种方法：
1. 标准 ddmin：按片段分块删除；
2. 时间窗二分 / greedy deletion；
3. dependency-aware reduction：构建动作、状态、事件和契约字段依赖图，只删除不破坏前置条件的节点。

反例有效性判定器必须重放完整约束，且同一反例在固定种子下可重复触发。报告最小化率、保真率、调用次数、运行时间和误删率。

## 6. 可证伪假设

- H1：语义契约差分能检出原始 action-vector equality / RMSE 检查漏掉的坐标、单位、关节映射和时间语义错误。
- H2：dependency-aware reduction 在相同违例保真率下，比标准 ddmin 减少重放次数或反例长度。
- H3：保留时间和离散事件语义的有界对齐，比 unrestricted DTW 更能识别时序故障。
- H4：契约字段完整度与差分置信度相关；UNKNOWN 元数据应降低结论等级。

若这些假设在强基线下不成立，应缩小研究主张，而不是增加模块掩盖失败。

## 7. CPU 仿真基准

第一阶段不依赖真实机器人和 GPU。构造可控的确定性轨迹生成器，注入单一与组合故障：
- frame：左手 / 右手坐标系混淆、旋转方向反转；
- unit：m ↔ mm、rad ↔ deg；
- joint：排列交换、符号反转、零位偏置；
- action：归一化范围错配、clip / scale 错误；
- timing：控制频率变化、固定延迟、抖动、时间戳偏移；
- controller：插值方式变化、饱和、保持策略变化；
- events：夹爪状态反转、提前终止、碰撞标志丢失。

每个 case 有 ground-truth fault label、影响区间和可重放 seed。先单故障，再组合故障；训练 / 调参 tasks 与最终测试 tasks 分离。

## 8. 强基线与指标

基线：
- B0 raw action equality / RMSE；
- B1 normalized state trajectory distance；
- B2 bounded timestamp matching；
- B3 DTW（作为可能掩盖时序问题的对照）；
- B4 standard ddmin；
- B5 greedy deletion；
- B6 contract-aware DECA。

指标：fault detection precision / recall / F1、false alarm per trajectory、localization IoU、time-to-detect、counterexample preservation rate、replay count、reduction ratio、runtime、UNKNOWN handling accuracy。

必须按故障类别、组合故障、任务难度分别报告；不只给总体平均值。

## 9. 分阶段实现

Phase A：契约 schema + 严格 validator + 单元测试；
Phase B：合成轨迹与故障注入器；
Phase C：多层差分与约束判定器；
Phase D：三种最小反例算法对照；
Phase E：LeRobot simulation adapter；
Phase F：ROS 2 trace adapter（需要真实 ROS 2 环境时再做）；
Phase G：真实机器人日志验证，须明确数据来源和安全审查。

每阶段产出固定数据集版本、配置、seed、运行命令、原始预测和统计报告。

## 10. 论文门槛

只有在至少两类独立执行环境或机器人模拟器中，DECA 相对强基线稳定提高故障检出 / 定位，且反例缩减有显著效率收益，才考虑方法论文。

仅在一个模拟器中注入人工错误，只能称为 proof-of-concept。没有实机日志，不得宣称真实机器人部署可靠性。不得宣称安全认证。

## 11. 第一周交付

1. 完成 JSON/YAML 契约 schema 和严格 validator；
2. 完成 7 类单故障的确定性合成轨迹；
3. 实现 B0、B1、B2、B4；
4. 建立 20 个固定 seed 的最小 benchmark；
5. 输出 detection / localization / reduction 三张基准表；
6. 由独立审计检查时间戳对齐、单位规范化和 joint mapping 是否存在信息泄漏。