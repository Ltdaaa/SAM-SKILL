# Two-Round Mixed Trajectory Dataset Design

## Goal

在现有 `instruction_focus_sam` 项目基础上，构建一套真正的多轮交互式轨迹数据集。该数据集不再把一次 `point / box / point_box` 调用视为完整过程，而是把文本驱动的 SAM 分割组织成最多两轮的交互序列：

- 第 1 轮：执行初始 prompt 动作，得到初始 mask
- 第 2 轮：根据第 1 轮 mask 与 GT 的差异，生成纠错动作并再次调用 SAM
- 最终：记录完整轨迹、两轮结果变化和结局标签

第一版数据集采用混合场景：

- 医疗图像：`Kvasir`、`ISIC`
- 自然图像：`PASCAL VOC`

文本层统一保持简洁：

- 医疗：单类别名词，如 `a polyp`
- VOC：单类别名词，如 `a dog`、`a person`

## Problem

当前项目已经能生成：

- 文本到图像的 focus 依据
- `point / box / point_box` prompt
- 单次 SAM 分割结果
- 单轮 prompt trial 数据

但这还不是真正的轨迹数据。真实交互场景下，第一次分割往往并不完美，后续需要基于当前 mask 继续修正：

- 漏分区域需要补正点或补框
- 误分区域需要加负点抑制
- 有时需要同时做补充和收紧

因此新的研究重点应从“单步 prompt 哪个最好”，转向“给定当前分割状态，下一步应该采取什么纠错动作”。

## Recommended Approach

采用 **两轮、GT 驱动、离线构建** 的标准版方案。

核心原则如下：

1. 第 1 轮只负责产生初始分割。
2. 第 2 轮只负责纠错，不再无限扩展多轮。
3. 纠错动作通过 `GT` 与第 1 轮 mask 的差异离线生成，保证轨迹标签质量。
4. 数据集本身优先追求高质量、可解释和可复用，而不是先模拟一个完全在线的 agent。

这是当前最稳的切入方式，因为它兼顾：

- 可实现性
- 轨迹语义清晰
- 后续论文叙事完整
- 对训练调度器、做规则挖掘、做检索推荐都友好

## Alternatives Considered

### Option A: 两轮 GT 驱动离线轨迹

优点：

- 能明确区分漏分与误分
- 纠错动作标签质量最高
- 最适合先构建研究型数据集

缺点：

- 第 2 轮依赖 GT，因此是离线轨迹而非在线 agent

### Option B: 两轮启发式无 GT 纠错

优点：

- 更接近测试时真实推理

缺点：

- 标签噪声大
- 第一版很容易做脏

### Option C: 三轮或更多轮轨迹

优点：

- 更接近真实交互链条

缺点：

- 复杂度上升明显
- 数据结构、动作空间和计算成本都会膨胀

最终决定采用 **Option A**。

## Scope

本次设计覆盖以下内容：

- 构建两轮交互轨迹数据集
- 支持医疗图像与自然图像混合
- 为每条轨迹记录完整状态转移与动作信息
- 支持正点、负点、框、点框混合的纠错动作
- 支持最终结局标注和改进幅度统计

本次设计暂不覆盖：

- 三轮及以上轨迹
- 真实在线 agent 决策
- 基于大语言模型的视觉工具调用
- 复杂文本描述、多目标关系描述
- 新的 focus 训练方法

## Dataset Definition

### Core Unit

新的最小单位不再是单个 `trial`，而是一条 **trajectory**，表示：

- 一张图像
- 一条文本指令
- 一次初始动作
- 一次基于反馈的纠错动作
- 两轮 SAM mask
- 一次完整结局

### Trajectory-Level Fields

每条 trajectory 至少包含：

- `trajectory_id`
- `dataset_name`
- `image_id`
- `image_path`
- `gt_mask_path`
- `text_instruction`
- `text_template_type`
- `target_class`
- `focus_map_path`
- `target_meta`
- `round1_step`
- `round2_step`
- `final_outcome`

### Step Fields

每一轮 step 至少包含：

- `step_index`
- `action_type`
- `prompt_variant`
- `prompt_params`
- `sam_mask_path`
- `iou`
- `dice`
- `mask_area_ratio`

其中：

- 第 1 轮 `action_type` 只能来自初始动作空间
- 第 2 轮 `action_type` 只能来自纠错动作空间

### Feedback Fields

第 2 轮之前，要显式保存中间反馈：

- `feedback_type`
- `missing_area_ratio`
- `extra_area_ratio`
- `missing_component_count`
- `extra_component_count`
- `round1_error_summary`

`feedback_type` 只允许：

- `under_segmented`
- `over_segmented`
- `mixed_error`
- `already_good`

### Final Outcome Fields

每条 trajectory 的结局至少包含：

- `round1_iou`
- `round2_iou`
- `delta_iou`
- `round1_dice`
- `round2_dice`
- `improved`
- `outcome_tag`

`outcome_tag` 只允许：

- `improved`
- `unchanged`
- `degraded`
- `round1_good_enough`

## Data Sources

### Medical Images

- `Kvasir-SEG`
- `ISIC`

文本统一为单类别名词：

- `a polyp`

### Natural Images

- `PASCAL VOC`

自然图像第一版只做单类别名词文本，例如：

- `a person`
- `a dog`
- `a bicycle`
- `a cat`

不引入位置描述、关系描述和长文本模板。

## Text Policy

第一版统一采用低复杂度文本策略。

### Medical

默认模板：

- `a polyp`

可保留少量模板变体，但不作为本轮重点。

### VOC

从目标实例所属类别直接派生：

- `a <class_name>`

例如：

- `a dog`
- `a person`
- `a horse`

目标是先让文本层跨域统一，而不是先做复杂语言覆盖。

## Round-1 Action Space

第 1 轮初始动作空间保持简洁，沿用已有能力：

- `point`
- `box`
- `point_box`

并继续保留若干初始变体，例如：

- `point_center`
- `point_edge`
- `box_tight`
- `box_medium_expand`
- `point_box_center_tight`

第 1 轮的目标不是追求最终最好，而是制造多样的初始状态，让第 2 轮纠错轨迹更有信息量。

## Round-2 Correction Space

第 2 轮动作按错误类型定义。

### Under-Segmentation Corrections

当 `GT - pred` 明显非空时，可生成：

- `add_pos_point`
- `add_pos_points`
- `add_local_box`
- `add_pos_point_box`

动作来源：

- 在漏分区域中心放正点
- 在多个漏分连通域放多个正点
- 围绕主要漏分区域生成局部补框
- 用正点 + 局部框联合补救

### Over-Segmentation Corrections

当 `pred - GT` 明显非空时，可生成：

- `add_neg_point`
- `add_neg_points`
- `tighten_box`

动作来源：

- 在主要误分区域中心放负点
- 在多个误分连通域放多个负点
- 生成更紧的框约束分割范围

### Mixed Error Corrections

当同时存在明显漏分与误分时，可生成：

- `pos_neg_points`
- `pos_point_tight_box`
- `neg_point_local_box`

第一版可只保留最稳的 1-2 种混合纠错形式，避免动作空间爆炸。

## GT-Driven Feedback Logic

纠错反馈完全由第 1 轮结果与 GT 差异离线生成。

### Missing Region

定义：

- `missing_mask = gt_mask AND NOT round1_mask`

表示漏分部分。

### Extra Region

定义：

- `extra_mask = round1_mask AND NOT gt_mask`

表示误分部分。

### Feedback Decision

根据 `missing_area_ratio` 与 `extra_area_ratio` 判断：

- 仅漏分显著：`under_segmented`
- 仅误分显著：`over_segmented`
- 两者都显著：`mixed_error`
- 两者都很小：`already_good`

阈值应集中配置，避免散落在多个模块里。

## Trajectory Generation Policy

每个 `(image, text)` case 不再只生成单步试验，而是生成多条两轮轨迹。

建议流程如下：

1. 读取图像、GT 和文本。
2. 生成 focus map。
3. 枚举第 1 轮初始 prompt。
4. 跑第 1 轮 SAM，得到 `mask_1`。
5. 计算漏分区域与误分区域。
6. 基于误差类型生成第 2 轮纠错动作候选。
7. 跑第 2 轮 SAM，得到 `mask_2`。
8. 记录两轮指标变化与最终结局。

### Candidate Control

为避免轨迹数爆炸，第一版需要控制每个 case 的轨迹数量：

- 每个第 1 轮动作只保留有限个代表性变体
- 每种反馈类型只生成有限个第 2 轮候选
- 优先覆盖“成功纠错”“无效纠错”“错误纠错”三类轨迹

## Quality Targets

第一版混合轨迹数据集要显式保留三类数据：

- `successful_correction`
- `ineffective_correction`
- `harmful_correction`

这样后续既能训练调度器，也能分析“什么情况下第二步会帮忙，什么情况下会变差”。

## Output Layout

建议输出目录结构为：

```text
outputs/mixed_two_round_trajectory_dataset/
  manifest.json
  trajectories.jsonl
  summary.csv
  focus_maps/
  masks/
  previews/
```

其中：

- `trajectories.jsonl`：一条轨迹一行
- `summary.csv`：用于快速统计与筛选
- `masks/`：保存 round1 与 round2 的 mask
- `previews/`：保存两轮前后对比图

### Summary Fields

`summary.csv` 至少包含：

- `trajectory_id`
- `dataset_name`
- `image_id`
- `target_class`
- `text_instruction`
- `round1_action_type`
- `round2_action_type`
- `feedback_type`
- `round1_iou`
- `round2_iou`
- `delta_iou`
- `outcome_tag`

## Cross-Dataset Consistency

混合数据集必须保证字段语义一致。

需要统一的部分：

- 文本格式
- 轨迹字段
- 指标定义
- 反馈类型
- 结局标签

允许不同的部分：

- `target_class` 值域
- 图像分辨率
- 医疗与自然图像的目标形态统计

## Error Handling

需要显式处理以下情况：

- GT 为空或异常时跳过样本并记录日志
- 第 1 轮 prompt 非法时标记无效轨迹
- 第 2 轮纠错动作生成失败时记录为 `no_valid_correction`
- SAM 推理异常时不中断整批构建，而是记录失败样本
- 超大图像时允许使用稳定性 fallback，但不能改变轨迹标签定义

## Verification

成功标准包括：

- 能在 Kvasir、ISIC、VOC 的小子集上稳定生成两轮轨迹
- 每条轨迹都包含完整的 `round1 -> feedback -> round2 -> outcome`
- 轨迹中存在改进、无变化和退化三类样本
- 预览图能清晰展示两轮 prompt 与两轮 mask 变化
- 不同数据集输出字段完全兼容，可直接拼接分析

## Risks

- 如果第 2 轮动作空间过大，轨迹规模会快速膨胀
- 如果第 1 轮初始动作太强，很多样本会变成 `already_good`，削弱轨迹价值
- 如果第 2 轮过于依赖复杂混合动作，第一版实现复杂度会明显上升
- VOC 多实例场景下，目标实例选择要谨慎，否则文本到 mask 的对应关系会模糊

## Decision

第一版正式采用如下方案：

1. 最多两轮交互
2. 第 1 轮使用现有 `point / box / point_box`
3. 第 2 轮使用 GT 驱动纠错动作
4. 数据源使用 `Kvasir + ISIC + VOC`
5. 文本统一采用单类别名词
6. 数据集目标优先是高质量、可解释、可复用的离线轨迹集

后续如效果稳定，再扩展到：

- 三轮交互
- 无 GT 启发式反馈
- 可训练 manager / agent
- 更丰富的自然图像文本模板
