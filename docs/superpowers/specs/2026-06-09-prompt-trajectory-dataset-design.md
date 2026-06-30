# Prompt Trajectory Dataset Design

## Goal

在现有 `instruction_focus_sam` 项目基础上，构建一套**单轮、全枚举、结果型**的文本驱动 SAM prompt 轨迹数据集。该数据集不再以训练复杂调度模型为首要目标，而是系统记录：

- 文本指令如何约束目标理解
- 不同 prompt skill 及其正确/错误变体如何影响 SAM 分割结果
- 每个样本在完整 prompt 尝试集合下的最终最优/最差/失败结局

最终产出应是一套可复用的结构化数据资产，用于后续规则提炼、相似样本检索、轻量推荐系统和论文分析。

## Problem

当前项目已经具备：

- `focus map` 生成能力
- `point / box / point_box` prompt skill
- SAM 推理接口
- 不同动作效果评估能力

但现有系统的主视角仍然是“选择一个最优动作”，这会把大量有价值的信息丢进模型黑箱中：

- 正确 prompt 为什么有效
- 错误 prompt 为什么失败
- 框大小、框位置、点位置、点数量、点框组合如何影响结果
- 文本条件变化是否会改变最优 prompt 策略

因此，本次工作需要把问题从“训练 manager”重构为“构建 prompt 交互轨迹数据集”。

## Recommended Approach

采用**标准版单轮轨迹数据集**方案：

- 每个样本只做一轮 SAM 交互
- 对同一张图像和同一条文本指令，系统枚举多种 prompt 变体
- 每种 prompt 变体都独立执行 SAM
- 仅记录最终 mask 和评估结果，不做多轮 refinement
- 在样本级汇总所有尝试的结局，显式标注最优、次优、失败和错误调度

这会把原来的“单动作输出”改造成“完整动作试验场”。

## Why This Approach

相比直接继续优化 manager，这个方向有四个明确优势：

- **可解释**：每种 prompt 的成败都显式记录，而不是被压缩成一个类别标签。
- **可复用**：后续训练轻量调度器、做 KNN 检索、做规则树或做数据分析时，都可以直接复用这套数据。
- **成本可控**：单轮全枚举比多轮 agent 轨迹更容易实现，也更容易先做出稳定版本。
- **论文叙事更强**：工作重心从“一个黑箱模型的增量”转向“文本驱动 prompt 交互规律的数据化研究”。

## Scope

本次迭代将完成：

- 基于 Kvasir-SEG 构建单轮 prompt 轨迹数据集
- 保留文本条件、GT、focus 信息、prompt 参数、SAM mask 和结果评估
- 系统化覆盖正确与错误 prompt 变体
- 生成样本级 `final_outcome`
- 提供批量生成脚本与结构化输出

本次迭代不会完成：

- 多轮交互轨迹
- 新的前端 focus 训练
- 新的 trainable manager
- 新的论文写作文档
- 知识图谱本体设计

## Dataset Definition

### Core Unit

数据集的最小单元是一个 `case`，表示：

- 一张图像
- 一条文本指令
- 一组 prompt 尝试
- 一组对应的 mask 结果
- 一次完整结局汇总

### Case Fields

每个 `case` 至少包含以下字段：

- `case_id`
- `image_id`
- `image_path`
- `gt_mask_path`
- `text_instruction`
- `text_template_type`
- `focus_artifact`
- `target_meta`
- `trial_ids`
- `final_outcome`

其中：

- `focus_artifact` 保存与文本相关的定位依据，例如 `focus_map_path` 和必要统计量
- `target_meta` 保存 GT 驱动的目标几何属性
- `final_outcome` 汇总所有尝试后的结局

### Trial Fields

每个 `trial` 表示一次独立 prompt 尝试，至少包含：

- `trial_id`
- `case_id`
- `skill_type`
- `prompt_variant`
- `prompt_params`
- `prompt_quality_tag`
- `sam_mask_path`
- `iou`
- `dice`
- `mask_area_ratio`
- `outcome_tag`

其中：

- `skill_type` 只允许 `point`、`box`、`point_box`
- `prompt_variant` 用于标识该 skill 下的具体扰动策略
- `prompt_quality_tag` 用于描述 prompt 是否正确，如 `correct`、`near_correct`、`wrong`
- `outcome_tag` 用于描述该 trial 结局，如 `best`、`good`、`acceptable`、`bad`、`failure`

## Text Layer

本次数据集必须保留文本条件，但第一阶段不追求开放词汇复杂性，而采用模板化文本。

### Initial Template Set

第一阶段使用三类模板：

- 类别文本：`a polyp`
- 尺度文本：`a small polyp` / `a large polyp`
- 位置文本：`the polyp near the upper-left region`

### Template Policy

- 每张图至少生成 3 条文本
- 文本模板由 GT 几何属性自动派生
- 文本字段要记录模板来源，便于后续分析“文本变化是否改变 prompt 最优策略”

## Prompt Action Space

### Point Variants

`point` 类至少覆盖：

- `point_center`
- `point_edge`
- `point_random_inside`
- `point_near_offset`
- `point_wrong_far`
- `multi_point_inside`
- `multi_point_mixed`

定义原则：

- `point_center`：接近 GT 几何中心
- `point_edge`：落在 GT 边缘附近
- `point_random_inside`：GT 内部随机正点
- `point_near_offset`：在目标附近但偏离中心
- `point_wrong_far`：明显落在 GT 外部
- `multi_point_inside`：多个 GT 内部点
- `multi_point_mixed`：至少一个正确点与一个错误点混合

### Box Variants

`box` 类至少覆盖：

- `box_tight`
- `box_medium_expand`
- `box_large_expand`
- `box_shifted`
- `box_partial_cover`
- `box_wrong`

定义原则：

- `box_tight`：GT 紧框
- `box_medium_expand`：轻度扩张框
- `box_large_expand`：大幅扩张框
- `box_shifted`：位置偏移但尺度近似
- `box_partial_cover`：只覆盖目标局部
- `box_wrong`：明显错误框

### Point-Box Variants

`point_box` 类至少覆盖：

- `point_box_center_tight`
- `point_box_center_medium`
- `point_box_edge_tight`
- `point_box_wrong_point_tight`
- `point_box_multi_medium`

定义原则：

- 正确点 + 正确框
- 边缘点 + 正确框
- 错误点 + 正确框
- 多点 + 扩张框

### Quality Coverage

动作空间必须显式覆盖三类质量层级：

- 正确 prompt
- 次优但合理 prompt
- 明显错误 prompt

这样数据集中才会同时存在“正确调度”和“错误调度”的知识样本。

## Target Meta

每个样本都要从 GT mask 中提取目标几何信息，至少包括：

- `gt_area_ratio`
- `bbox_aspect_ratio`
- `centroid_x`
- `centroid_y`
- `touches_border`
- `component_count`

若实现简单且稳定，可继续补充：

- `solidity`
- `perimeter_ratio`
- `elongation`

这些字段是后续做 prompt 规律总结的重要基础。

## Data Flow

1. 读取图像、GT mask 和文本模板。
2. 通过现有前端生成与文本相关的 `focus_map`。
3. 从 GT mask 中提取 `target_meta`。
4. 根据 GT 与图像尺寸，生成标准版 prompt 变体集合。
5. 对每个 prompt 变体调用 SAM，输出对应 mask。
6. 计算每个 trial 的 IoU、Dice、面积比等指标。
7. 为每个 trial 标记 `prompt_quality_tag` 与 `outcome_tag`。
8. 汇总该 `case` 的最优 trial、最差 trial、可接受 trial 集合和失败 trial 集合。
9. 将 `case`、`trial`、`mask` 和可视化结果写入输出目录。

## Output Layout

建议输出目录结构如下：

```text
outputs/prompt_trajectory_dataset/
  manifest.json
  cases.jsonl
  trials.jsonl
  summary.csv
  focus_maps/
  masks/
  previews/
```

各文件职责：

- `manifest.json`：版本、数据来源、生成参数、动作空间说明
- `cases.jsonl`：样本级记录
- `trials.jsonl`：trial 级记录
- `summary.csv`：便于快速统计和表格分析
- `focus_maps/`：保存 focus map 工件
- `masks/`：保存 trial 输出 mask
- `previews/`：保存可视化图

## Outcome Policy

### Trial-Level Outcome

每个 trial 按阈值分桶：

- `best`
- `good`
- `acceptable`
- `bad`
- `failure`

阈值不应硬编码在多个地方，而应集中在配置中统一定义。

### Case-Level Outcome

每个 case 汇总：

- `best_trial_id`
- `worst_trial_id`
- `best_skill_type`
- `successful_trials`
- `failed_trials`
- `oracle_iou`

其中 `oracle_iou` 表示该 case 在全部 prompt 尝试中的最高可达效果。

## Implementation Units

- `instruction_focus_sam/prompt_skills.py`
  复用现有 skill 逻辑，并扩展为可生成标准版 prompt 变体的辅助函数。

- `instruction_focus_sam/action_evaluation.py`
  复用现有评估流程，并扩展为 trial 批量评估接口。

- `instruction_focus_sam/visualization.py`
  复用现有可视化输出，支持保存 trial 级预览图。

- `instruction_focus_sam/trajectory_dataset.py`
  新增数据结构、prompt 变体生成、trial 组织、序列化和结局汇总逻辑。

- `experiments/build_prompt_trajectory_dataset.py`
  新增批量构建脚本，负责遍历数据集并写出完整结构化结果。

- `tests/`
  新增 prompt 变体生成、trial 聚合、结局标注和 JSON 序列化相关测试。

## Error Handling

需要显式处理以下情况：

- 文本或图像特征缺失时，当前 case 跳过并记录原因
- 某个 prompt 变体生成非法参数时，不中断整个 case，而是记录 `invalid_prompt`
- SAM 推理异常时，为该 trial 标记失败并继续下一个 trial
- GT 为空或异常时，跳过该样本并写入日志

目标是保证批量构建过程对单样本失败具有鲁棒性。

## Verification

成功标准包括：

- 能在小样本 Kvasir 子集上稳定生成 `case` 和 `trial` 数据
- 每个 case 至少包含完整的标准版 prompt 变体集合，或有明确缺失原因
- 能产出可读取的 `cases.jsonl`、`trials.jsonl`、`summary.csv`
- 预览图能正确展示 prompt、focus map、SAM mask 和 GT mask
- 样本级结果中能明确区分最优、次优和失败 trial

## Risks

- 如果 prompt 变体过多，数据生成耗时会明显增加，因此动作空间需要先标准化再扩展。
- 如果所有 prompt 都直接依赖 GT 派生，数据会偏“理想化”，后续需要逐步引入更真实的文本 grounding 偏差。
- Kvasir 是单类别数据，文本多样性有限，因此第一阶段更适合研究“文本条件下的 prompt 行为规律”，而不是开放类别 grounding。

## Decision

按“标准版单轮全枚举轨迹数据集”推进实现。优先完成：

1. 固定 prompt 变体清单  
2. 固定输出字段与目录结构  
3. 在 Kvasir 子集上打通完整生成流程  
4. 以结构化数据为主产出，而不是继续优化 manager
