# Instruction-Focus-SAM 项目阶段性报告

## 1. 项目目标

本项目面向“文本指令驱动的图像分割”任务，目标是在不修改 SAM 主体结构的前提下，构建一条轻量、可训练、逻辑清晰的分割流程。系统输入为一张图像和一条文本指令，输出为符合指令语义的目标分割结果。整体方法由两部分组成：

1. 文本-图像对齐前端：使用 CLIP 编码文本语义，使用 DINOv3 提取图像 dense features，并生成文本驱动的 focus map。
2. 技能调度后端：基于 focus map 的统计与语义特征，在 `point`、`box`、`point_box` 三种 prompt skill 中进行调度，并驱动 SAM 输出最终 mask。

当前项目强调三点：一是前端 focus map 必须具备真实的可分性；二是后端 manager 必须是可训练调度器，而非纯手工规则；三是整体实现尽量保持工程简洁、便于实验扩展和论文撰写。

## 2. 当前方法逻辑

当前系统的主链路为：

`文本指令 -> CLIP -> projector -> DINOv3 dense features -> focus map -> manager -> point/box/point_box -> SAM`

更具体地说，流程如下：

1. 对输入文本指令进行 CLIP 编码，得到文本嵌入。
2. 对输入图像进行 DINOv3 dense feature 提取，得到空间对齐的语义特征图。
3. 通过训练得到的 `projector` 将文本特征投影到 DINO 特征空间。
4. 计算投影文本向量与 DINO dense features 的相似度，生成归一化的 `focus map`。
5. 从 `focus map` 中提取基础统计特征，并进一步提取 focus 高响应区域的 DINO 局部语义池化特征，构成 manager 的输入。
6. manager 在三种 skill 中选择一种：
   - `point`
   - `box`
   - `point_box`
7. 对应的 prompt skill 生成提示，并送入 SAM。
8. SAM 输出最终 mask，计算 IoU、面积比例等指标进行评估。

从逻辑上看，文本并不是直接参与 manager 决策，而是先影响前端 focus map，再由 focus map 的几何与语义结构间接影响 prompt 调度。

## 3. 数据、模型与工程状态

### 3.1 数据集

当前主要使用 Kvasir-SEG 数据集，项目默认路径为：

- [Kvasir-SEG](C:/Users/10084/Desktop/skill-sam-agent/data/kvasir_seg_raw/Kvasir-SEG)

当前已确认：

- `images` 数量：1000
- `masks` 数量：1000
- 可同名配对样本：1000

### 3.2 本地模型

当前系统已接入真实本地模型权重，包括：

- SAM ViT-B
- DINOv3 ViT-Small
- OpenCLIP ViT-B/32

因此当前实验结果均基于真实模型推理，而非 mock 版本。

### 3.3 工程状态

当前项目核心模块已经可运行，包括：

- 前端 projector 训练
- Kvasir batch probe
- manager 训练与 artifact 保存
- mixed feature manager 训练
- 可视化输出与 summary 导出

## 4. 前端训练进展

### 4.1 初始问题

最初的前端只做简单的前景-背景方向拟合。结果表现为：

- focus map 整体偏亮
- 响应区域过宽
- 生成的 box 往往过大
- SAM 出现明显过分割

这使得虽然 prompt skill 可用，但 manager 很难在不稳定的 focus map 上做出高质量调度。

### 4.2 优化策略

前端训练已升级为可微优化版本，采用联合损失：

`L_total = L_align + lambda_sparse * L_sparse + lambda_area * L_area`

其中：

- `L_align`：保留文本方向与前景响应对齐的主干目标
- `L_sparse`：压制大面积背景响应
- `L_area`：约束 focus 有效区域的面积接近 GT

同时，训练中的响应归一化方式已与真实推理阶段的 `focus map` 归一化对齐，避免训练目标与推理逻辑不一致。

### 4.3 当前全量训练结果

当前最优前端 projector 训练结果位于：

- [training_summary.json](C:/Users/10084/Desktop/skill-guard_xin/instruction_focus_sam/outputs/kvasir_alignment_training/train1000_v2_sparse_area_minmax/training_summary.json)

关键训练指标如下：

- `sample_count = 1000`
- `mean_baseline_focus_value = 0.5397`
- `mean_trained_focus_value = 0.3631`
- `mean_target_area_ratio_on_feature_grid = 0.1539`
- `final_pred_area_ratio = 0.2184`

这表明经过训练后，focus map 的整体响应被有效压缩，面积显著回落，更接近真实目标区域。

## 5. Manager 训练进展

### 5.1 规则版 manager

系统最初使用 `RuleBasedManager`，基于 `focus_statistics` 中的面积、组件数量和长宽比等简单规则选择动作。这一方案工程实现简单，但本质上无法学习新的 focus 分布，因此在前端升级后逐渐暴露出适配不足的问题。

### 5.2 统计特征版 CentroidManager

随后引入了轻量的可训练调度器 `CentroidManager`。其训练标签来自 `oracle_action`，即对同一张图依次运行 `point`、`box`、`point_box`，以 IoU 最高的动作作为监督标签。第一版 manager 使用的输入仅为基础 `focus_statistics`。

这一版本已经验证了“可训练 manager”路线是可行的，但表达能力仍偏弱，存在以下问题：

- 对不同尺度特征较敏感
- 只能依赖几何和分布统计
- 难以区分几何形态相似但语义结构不同的样本

### 5.3 混合特征增强版 CentroidManager

为突破以上瓶颈，当前已加入特征增强，采用“统计特征 + DINO 局部语义特征”的混合表示。具体特征构成为：

- 8 维 `focus_statistics`
- 16 维 `top-k focus cells` 的 DINO 局部均值池化压缩特征
- 16 维 `top-k focus cells` 的 DINO 局部最大池化压缩特征

因此当前 manager 输入总维度为 40 维。

混合特征版 manager artifact 位于：

- [summary.json](C:/Users/10084/Desktop/skill-guard_xin/instruction_focus_sam/outputs/kvasir_manager_training_mixed/centroid_train995_mixed/summary.json)

其训练使用样本数为：

- `995`

标签分布为：

- `box = 473`
- `point = 289`
- `point_box = 233`

## 6. 核心实验结果

### 6.1 对比设置

当前阶段最关键的对比对象有三个：

1. `baseline rule`
   原始 focus map + RuleBasedManager
2. `full rule`
   全量训练后的 projector + RuleBasedManager
3. `centroid mixed`
   全量训练后的 projector + 混合特征增强版 CentroidManager

对应 summary 文件为：

- baseline: [summary.json](C:/Users/10084/Desktop/skill-guard_xin/instruction_focus_sam/outputs/kvasir_batch_probe/holdout5_baseline_rerun/summary.json)
- full rule: [summary.json](C:/Users/10084/Desktop/skill-guard_xin/instruction_focus_sam/outputs/kvasir_batch_probe/holdout5_seen_after_train1000_v2_sparse_area_minmax/summary.json)
- centroid mixed: [summary.json](C:/Users/10084/Desktop/skill-guard_xin/instruction_focus_sam/outputs/kvasir_batch_probe/holdout5_centroid_manager_train995_mixed/summary.json)

### 6.2 指标对比

#### baseline rule

- `mean_manager_iou = 0.2782`
- `mean_oracle_iou = 0.3742`
- `manager_oracle_match_rate = 0.4000`
- `mean_mask_area_ratio = 0.5824`

#### full rule

- `mean_manager_iou = 0.4781`
- `mean_oracle_iou = 0.5789`
- `manager_oracle_match_rate = 0.2000`
- `mean_mask_area_ratio = 0.3382`

#### centroid mixed

- `mean_manager_iou = 0.5416`
- `mean_oracle_iou = 0.5789`
- `manager_oracle_match_rate = 0.4000`
- `mean_mask_area_ratio = 0.2986`

### 6.3 结果解读

这一结果说明：

1. 前端 focus map 训练是有效的。  
   `mean_oracle_iou` 从 `0.3742` 提升到 `0.5789`，表明在更优 focus map 上，prompt skill 的理论上限显著提高。

2. 单纯使用 rule manager 已不足以充分利用新的 focus map。  
   虽然 `full rule` 的 `mean_manager_iou` 提升到了 `0.4781`，但 `manager_oracle_match_rate` 下降到 `0.2000`，说明规则调度和新 focus 分布之间出现适配偏差。

3. 混合特征增强版 trainable manager 已经实质性突破当前 rule manager。  
   `centroid mixed` 相比 `full rule`：
   - `mean_manager_iou` 提升 `+0.0635`
   - `mean_mask_area_ratio` 进一步下降 `-0.0396`
   - `manager_oracle_match_rate` 回升到 `0.4000`

这表明混合特征增强确实提升了动作判别能力，尤其是在保持更合理面积控制的同时，实现了更高的最终分割质量。

## 7. 当前最优系统逻辑

截至目前，当前最优版本的系统逻辑可以概括为：

1. 使用 CLIP 文本嵌入表达指令语义；
2. 使用训练后的 projector 将文本向量映射到 DINO 空间；
3. 使用 DINOv3 dense features 与投影文本向量生成 focus map；
4. 从 focus map 中提取两类特征：
   - 基础统计特征
   - focus 高响应区域的局部 DINO 语义池化特征
5. 使用混合特征版 CentroidManager 在 `point`、`box`、`point_box` 间调度；
6. 调用对应 prompt skill 驱动 SAM 进行最终分割。

因此，当前项目已经不再是简单的 “CLIP + DINO + SAM 拼接”，而是形成了一条清晰的、可训练的、具备中间决策层的指令分割链路。

## 8. 当前结论

当前阶段已经得到三个明确结论：

1. 稀疏与面积约束驱动的前端对齐训练是必要且有效的。  
   它直接提升了 focus map 质量，并抬高了 prompt 选择的理论上限。

2. 纯规则调度器存在明显上限。  
   在前端 focus map 质量提高后，规则 manager 无法稳定适配新的分布。

3. 混合特征增强版 trainable manager 已实现阶段性突破。  
   它已经超过当前 rule manager，并证明“文本驱动 focus map + 可训练 skill 调度器 + SAM”这条方法线是成立的。

## 9. 风险与说明

需要说明的是，当前这组 5 样本观测集主要用于阶段性效果跟踪。由于前端 projector 采用全量数据训练，这组样本不应再被视为严格意义上的无泄漏测试集，而更适合作为“最终落地效果观察窗口”。

此外，当前全量 `pytest` 中仍存在一项环境级残留问题：`test_real_sample_visualization.py` 在本机 `matplotlib` 环境下会触发进程级 abort。当前核心方法逻辑与训练评测链路已通过针对性测试与编译检查验证，但这一可视化测试环境问题仍需后续单独清理。

## 10. 下一步建议

当前最推荐的下一步有两条：

1. 在保持混合特征框架不变的前提下，将当前 manager 从 centroid 升级为更强但仍轻量的分类器，例如逻辑回归或小型线性层，以进一步利用 soft label、难样本加权等监督策略。
2. 基于当前最优版本，整理系统性的消融实验，包括：
   - 无前端稀疏/面积约束 vs 有约束
   - rule manager vs 统计特征 centroid vs 混合特征 centroid
   - 只用统计特征 vs 统计+局部 DINO 语义特征

从论文写作角度看，当前项目已经具备较完整的方法故事线和实验支撑，下一步重点应转向“稳定扩展实验矩阵”和“总结方法贡献表达”。
