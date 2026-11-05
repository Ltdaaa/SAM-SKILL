# Instruction Focus SAM

当前多步工具研究阶段见 [2026-11-05 架构与工具定义](docs/current_multistep_architecture_20261105.md)。
该文档区分完整框架设计、当前工具选择诊断和已知局限，不替代下方历史版本说明。

一个独立、轻量、可测试的实验落地项目，用于实现论文思路：

```text
instruction -> CLIP text embedding -> DINOv3 dense features -> focus map
-> point / box / point_box skill -> manager -> SAM mask
```

第一版目标不是堆复杂模块，而是把每个接口对齐，保证真实模型和 mock 实验可以无缝替换。

## 模块流程

1. `Instruction Encoder`

   `instruction_focus_sam.model_adapters.OpenClipTextEncoder` 使用 `open_clip_torch` 将文本指令编码为归一化向量。

2. `Dense Feature Extractor`

   `instruction_focus_sam.model_adapters.TimmDinoV3DenseFeatureExtractor` 使用 `timm` 加载 DINOv3，输出 `(h, w, c)` dense features。

3. `Focus Alignment`

   `instruction_focus_sam.focus.build_focus_map` 将 DINO dense features 与 CLIP 文本向量做相似度对齐，生成归一化 focus map。

4. `Prompt Skills`

   `instruction_focus_sam.prompt_skills` 从同一张 focus map 生成三种动作：

   - `point`: 高响应区域质心点。
   - `box`: 高响应区域外接框。
   - `point_box`: 点和框组合动作。

5. `Manager`

   `instruction_focus_sam.manager` 根据 focus map 统计特征调度 `point / box / point_box`。当前包含 `RuleBasedManager` 和可监督训练的 `CentroidManager`。

6. `SAM Executor`

   `instruction_focus_sam.model_adapters.SamPredictorExecutor` 封装真实 SAM predictor；`instruction_focus_sam.sam_executor.MockSamExecutor` 用于无权重 smoke test。

## 安装

基础开发只需要：

```powershell
pip install -e .
```

接真实模型时安装可选依赖：

```powershell
pip install -e .[real]
```

真实 SAM 权重仍需按实验环境单独下载，并传入 `segment_anything.SamPredictor`。

## 快速验证

```powershell
pytest -q
python experiments\run_smoke_pipeline.py
python experiments\build_oracle_labels.py
```

## 真实模型接入方式

先准备本机权重清单：

```powershell
Copy-Item configs\local_models.example.json configs\local_models.json
python experiments\check_local_models.py
```

本项目约定真实权重放在仓库根目录的 `models/` 下；该目录已被 `.gitignore` 忽略，不会提交到 git。

若使用本机 `pytorch` conda 环境，可以先跑真实 backend probe：

```powershell
C:\Users\10084\anaconda3\envs\pytorch\python.exe experiments\run_real_backend_probe.py
```

该 probe 会真实加载 DINOv3 和 SAM。CLIP 若未安装 `open_clip_torch`，会在输出中标记为 `missing`。

```python
import numpy as np
from pathlib import Path
from instruction_focus_sam.alignment import LinearTextProjector
from instruction_focus_sam.focus import build_focus_map
from instruction_focus_sam.local_models import LocalModelRegistry
from instruction_focus_sam.manager import RuleBasedManager
from instruction_focus_sam.model_adapters import (
    DinoV3DenseFeatureExtractorConfig,
    SamPredictorConfig,
    TimmDinoV3DenseFeatureExtractor,
    TransformersClipTextEncoder,
    TransformersClipTextEncoderConfig,
    build_sam_predictor_executor,
)
from instruction_focus_sam.pipeline import InstructionFocusSamPipeline

project_root = Path(".")
registry = LocalModelRegistry.load(project_root / "configs" / "local_models.json")
image = np.zeros((512, 512, 3), dtype=np.uint8)
instruction = "the red cup on the table"

clip_root = registry.require("clip_sd_v15").resolve(project_root).parent
text_encoder = TransformersClipTextEncoder(
    TransformersClipTextEncoderConfig(
        model_path=str(clip_root / "text_encoder"),
        tokenizer_path=str(clip_root / "tokenizer"),
    )
)
dino_weight = registry.require("dinov3_vit_small").resolve(project_root)
dino_extractor = TimmDinoV3DenseFeatureExtractor(
    DinoV3DenseFeatureExtractorConfig(pretrained=False, checkpoint_path=str(dino_weight))
)

text_embedding = text_encoder.encode(instruction)
dense_features = dino_extractor.extract(image)
text_embedding = LinearTextProjector(
    input_dim=text_embedding.shape[0],
    output_dim=dense_features.shape[-1],
).project(text_embedding)
focus_map = build_focus_map(dense_features, text_embedding)

sam_weight = registry.require("sam_vit_b").resolve(project_root)
# sam_executor = build_sam_predictor_executor(SamPredictorConfig(checkpoint_path=str(sam_weight)))
# pipeline = InstructionFocusSamPipeline(RuleBasedManager(), sam_executor)
# result = pipeline.run(image, focus_map)
```

## 代码习惯

- 核心模块不直接 import 重依赖，真实模型统一走 lazy adapter。
- mock 路径和真实模型路径共用同一套接口。
- 新行为先写测试，再实现最小代码。
- `main` 保持可运行基线，功能开发走独立分支。
