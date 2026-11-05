# SkillSAM 多步工具执行层

当前总体逻辑、实验范围和限制见 [架构说明](../../docs/current_multistep_architecture_20261105.md)。
本目录为工具执行器的独立快照，不改变旧版 instruction_focus_sam。

## 接口

```python
from skillsam_tools import ToolSession

# rgb_image / predictor / locator 由调用方提供。
session = ToolSession(rgb_image, "car", predictor, locator, query_id="example")
session.execute({"tool": "locate", "arguments": {}})
# 必须从 observe() 读取真实存在的框 ID，不能假定检测成功。
box_id = session.observe()["proposals"][0]["id"]
event = session.execute({"tool": "segment_box", "arguments": {"box_id": box_id}})
session.execute({"tool": "update_masks", "arguments": {"add": [event["result"]["mask_id"]]}})
session.execute({"tool": "stop", "arguments": {}})
mask = session.current_mask()
```

工具定义以 skillsam_tools/schema.py 和 contracts.py 为准。
支持 locate、segment_box、segment_point、segment_box_point、refine、update_masks、stop。
未知字段、非法坐标、不存在的 ID 和相互矛盾的集合更新均拒绝。

## 检查

在本目录运行，合成测试不需要模型或科研数据：

```bash
python -m unittest discover -s tests -v
python -m skillsam_tools schema
```

基础依赖为 numpy、Pillow；真实后端额外需要 PyTorch、transformers、segment_anything 及本地权重。
后端只在调用方显式构造时加载。归档保存图像、不可变掩码、动作轨迹、哈希及终止原因。
策略停止与外部预算截断分别记录，失败调用也计入预算。
本目录不包含 Qwen 策略训练器；合成测试通过不等于自主分割方法有效。
