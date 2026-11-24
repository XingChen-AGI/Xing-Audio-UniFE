"""使用 benchmark 数据接口；将 enhance 中的旁路逻辑替换为自己的模型推理。"""
from scripts.model_data import load_model_input


# 可在此加载一次模型，后续逐条复用。
# model = ...


def enhance(item):
    """返回 16 kHz、单声道、与输入等长的一维 NumPy 波形。"""
    data = load_model_input(item)
    waveform = data['waveform']
    enrollment = data['enrollment']  # TSE 为固定 5 秒波形，其他任务为 None。
    # 在此调用模型，例如：result = model(waveform, enrollment=enrollment)。
    # 若模型返回 Tensor，返回前使用 result.detach().float().cpu().numpy()。
    return waveform  # 当前为旁路示例，接入时替换为真实推理结果。
