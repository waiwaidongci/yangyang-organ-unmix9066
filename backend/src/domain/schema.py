MIC_LABELS = {
    "mic_pipe": "管口近场麦",
    "mic_bellows": "风箱侧麦",
    "mic_action": "键机侧麦",
    "mic_room": "室内参考麦",
}
MIC_KEYS = tuple(MIC_LABELS)
CALIBRATION = "calibration"
HOLDOUT = "holdout"
SPLIT_LABELS = {CALIBRATION: "校准段", HOLDOUT: "留样段"}
MIN_CALIBRATION = 48
MIN_HOLDOUT = 24
MIN_RATE = 1_000
MAX_RATE = 192_000
MAX_INDEX = 2**31 - 1
DEFAULT_PROTECTION_LIMIT = 0.02
DEFAULT_GAIN_SLEW_LIMIT = 0.05

FIELDS = {
    "id": "采样记录编号",
    "sample_index": "采样点序号（从零计）",
    "sample_rate_hz": "采样率（Hz）",
    "split": "数据段（calibration 或 holdout）",
    **{key: f"{label}（归一化满量程）" for key, label in MIC_LABELS.items()},
}

SPEC = {
    "columns": list(FIELDS),
    "fields": FIELDS,
    "settings": [
        {"key": "n_components", "label": "保留成分数", "default": 3, "min": 2, "max": 4, "step": 1},
        {"key": "max_iter", "label": "迭代上限", "default": 600, "min": 5, "max": 1000, "step": 1},
    ],
    "modules": {"datasets": "麦阵采样", "runs": "拆分运行", "results": "成分与残差", "reviews": "试听复核", "monitors": "返听稿"},
    "monitor_settings": [
        {"key": "protection_limit", "label": "保护段逐点波形改动上限（满量程）", "default": DEFAULT_PROTECTION_LIMIT, "min": 0.0, "max": 1.0, "step": 0.001},
        {"key": "gain_slew_limit", "label": "同成分相邻点增益差上限（0–1）", "default": DEFAULT_GAIN_SLEW_LIMIT, "min": 0.0, "max": 2.0, "step": 0.001},
    ],
    "monitor_workflow": (
        "建立返听批次后，各分析员把按成分的衰减申请并发提交；同成分衰减相加至多减掉其全部贡献。"
        "先封存整批申请，再生成返听稿：各曲线按各自兑现比例等比缩放，先最大化最低兑现比例，"
        "再抬高其余申请。保护段逐点限制波形改动，整段限制同成分相邻点增益差，整段复核合格才可导出。"
    ),
    "monitor_tables": {
        "monitor_mix": "四麦返听波形（原波形逐点减去已兑现成分贡献）",
        "monitor_gains": "逐点成分衰减增益（0–1，1 表示减掉该成分全部贡献）",
        "request_scaling": "每份申请的兑现比例与申请峰值",
        "monitor_validation": "保护段、相邻增益差、满量程与有限值的整段复核",
    },
    "monitor_limitation": "返听稿只按成分记号的贡献扣减，不改变声源身份判断；成分编号、极性、绝对声压仍需独立证据。",
    "limitation": "FastICA 假设声源近似独立且同步线性混合。成分的编号、极性和增益由算法约定，声源身份需要试听确认。",
    "dataset_name": "LHY-G07-064_台架四麦.csv",
    "recommendation": "先核对迭代状态和留样相关性，再按残差排序复听采样窗口，最后交接成分采样及矩阵。",
}
