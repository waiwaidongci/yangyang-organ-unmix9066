"""返听稿领域检查：并发申请合并、等比缩放、保护段与增益差约束、整段复核。

运行：PYTHONPATH=backend python3.11 backend/scripts/monitor_checks.py
"""

import sys

import numpy as np

from src.domain.monitor import (
    MonitorSettings,
    build_context,
    combine_gains,
    contribution_tensor,
    generate,
    request_gain_stack,
    validate_curves,
    waveform_change,
)
from src.domain.project import analyze, demo_rows


def _ramp(start, end, level, count=8):
    return [
        {"sample_index": int(round(start + (end - start) * index / (count - 1))),
         "attenuation": round(level * index / (count - 1), 12)}
        for index in range(count)
    ]


def _request(request_id, label, curves, context):
    return {"request_id": request_id, "label": label,
            "curves": validate_curves(curves, context.components, context.sample_indices)}


def _assert(condition, message):
    if not condition:
        raise AssertionError(message)


def check_math(context):
    """返听波形 = 原波形 − Σ 增益×贡献，且增益落在 [0, 1]。"""
    request = _request(1, "甲", {"ic_3": _ramp(160, 239, 1.0)}, context)
    result = generate(context, [request], MonitorSettings(0.02, 0.05))
    mix = np.asarray([[row[key] for key in ("mic_pipe", "mic_bellows", "mic_action", "mic_room")]
                      for row in result["tables"][0]["rows"]])
    gains = np.asarray([[row[component] for component in context.components]
                        for row in result["tables"][1]["rows"]])
    contributions = contribution_tensor(context.scores, context.mixing)
    expected = context.original + waveform_change(gains, contributions)
    _assert(np.allclose(mix, expected, atol=1e-12), "返听波形与增益公式不一致")
    _assert(gains.min() >= -1e-12 and gains.max() <= 1 + 1e-12, "增益越出 [0, 1]")
    # 曲线末端衰减为 1，留样末点应减掉该成分在该点的全部贡献。
    _assert(abs(gains[-1, 2] - 1.0) < 1e-9, "曲线末端应达到全额增益")
    _assert(np.allclose(mix[-1] - context.original[-1], -contributions[-1, 2, :], atol=1e-9),
            "全额衰减应减掉该成分在该点的全部贡献")


def check_concurrent_sum(context):
    """两份同成分申请相加，至多减掉该成分全部贡献。"""
    a = _request(1, "甲", {"ic_3": _ramp(160, 239, 1.0)}, context)
    b = _request(2, "乙", {"ic_3": _ramp(160, 239, 1.0)}, context)
    result = generate(context, [a, b], MonitorSettings(0.02, 0.05))
    gains = np.asarray([row["ic_3"] for row in result["tables"][1]["rows"]])
    _assert(gains.max() <= 1 + 1e-12, "同成分叠加超过全量贡献")
    stack = request_gain_stack([a, b], context.components, context.sample_indices)
    combined = combine_gains(stack, np.array([0.7, 0.7]))
    _assert(np.allclose(combined, np.minimum(1.0, 1.4 * stack[0])), "同成分衰减相加应封顶到全量贡献")


def check_joint_constraint(context):
    """两份各自合格，合并后仍一起受压；两条曲线各自等比缩放。"""
    tight = MonitorSettings(0.02, 0.05)
    a = _request(1, "甲", {"ic_3": [{"sample_index": 0, "attenuation": 0.35}]}, context)
    b = _request(2, "乙", {"ic_1": [{"sample_index": 0, "attenuation": 0.35}]}, context)
    alone_a = generate(context, [a], tight)["fulfillment"][0]
    alone_b = generate(context, [b], tight)["fulfillment"][0]
    combined = generate(context, [a, b], tight)
    _assert(combined["passed"], "合并后整段复核应通过")
    _assert(combined["fulfillment"][0] < alone_a + 1e-9 and combined["fulfillment"][1] < alone_b + 1e-9,
            "合并应同时压低两份申请的兑现比例")
    _assert(abs(combined["fulfillment"][0] - combined["fulfillment"][1]) <= 1e-6,
            "受同一约束的两份申请应获得相同兑现比例")


def check_minmax_fairness(context):
    """受限申请保持较低比例时，不受限申请仍应全额兑现。"""
    settings = MonitorSettings(0.02, 0.05)
    limited = _request(1, "受限", {"ic_3": [{"sample_index": 0, "attenuation": 0.35}]}, context)
    free = _request(2, "留样", {"ic_2": _ramp(160, 239, 0.5)}, context)
    result = generate(context, [limited, free], settings)
    _assert(result["fulfillment"][0] < 1.0, "全段衰减应受保护段约束")
    _assert(result["fulfillment"][1] >= 1.0 - 1e-9, "仅影响留样的申请应全额兑现")
    _assert(result["metrics"]["最低兑现比例"] == round(result["fulfillment"][0], 6),
            "最低兑现比例应取受限申请")


def check_limits(context):
    """提高约束应改变兑现比例；放宽到足够大时应全额兑现。"""
    request = _request(1, "甲", {"ic_3": _ramp(160, 239, 1.0)}, context)
    loose = generate(context, [request], MonitorSettings(1.0, 2.0))
    strict = generate(context, [request], MonitorSettings(1e-4, 1e-3))
    _assert(loose["fulfillment"][0] >= 1.0 - 1e-9, "宽松上限下应全额兑现")
    _assert(strict["fulfillment"][0] < loose["fulfillment"][0], "收紧上限应降低兑现比例")


def check_rejections(context):
    """越界与未知成分应给出中文错误。"""
    cases = [
        ({"ic_9": _ramp(160, 239, 1.0)}, "未知成分"),
        ({"ic_3": [{"sample_index": 999, "attenuation": 0.5}]}, "越界控制点"),
        ({"ic_3": [{"sample_index": 160, "attenuation": 0.5},
                   {"sample_index": 160, "attenuation": 0.6}]}, "重复控制点"),
    ]
    for curves, label in cases:
        try:
            validate_curves(curves, context.components, context.sample_indices)
        except ValueError:
            continue
        raise AssertionError(f"{label} 未被拒绝")


def check_validation_flags(context):
    """整段复核表应逐项给出限值与实测值。"""
    request = _request(1, "甲", {"ic_3": _ramp(160, 239, 1.0)}, context)
    result = generate(context, [request], MonitorSettings(0.02, 0.05))
    checks = next(table for table in result["tables"] if table["key"] == "monitor_validation")["rows"]
    keys = {row["check"] for row in checks}
    _assert(any("保护段" in key for key in keys), "缺少保护段复核项")
    _assert(any("相邻点增益差" in key for key in keys), "缺少增益差复核项")
    _assert(any("满量程" in key for key in keys), "缺少满量程复核项")
    _assert(all(row["passed"] == "合格" for row in checks) == result["passed"], "复核表与总判定不一致")


def main():
    rows = demo_rows()
    run = analyze(rows, {"n_components": 3, "max_iter": 600})
    context = build_context(run, rows)
    for check in (
        check_math, check_concurrent_sum, check_joint_constraint, check_minmax_fairness,
        check_limits, check_rejections, check_validation_flags,
    ):
        check(context)
        print(f"通过：{check.__name__}")
    print("返听稿领域检查全部通过")


if __name__ == "__main__":
    sys.exit(main())
