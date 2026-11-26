"""返听稿：按成分衰减申请生成四麦返听波形。

每份申请按成分给出逐点衰减曲线（0–1，表示想减掉该成分贡献的比例），可以只用
少量控制点描述，点与点之间按折线插值，首末控制点之外保持端点值。生成流程：

1. 封存整批申请后，把同一成分、同一采样点的衰减逐点相加；相加结果最多抵到该
   成分在该点的全部贡献（增益封顶为 1）。
2. 每条申请用同一个兑现比例等比缩放它的所有曲线。先找出能让全部申请共同达到
   的最高兑现比例，再依次抬高其余申请，使兑现比例最低的申请尽可能多兑现。
3. 缩放后的逐点增益须满足整段约束：保护段（校准段）每点、每麦的波形改动不超过
   上限；同一成分相邻采样点的增益差不超过上限；返听波形落在满量程内。
4. 生成后对整段重算上述指标，全部合格才允许导出。

改动量按 change = −Σ_k gain_k × contribution_k 计算，contribution 为
ic_k[n] × mix_ic_k[m]，即从原波形逐点减去已兑现的成分贡献。
"""

from dataclasses import dataclass

import numpy as np

from .schema import CALIBRATION, MIC_KEYS, MIC_LABELS

FULL_ATTENUATION = 1.0
EFFICIENCY_GRID = 256
REFINE_STEPS = 48
CONSTRAINT_TOLERANCE = 1e-12


@dataclass(frozen=True)
class MonitorSettings:
    protection_limit: float
    gain_slew_limit: float


@dataclass(frozen=True)
class MonitorContext:
    rows: list[dict]
    components: list[str]
    scores: np.ndarray          # [采样点, 成分]
    mixing: np.ndarray          # [麦通道, 成分]
    sample_indices: np.ndarray
    protected: np.ndarray       # 布尔掩码：保护段（校准段）
    original: np.ndarray        # [采样点, 麦通道]

    @property
    def contributions(self) -> np.ndarray:
        return contribution_tensor(self.scores, self.mixing)


def _point_value(point, key: str):
    if isinstance(point, dict):
        return point[key]
    return getattr(point, key)


def validate_curves(curves: dict, components: list[str], sample_indices: np.ndarray) -> dict[str, list[dict]]:
    """校验并规范化一份申请的曲线，返回按采样点排序的控制点。"""
    if not isinstance(curves, dict) or not curves:
        raise ValueError("申请须至少包含一条成分衰减曲线。")
    unknown = [component for component in curves if component not in components]
    if unknown:
        raise ValueError(f"申请引用了当前运行没有的成分：{'、'.join(sorted(unknown))}。")
    index_set = set(int(index) for index in sample_indices)
    lowest, highest = int(sample_indices.min()), int(sample_indices.max())
    normalized: dict[str, list[dict]] = {}
    for component, points in curves.items():
        if not isinstance(points, (list, tuple)) or not points:
            raise ValueError(f"成分 {component} 的衰减曲线须至少包含一个控制点。")
        seen = set()
        cleaned = []
        for point in points:
            index = int(_point_value(point, "sample_index"))
            attenuation = float(_point_value(point, "attenuation"))
            if not np.isfinite(attenuation) or not 0.0 <= attenuation <= 1.0:
                raise ValueError(f"成分 {component} 在采样点 {index} 的衰减须为 0 到 1 之间的有限数值。")
            if index < lowest or index > highest or index not in index_set:
                raise ValueError(f"成分 {component} 的控制点 {index} 不在本运行的采样点范围内。")
            if index in seen:
                raise ValueError(f"成分 {component} 的控制点 {index} 重复。")
            seen.add(index)
            cleaned.append({"sample_index": index, "attenuation": attenuation})
        cleaned.sort(key=lambda item: item["sample_index"])
        normalized[component] = cleaned
    return normalized


def expand_curve(points: list[dict], sample_indices: np.ndarray) -> np.ndarray:
    """把折线控制点展开为逐点衰减，首末控制点之外按端点值保持。"""
    positions = np.asarray([point["sample_index"] for point in points], dtype=float)
    levels = np.asarray([point["attenuation"] for point in points], dtype=float)
    if positions.size == 1:
        return np.full(sample_indices.shape, levels[0], dtype=float)
    return np.interp(sample_indices.astype(float), positions, levels)


def request_gain_stack(requests: list[dict], components: list[str], sample_indices: np.ndarray) -> np.ndarray:
    """把封存后的申请堆叠为 [申请, 采样点, 成分] 的衰减请求张量。"""
    stack = np.zeros((len(requests), len(sample_indices), len(components)))
    for position, request in enumerate(requests):
        for component, points in request["curves"].items():
            stack[position, :, components.index(component)] = expand_curve(points, sample_indices)
    return stack


def request_is_active(stack: np.ndarray) -> np.ndarray:
    return np.any(stack > 0, axis=(1, 2))


def contribution_tensor(scores: np.ndarray, mixing: np.ndarray) -> np.ndarray:
    """成分 k 在采样点 n、麦 m 上的贡献为 ic_k[n] × mix_ic_k[m]。"""
    return scores[:, :, None] * mixing.T[None, :, :]


def combine_gains(stack: np.ndarray, fulfillment: np.ndarray) -> np.ndarray:
    """同成分衰减逐点相加，最多抵到该成分的全部贡献（增益封顶 1）。"""
    if stack.shape[0] == 0:
        return np.zeros(stack.shape[1:])
    total = np.tensordot(fulfillment, stack, axes=(0, 0))
    return np.minimum(FULL_ATTENUATION, total)


def waveform_change(gains: np.ndarray, contributions: np.ndarray) -> np.ndarray:
    """从原波形逐点减去已兑现贡献，返回改动量（负值表示被压低）。"""
    return -np.einsum("nk,nkm->nm", gains, contributions)


def worst_protected_change(change: np.ndarray, protected: np.ndarray) -> float:
    if not protected.any():
        return 0.0
    return float(np.abs(change[protected]).max())


def worst_gain_step(gains: np.ndarray) -> float:
    if gains.shape[0] < 2:
        return 0.0
    return float(np.abs(np.diff(gains, axis=0)).max())


def worst_amplitude(mix: np.ndarray) -> float:
    return float(np.abs(mix).max())


def is_feasible(gains: np.ndarray, contributions: np.ndarray, original: np.ndarray,
                protected: np.ndarray, settings: MonitorSettings) -> bool:
    if worst_gain_step(gains) > settings.gain_slew_limit + CONSTRAINT_TOLERANCE:
        return False
    change = waveform_change(gains, contributions)
    if worst_protected_change(change, protected) > settings.protection_limit + CONSTRAINT_TOLERANCE:
        return False
    if worst_amplitude(original + change) > 1.0 + CONSTRAINT_TOLERANCE:
        return False
    return True


def _largest_feasible(base: float, upper: float, accepts) -> float:
    """在 [base, upper] 内取满足 accepts 的最大水平。

    先从 upper 向下按网格扫描，再从首个可行格点与其上方格点之间二分收敛。可行性
    对水平不保证单调（保护段不同成分的改动可能互相抵消），先找网格上最高的可行
    点能避免漏掉局部峰值。
    """
    if upper <= base:
        return base
    if accepts(upper):
        return upper
    step = (upper - base) / EFFICIENCY_GRID
    previous = upper
    for index in range(1, EFFICIENCY_GRID + 1):
        level = max(base, upper - index * step)
        if accepts(level):
            low, high = level, previous
            for _ in range(REFINE_STEPS):
                middle = (low + high) / 2
                if accepts(middle):
                    low = middle
                else:
                    high = middle
            return low
        previous = level
    return base


def scale_requests(stack: np.ndarray, contributions: np.ndarray, original: np.ndarray,
                   protected: np.ndarray, settings: MonitorSettings) -> np.ndarray:
    """等比缩放每条曲线：先最大化最低兑现比例，再把其余申请抬到各自的可行上限。

    1. 共同水平：把所有有衰减请求的申请放在同一兑现比例上，取满足整段约束的最高
       水平。这一步直接最大化“最低兑现比例”——只要抬高一档会让任一申请越界，就
       停在边界，因此兑现比例最低的申请已尽量多兑现。
    2. 逐档提升：在共同水平基础上，反复遍历每个申请，凡能在不改动其他申请的前提
       下继续抬高的就抬高，直到一轮遍历不再变化。能抬高说明该方向不受约束，不会
       压低任何其他申请（所以最低兑现比例不下降），只会让排序后的兑现向量更优。

    未请求任何衰减的空曲线不计入最低兑现比例，兑现比例固定为 1。
    """
    count = stack.shape[0]
    fulfillment = np.ones(count)
    active = request_is_active(stack)
    indices = np.flatnonzero(active)
    if indices.size == 0:
        return fulfillment

    def feasible_for(values: np.ndarray) -> bool:
        return is_feasible(combine_gains(stack, values), contributions, original, protected, settings)

    common = _largest_feasible(0.0, 1.0, lambda level: feasible_for(np.where(active, level, 1.0)))
    fulfillment[indices] = common

    # 每一轮把仍有提升空间的申请抬到各自上限，直到一轮没有提升。上限设置轮次上限，
    # 防止非单调可行性下出现极小幅度的循环抬高。
    for _ in range(count + 1):
        raised = False
        for index in indices:
            if fulfillment[index] >= 1.0:
                continue

            def trial(level, index=index):
                candidate = fulfillment.copy()
                candidate[index] = level
                return feasible_for(candidate)

            level = _largest_feasible(fulfillment[index], 1.0, trial)
            if level > fulfillment[index] + CONSTRAINT_TOLERANCE:
                fulfillment[index] = level
                raised = True
        if not raised:
            break
    return fulfillment


def validation_rows(change: np.ndarray, gains: np.ndarray, mix: np.ndarray,
                    protected: np.ndarray, settings: MonitorSettings) -> list[dict]:
    numeric = bool(np.isfinite(mix).all() and np.isfinite(gains).all())
    checks = [
        ("protection", "保护段（校准段）逐点波形改动", settings.protection_limit,
         worst_protected_change(change, protected) if numeric else None),
        ("slew", "整段同成分相邻点增益差", settings.gain_slew_limit,
         worst_gain_step(gains) if numeric else None),
        ("range", "整段四麦满量程幅度", 1.0, worst_amplitude(mix) if numeric else None),
    ]
    rows = []
    for key, label, limit, worst in checks:
        rows.append({
            "key": key,
            "check": label,
            "limit": float(limit),
            "worst": float(worst) if worst is not None else None,
            "passed": bool(numeric and worst is not None and worst <= limit + CONSTRAINT_TOLERANCE),
        })
    rows.append({"key": "finite", "check": "整段数值有限", "limit": None, "worst": None, "passed": numeric})
    return rows


def validation_passed(rows: list[dict]) -> bool:
    return all(row["passed"] for row in rows)


def build_context(run_result: dict, rows: list[dict]) -> MonitorContext:
    """从已完成的拆分结果和台账行重建返听所需上下文。"""
    tables = {table["key"]: table for table in run_result["tables"]}
    tracks = sorted(tables["component_tracks"]["rows"], key=lambda row: row["sample_index"])
    model = tables["reconstruction_model"]["rows"]
    components = sorted(
        {key[4:] for row in model for key in row if key.startswith("mix_")},
        key=lambda name: int(name.split("_")[1]),
    )
    if not components:
        raise ValueError("拆分结果缺少成分混合系数，无法生成返听稿。")
    if len(tracks) != len(rows) or [row["sample_index"] for row in tracks] != [row["sample_index"] for row in rows]:
        raise ValueError("台账采样点与拆分结果不一致，请重新导入后再生成返听稿。")
    by_channel = {row["channel"]: row for row in model}
    mixing = np.asarray([[by_channel[key][f"mix_{component}"] for component in components] for key in MIC_KEYS], dtype=float)
    scores = np.asarray([[row[component] for component in components] for row in tracks], dtype=float)
    sample_indices = np.asarray([row["sample_index"] for row in rows], dtype=np.int64)
    protected = np.asarray([row["split"] == CALIBRATION for row in rows])
    original = np.asarray([[row[key] for key in MIC_KEYS] for row in rows], dtype=float)
    return MonitorContext(rows, components, scores, mixing, sample_indices, protected, original)


def generate(context: MonitorContext, requests: list[dict], settings: MonitorSettings) -> dict:
    """用封存后的申请生成返听稿，并给出整段复核结果。"""
    contributions = context.contributions
    stack = request_gain_stack(requests, context.components, context.sample_indices)
    fulfillment = scale_requests(stack, contributions, context.original, context.protected, settings)
    gains = combine_gains(stack, fulfillment)

    change = waveform_change(gains, contributions)
    mix = context.original + change
    checks = validation_rows(change, gains, mix, context.protected, settings)
    passed = validation_passed(checks)
    active = request_is_active(stack)

    return {
        "passed": passed,
        "fulfillment": [float(value) for value in fulfillment],
        "checks": checks,
        "metrics": _metrics(requests, active, fulfillment, checks, settings),
        "warnings": _warnings(active, stack, fulfillment, gains, checks, settings, passed),
        "summary": _summary(requests, active, fulfillment, checks, passed),
        "tables": _tables(context, requests, stack, fulfillment, gains, mix, checks),
    }


def _active_ratios(active: np.ndarray, fulfillment: np.ndarray) -> list[float]:
    return [float(ratio) for ratio, flag in zip(fulfillment, active) if flag]


def _metrics(requests, active, fulfillment, checks, settings) -> dict:
    protection = next(check["worst"] for check in checks if check["key"] == "protection")
    slew = next(check["worst"] for check in checks if check["key"] == "slew")
    amplitude = next(check["worst"] for check in checks if check["key"] == "range")
    ratios = _active_ratios(active, fulfillment)
    minimum = float(min(ratios)) if ratios else None
    return {
        "申请数": len(requests),
        "有衰减请求的申请数": int(np.count_nonzero(active)),
        "最低兑现比例": round(minimum, 6) if minimum is not None else None,
        "平均兑现比例": round(float(np.mean(ratios)), 6) if ratios else None,
        "保护段逐点改动上限": settings.protection_limit,
        "保护段最大逐点改动": round(protection, 9) if protection is not None else None,
        "相邻点增益差上限": settings.gain_slew_limit,
        "最大相邻点增益差": round(slew, 9) if slew is not None else None,
        "返听稿最大绝对幅度": round(amplitude, 9) if amplitude is not None else None,
        "整段复核合格": all(check["passed"] for check in checks),
    }


def _warnings(active, stack, fulfillment, gains, checks, settings, passed) -> list[str]:
    warnings = []
    if not passed:
        warnings.append("返听稿整段复核未通过，禁止导出，请调整申请或上限后重新封存。")
    ratios = _active_ratios(active, fulfillment)
    if ratios and float(min(ratios)) < 1.0:
        warnings.append(
            f"部分申请未全额兑现，最低兑现比例 {float(min(ratios)):.4f}；各曲线按各自比例等比缩小后保持形状不变。"
        )
    if np.any(gains >= FULL_ATTENUATION - CONSTRAINT_TOLERANCE):
        warnings.append("同成分的多份衰减相加已触及该成分的全部贡献，超出部分不再继续扣减。")
    protection = next(check for check in checks if check["key"] == "protection")
    slew = next(check for check in checks if check["key"] == "slew")
    if protection["limit"] > 0 and protection["worst"] is not None \
            and protection["worst"] >= protection["limit"] - CONSTRAINT_TOLERANCE:
        warnings.append("保护段逐点波形改动已触及上限，兑现比例受其约束。")
    if slew["limit"] > 0 and slew["worst"] is not None \
            and slew["worst"] >= slew["limit"] - CONSTRAINT_TOLERANCE:
        warnings.append("相邻点增益差已触及上限，兑现比例受其约束。")
    return warnings


def _summary(requests, active, fulfillment, checks, passed) -> str:
    protection = next(check["worst"] for check in checks if check["key"] == "protection")
    slew = next(check["worst"] for check in checks if check["key"] == "slew")
    ratios = _active_ratios(active, fulfillment)
    minimum = float(min(ratios)) if ratios else None
    ratio = f"{minimum:.4f}" if minimum is not None else "—"
    protection_text = f"{protection:.6f}" if protection is not None else "—"
    slew_text = f"{slew:.6f}" if slew is not None else "—"
    return (
        f"封存 {len(requests)} 份衰减申请后按等比缩放生成四麦返听稿：最低兑现比例 {ratio}，"
        f"保护段最大逐点改动 {protection_text}，最大相邻点增益差 {slew_text}。"
        "同成分衰减逐点相加且不超过其全部贡献，返听波形由原波形逐点减去已兑现贡献得到。"
        + ("整段复核合格，可导出。" if passed else "整段复核未通过，不可导出。")
    )


def _tables(context, requests, stack, fulfillment, gains, mix, checks) -> list[dict]:
    mix_rows = [
        {
            "id": row["id"],
            "sample_index": row["sample_index"],
            "sample_rate_hz": row["sample_rate_hz"],
            "split": row["split"],
            **{key: float(value) for key, value in zip(MIC_KEYS, sample)},
        }
        for row, sample in zip(context.rows, mix)
    ]
    gain_rows = [
        {"sample_index": int(index), **{component: float(value) for component, value in zip(context.components, sample)}}
        for index, sample in zip(context.sample_indices, gains)
    ]
    scaling_rows = [
        {
            "request_id": request.get("request_id"),
            "label": request["label"],
            "components": "、".join(component for component in context.components if component in request["curves"]),
            "fulfillment": float(ratio),
            "requested_peak": round(float(stack[index].max()), 9) if stack[index].size else 0.0,
        }
        for index, (request, ratio) in enumerate(zip(requests, fulfillment))
    ]
    check_rows = [
        {
            "check": check["check"],
            "limit": check["limit"],
            "worst": check["worst"],
            "passed": "合格" if check["passed"] else "不合格",
        }
        for check in checks
    ]
    return [
        _table("monitor_mix", "四麦返听波形", {
            "id": "采样记录编号",
            "sample_index": "采样点序号（从零计）",
            "sample_rate_hz": "采样率（Hz）",
            "split": "数据段（calibration 或 holdout）",
            **{key: f"{label}（返听幅值，满量程）" for key, label in MIC_LABELS.items()},
        }, mix_rows),
        _table("monitor_gains", "逐点成分衰减增益", {
            "sample_index": "采样点序号（从零计）",
            **{component: f"{component} 实际增益（0–1）" for component in context.components},
        }, gain_rows),
        _table("request_scaling", "申请兑现比例", {
            "request_id": "申请编号",
            "label": "申请名称",
            "components": "涉及成分",
            "fulfillment": "兑现比例（0–1）",
            "requested_peak": "申请峰值衰减（0–1）",
        }, scaling_rows),
        _table("monitor_validation", "整段复核", {
            "check": "复核项",
            "limit": "上限",
            "worst": "整段最大实际值",
            "passed": "是否合格",
        }, check_rows),
    ]


def _table(key: str, title: str, labels: dict[str, str], records: list[dict]) -> dict:
    return {"key": key, "title": title, "columns": list(labels), "labels": labels, "rows": records}
