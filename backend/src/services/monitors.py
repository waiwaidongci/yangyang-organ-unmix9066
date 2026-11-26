"""返听批次：创建、并发提交申请、封存、生成返听稿与导出。

并发口径：单进程部署（uvicorn 单 worker）下用一把进程内写锁串行化“校验—写入”
和“封存—生成”的临界区。提交申请时先在同一临界区内读取批次状态并落库，封存时
也在同一把锁内置状态，因此两份并发申请要么都进入封存集合，要么在封存后收到明确
的 409，不会被静默丢弃；即使两份申请各自单独合格，也一定一起参与缩放。
"""

import json
import threading

from fastapi import HTTPException
from sqlalchemy import select

from src.constants.workflow import Decision, MonitorStatus, Role
from src.domain.monitor import MonitorSettings, build_context, generate, validate_curves
from src.models.monitor import MonitorBatch, MonitorRequest
from src.models.review import Review
from src.models.run import Run
from src.services.catalog import get_dataset
from src.utils.time import utc_stamp

_WRITE_LOCK = threading.Lock()


def _settings_from(batch) -> MonitorSettings:
    return MonitorSettings(
        protection_limit=batch.settings["protection_limit"],
        gain_slew_limit=batch.settings["gain_slew_limit"],
    )


def _request_info(request, position: int) -> dict:
    return {
        "id": request.id,
        "position": position,
        "label": request.label,
        "components": sorted(request.curves),
        "point_count": sum(len(points) for points in request.curves.values()),
        "submitted_at": request.created_at,
    }


def _batch_info(batch, request_count: int) -> dict:
    passed = bool(batch.result and batch.result.get("passed"))
    return {
        "id": batch.id,
        "run_id": batch.run_id,
        "label": batch.label,
        "status": batch.status,
        "created_at": batch.created_at,
        "sealed_at": batch.sealed_at,
        "generated_at": batch.generated_at,
        "settings": batch.settings,
        "request_count": request_count,
        "exportable": batch.status == MonitorStatus.GENERATED and passed,
    }


def _requests(session, batch_id: int) -> list[MonitorRequest]:
    return list(session.scalars(
        select(MonitorRequest).where(MonitorRequest.batch_id == batch_id).order_by(MonitorRequest.id)
    ))


def _get_batch(session, batch_id: int) -> MonitorBatch:
    batch = session.get(MonitorBatch, batch_id)
    if batch is None:
        raise LookupError("找不到返听批次")
    return batch


def _build_context(session, batch):
    run = session.get(Run, batch.run_id)
    if run is None or run.result is None:
        raise HTTPException(409, "拆分运行尚未成功完成，无法生成返听稿")
    rows = get_dataset(session, run.dataset_id).rows
    return build_context(run.result, rows)


def _visible(session, batch) -> bool:
    """读者仅可见整段复核合格、且来源拆分运行已复核通过的返听批次。"""
    if not _batch_info(batch, 0)["exportable"]:
        return False
    review = session.get(Review, batch.run_id)
    return review is not None and review.decision == Decision.APPROVED


def create_batch(session, payload, actor):
    run = session.get(Run, payload.run_id)
    if run is None:
        raise LookupError("找不到拆分运行")
    if run.result is None:
        raise HTTPException(409, "拆分运行尚未成功完成，无法建立返听批次")
    with _WRITE_LOCK:
        batch = MonitorBatch(
            label=payload.label,
            run_id=payload.run_id,
            created_by=actor.id,
            created_at=utc_stamp(),
            status=MonitorStatus.OPEN,
            settings=payload.settings.model_dump(),
        )
        session.add(batch)
        session.commit()
    return _batch_info(batch, 0)


def list_batches(session, actor):
    batches = list(session.scalars(select(MonitorBatch).order_by(MonitorBatch.id.desc()).limit(100)))
    counts = {batch.id: len(_requests(session, batch.id)) for batch in batches}
    if actor.role == Role.VIEWER:
        batches = [batch for batch in batches if _visible(session, batch)]
    return [_batch_info(batch, counts[batch.id]) for batch in batches]


def batch_detail(session, batch_id: int, actor):
    batch = _get_batch(session, batch_id)
    if actor.role == Role.VIEWER and not _visible(session, batch):
        raise LookupError("找不到可查看的返听批次")
    requests = _requests(session, batch_id)
    return {
        **_batch_info(batch, len(requests)),
        "requests": [_request_info(request, position) for position, request in enumerate(requests, 1)],
        "result": batch.result,
        "error": batch.error,
    }


def submit_request(session, batch_id: int, payload, actor):
    with _WRITE_LOCK:
        batch = _get_batch(session, batch_id)
        if batch.status != MonitorStatus.OPEN:
            raise HTTPException(409, "该批申请已封存并生成返听稿，不能再追加申请")
        context = _build_context(session, batch)
        curves = validate_curves(payload.curves, context.components, context.sample_indices)
        request = MonitorRequest(
            batch_id=batch_id,
            label=payload.label,
            curves={component: points for component, points in curves.items()},
            created_by=actor.id,
            created_at=utc_stamp(),
        )
        session.add(request)
        session.commit()
    return _request_info(request, len(_requests(session, batch_id)))


def seal_batch(session, batch_id: int, actor):
    with _WRITE_LOCK:
        batch = _get_batch(session, batch_id)
        if batch.status == MonitorStatus.SEALED:
            return _batch_info(batch, len(_requests(session, batch_id)))
        if batch.status != MonitorStatus.OPEN:
            raise HTTPException(409, "该批次已封存，不能重复封存")
        count = len(_requests(session, batch_id))
        if count == 0:
            raise HTTPException(409, "批次没有申请，无法封存")
        batch.status = MonitorStatus.SEALED
        batch.sealed_at = utc_stamp()
        session.commit()
    return _batch_info(batch, count)


def generate_batch(session, batch_id: int, actor):
    with _WRITE_LOCK:
        batch = _get_batch(session, batch_id)
        if batch.status == MonitorStatus.GENERATED:
            return _batch_info(batch, len(_requests(session, batch_id)))
        if batch.status != MonitorStatus.SEALED:
            raise HTTPException(409, "请先封存整批申请，再生成返听稿")
        requests = _requests(session, batch_id)
        if not requests:
            raise HTTPException(409, "批次没有申请，无法生成返听稿")
        context = _build_context(session, batch)
        payload = [
            {"request_id": request.id, "label": request.label, "curves": request.curves}
            for request in requests
        ]
        try:
            result = generate(context, payload, _settings_from(batch))
            json.dumps(result, ensure_ascii=False, allow_nan=False)
        except ValueError as error:
            batch.status = MonitorStatus.FAILED
            batch.error = str(error)
            session.commit()
            raise HTTPException(422, str(error)) from error
        batch.status = MonitorStatus.GENERATED
        batch.generated_at = utc_stamp()
        batch.error = None
        batch.result = result
        session.commit()
    return _batch_info(batch, len(requests))


def export_table(session, batch_id: int, key: str, actor):
    batch = _get_batch(session, batch_id)
    if actor.role == Role.VIEWER and not _visible(session, batch):
        raise LookupError("找不到可导出的返听批次")
    if batch.status != MonitorStatus.GENERATED or not batch.result:
        raise HTTPException(409, "返听稿尚未生成，无法导出")
    if not batch.result.get("passed"):
        raise HTTPException(409, "整段复核未通过，禁止导出返听稿")
    for table in batch.result["tables"]:
        if table["key"] == key:
            return table
    raise LookupError("找不到返听结果表")
