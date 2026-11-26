from fastapi import APIRouter
from fastapi.responses import Response

from src.controllers.dependencies import Actor, Db, Writer
from src.schemas.monitor import MonitorBatchCreate, MonitorBatchInfo, MonitorRequestCreate, MonitorRequestInfo
from src.services import monitors
from src.utils.csv_files import write_rows

router = APIRouter(prefix='/monitors')


@router.get('', response_model=list[MonitorBatchInfo])
def list_all(session: Db, actor: Actor):
    return monitors.list_batches(session, actor)


@router.post('', response_model=MonitorBatchInfo, status_code=201)
def create(payload: MonitorBatchCreate, session: Db, actor: Writer):
    return monitors.create_batch(session, payload, actor)


@router.get('/{batch_id}')
def detail(batch_id: int, session: Db, actor: Actor):
    return monitors.batch_detail(session, batch_id, actor)


@router.post('/{batch_id}/requests', response_model=MonitorRequestInfo, status_code=201)
def submit_request(batch_id: int, payload: MonitorRequestCreate, session: Db, actor: Writer):
    return monitors.submit_request(session, batch_id, payload, actor)


@router.post('/{batch_id}/seal', response_model=MonitorBatchInfo)
def seal(batch_id: int, session: Db, actor: Writer):
    return monitors.seal_batch(session, batch_id, actor)


@router.post('/{batch_id}/generate', response_model=MonitorBatchInfo)
def generate(batch_id: int, session: Db, actor: Writer):
    return monitors.generate_batch(session, batch_id, actor)


@router.get('/{batch_id}/export/{key}')
def export(batch_id: int, key: str, session: Db, actor: Actor):
    table = monitors.export_table(session, batch_id, key, actor)
    return Response(
        write_rows(table['columns'], table['rows']),
        media_type='text/csv',
        headers={'Content-Disposition': f'attachment; filename="monitor-{batch_id}-{table["key"]}.csv"'},
    )
