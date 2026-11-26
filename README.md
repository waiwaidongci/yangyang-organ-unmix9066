# 管风琴麦阵独立声源拆分

小型传统机器学习后端。白化及 FastICA，独立性和残差核查。提供台账校验与导入、参数校验与同步计算、结果复核和 CSV 导出。完整业务口径见 [BUSINESS.md](BUSINESS.md)。

## 本地运行

```sh
docker compose up -d --build --wait
curl -fsS http://127.0.0.1:19342/api/health
curl -fsS http://127.0.0.1:19342/api/spec
```

API 默认监听 `127.0.0.1:19342`。接口文档在 `/api/docs`，机器可读规范在 `/api/openapi.json`。数据保存在 SQLite 具名卷中，`docker compose down` 后仍可使用。服务首次启动会装载模拟业务数据。

| 本地演示账号 | 口令 | 权限 |
|---|---|---|
| `analyst@demo.local` | `Demo-2611!` | 导入数据、运行计算、核对结果 |
| `admin@demo.local` | `Demo-2611!` | 分析员权限及结果复核 |
| `viewer@demo.local` | `Demo-2611!` | 查阅来源、已批准的结果并导出 CSV |

## API 工作流

1. `POST /api/auth/login` 接收带 `email`、`password` 的 JSON。后续业务请求通过 `Authorization: Bearer <access_token>` 鉴权。
2. `GET /api/spec` 查看 CSV 列、参数和结果口径。`GET /api/datasets` 查找演示台账，或用 `POST /api/datasets` 提交带 `name`、`csv` 的 JSON。
3. `POST /api/runs` 提交 `dataset_id`、`label` 和可选的 `settings`。响应包含运行 ID 及最终状态。`GET /api/runs/{id}` 返回业务指标、表格或失败原因。
4. 负责人调用 `POST /api/runs/{id}/review`，提交 `decision`（`approved` 或 `rejected`）和 `note`。批准后可通过 `GET /api/runs/{id}/export/{table_key}` 下载业务表。表名和字段从运行结果取得。

### 返听稿

在已完成的拆分运行上建立返听批次，把按成分的衰减申请并发提交，封存后生成压低指定成分的四麦返听波形，整段复核合格才可导出。

1. `POST /api/monitors` 提交 `run_id`、`label` 和可选的 `settings`（`protection_limit` 保护段逐点改动上限、`gain_slew_limit` 同成分相邻点增益差上限），建立处于 `open` 状态的批次。
2. `POST /api/monitors/{id}/requests` 提交 `label` 和 `curves`：`{"ic_3": [{"sample_index": 160, "attenuation": 0.8}, ...]}`。控制点之间按折线插值，首末点之外保持端点值。多份申请可并发提交。
3. `POST /api/monitors/{id}/seal` 封存整批申请，封存后不再接受新申请。`POST /api/monitors/{id}/generate` 生成返听稿：各曲线按各自兑现比例等比缩放，同成分衰减相加不超过其全部贡献，先最大化最低兑现比例，再抬高其余申请。
4. `GET /api/monitors/{id}` 查看指标、复核表和四张结果表；`GET /api/monitors/{id}/export/{table_key}` 在整段复核合格后可下载 `monitor_mix`、`monitor_gains`、`request_scaling`、`monitor_validation`。来源运行经复核通过后，读者亦可查看并导出。

## 代码与配置

- `backend/src/domain` 实现数据规范、模拟样本、拆分与返听算法。
- `backend/src/services` 与 `backend/src/models` 实现台账、计算、返听批次、用户权限和复核记录。
- `backend/src/routes`、`schemas` 和 `controllers` 提供 FastAPI 接口与输入输出约束。
- `backend/migrations` 和 `backend/scripts` 提供 SQLite 初始化、演示数据装载及返听稿领域检查（`backend/scripts/monitor_checks.py`）。

可在 `.env` 中配置 `BACKEND_PORT`、`SEED_DEMO` 和 `JWT_SECRET`。演示账号、默认签名密钥及模拟台账用于本地验证。启用演示数据也可执行 `docker compose exec -T backend python -m scripts.seed_demo`。
