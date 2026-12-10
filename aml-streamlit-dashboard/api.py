"""Results API에서 경보와 XAI 설명을 가져와 원장의 거래 상세를 연결합니다."""
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time as dt_time, timedelta, timezone
from urllib.parse import quote

import requests

from ledger import transaction_details
from subgraph import build_subgraph

RESULTS_URL = os.getenv(
    "FRAUDGT_RESULTS_URL", "https://fraudgt-results-api.onrender.com"
).rstrip("/")
PAGE_SIZE = 100
MAX_PAGES = 100
PAGE_WORKERS = 4


def _id(transaction_id: str) -> str:
    if not isinstance(transaction_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", transaction_id):
        raise ValueError("올바르지 않은 거래 ID입니다.")
    return quote(transaction_id, safe="")


def _request(method: str, path: str, *, params=None, body=None, allow_404=False):
    try:
        response = requests.request(
            method, RESULTS_URL + path, params=params, json=body,
            timeout=(10, 75), headers={"Accept": "application/json"},
        )
        if allow_404 and response.status_code == 404:
            return None
        response.raise_for_status()
        result = response.json()
    except requests.RequestException as exc:
        raise RuntimeError(f"{method} {path} 호출 실패: {exc}") from exc
    except ValueError as exc:
        raise RuntimeError(f"{path}에서 올바른 JSON을 받지 못했습니다.") from exc
    if not isinstance(result, dict):
        raise RuntimeError(f"{path}의 JSON 형식이 올바르지 않습니다.")
    return result


def _utc_midnight(day: date) -> str:
    return datetime.combine(day, dt_time.min, tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")


def get_alerts(start_day: date, end_day: date) -> list[dict]:
    """날짜 범위의 페이지를 읽고, 모델이 경보로 판정한 거래만 반환한다."""
    if start_day > end_day:
        raise ValueError("시작일은 종료일보다 늦을 수 없습니다.")

    params = {
        "start": _utc_midnight(start_day),
        "end": _utc_midnight(end_day + timedelta(days=1)),
        "page_size": PAGE_SIZE,
        # 현재 서버는 이 옵션을 무시한다. 서버가 필터를 지원해도 같은 코드를 쓸 수 있다.
        "is_alert": "true",
    }

    def fetch_page(page):
        data = _request("GET", "/api/alerts", params={**params, "page": page})
        batch = data.get("alerts")
        if not isinstance(batch, list):
            raise RuntimeError("Results API의 alerts가 배열이 아닙니다.")
        return batch, data.get("total")

    def flagged(batch):
        return [item for item in batch if isinstance(item, dict) and item.get("is_alert") is True]

    first, total = fetch_page(1)
    alerts = flagged(first)
    limit_error = "조회 가능한 최대 페이지 수를 초과했습니다. 조회 기간을 줄여 주세요."
    if isinstance(total, int) and total >= 0:
        if total > MAX_PAGES * PAGE_SIZE:
            raise RuntimeError(limit_error)
        if len(first) == min(total, PAGE_SIZE):
            page_count = (total + PAGE_SIZE - 1) // PAGE_SIZE
            if page_count <= 1:
                return alerts
            with ThreadPoolExecutor(max_workers=PAGE_WORKERS) as pool:
                for start in range(2, page_count + 1, PAGE_WORKERS):
                    pages = range(start, min(start + PAGE_WORKERS, page_count + 1))
                    for page, (batch, current_total) in zip(pages, pool.map(fetch_page, pages)):
                        expected = min(PAGE_SIZE, total - (page - 1) * PAGE_SIZE)
                        if len(batch) != expected or current_total != total:
                            raise RuntimeError("조회 중 목록 건수 또는 페이지 크기가 변경됐습니다. 다시 조회해 주세요.")
                        alerts.extend(flagged(batch))
            return alerts

    # 전체 건수나 실제 페이지 크기를 확정할 수 없는 서버는 순서대로 읽는다.
    if not first:
        if isinstance(total, int) and total > 0:
            raise RuntimeError("Results API가 전체 건수와 일치하는 페이지를 반환하지 않았습니다.")
        return alerts
    received = len(first)
    for page in range(2, MAX_PAGES + 1):
        batch, total = fetch_page(page)
        alerts.extend(flagged(batch))
        received += len(batch)
        if not batch and isinstance(total, int) and received < total:
            raise RuntimeError("Results API가 전체 건수와 일치하는 페이지를 반환하지 않았습니다.")
        if not batch or (isinstance(total, int) and received >= total):
            return alerts

    raise RuntimeError(limit_error)


def get_transaction(transaction_id: str) -> dict | None:
    """저장된 유형 후보의 상세 조회. 404면 None, 오류는 예외 발생."""
    return _request("GET", f"/api/alerts/{_id(transaction_id)}", allow_404=True)


def get_explanation(transaction_id: str, model_version: str) -> dict:
    """Results API에서 해당 경보 버전의 설명 상태를 조회합니다."""
    return _request(
        "GET", f"/api/alerts/{_id(transaction_id)}/explanation",
        params={"model_version": model_version},
    )


def request_explanation(transaction_id: str, model_version: str) -> dict:
    """아직 설명 결과가 없는 경우에만 작업 요청."""
    return _request(
        "POST", f"/api/alerts/{_id(transaction_id)}/explanation",
        body={"model_version": model_version},
    )


def _wait_for_explanation(transaction_id: str, model_version: str) -> dict:
    """요청 기록이 없으면 작업을 시작하고, 진행 중이면 잠시 상태를 확인합니다."""
    result = get_explanation(transaction_id, model_version)
    if result.get("status") == "not_requested":
        request_explanation(transaction_id, model_version)
        result = get_explanation(transaction_id, model_version)

    for wait_seconds in (1, 2, 3):
        if result.get("status") not in ("not_requested", "pending"):
            break
        time.sleep(wait_seconds)
        result = get_explanation(transaction_id, model_version)

    status = result.get("status")
    if status in ("not_requested", "pending"):
        raise RuntimeError("XAI 설명 작업이 진행 중입니다. 잠시 뒤 다시 조회해 주세요.")
    if status == "failed":
        raise RuntimeError("XAI 설명 작업이 실패했습니다. API 서버 상태를 확인해 주세요.")
    if status != "completed":
        raise RuntimeError(f"알 수 없는 XAI 상태: {status!r}")
    # 최상위 설명 버전은 경보 버전과 일치해야 한다.
    if result.get("transaction_id") != transaction_id or result.get("model_version") != model_version:
        raise RuntimeError("XAI 설명의 거래 ID 또는 모델 버전이 선택한 경보와 일치하지 않습니다.")
    return result


def get_graph(transaction_id: str) -> dict:
    """설명 스냅샷의 거래 ID에 원장의 송금 상세를 연결한다."""
    target = get_transaction(transaction_id)
    if target is None:
        raise RuntimeError("Results API에서 선택 거래의 상세 정보를 조회할 수 없습니다.")
    if target.get("is_alert") is not True:
        raise RuntimeError("XAI는 is_alert=True인 거래에 대해서만 실행합니다.")

    results_version = target.get("model_version")

    if not isinstance(results_version, str) or not results_version:
        raise RuntimeError("Results API에서 모델 버전을 받지 못했습니다.")

    # 통합 경로는 경보 상세의 모델 버전을 사용한다.
    explanation = _wait_for_explanation(transaction_id, results_version)

    snapshot = explanation.get("graph_snapshot")
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("edge_transaction_ids"), list):
        raise RuntimeError("Explanation의 graph_snapshot.edge_transaction_ids를 찾을 수 없습니다.")

    snapshot_ids = [str(value) for value in snapshot["edge_transaction_ids"]]
    by_id = transaction_details(snapshot_ids)
    by_id[transaction_id] = target  # 보고서의 대상 거래는 Results 응답과 일치시킨다.

    graph = build_subgraph(explanation, by_id, transaction_id)
    if not graph["graph"]["edges"]:
        raise RuntimeError("관계도를 그릴 거래 상세 정보를 확보하지 못했습니다.")
    graph["explanation"] = explanation
    return graph
