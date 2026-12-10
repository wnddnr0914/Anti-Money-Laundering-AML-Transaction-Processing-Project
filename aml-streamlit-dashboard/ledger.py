"""읽기 전용 거래 원장. SAML_DB_PATH를 지정하면 전체 원본으로 전환한다."""
import os
import sqlite3
from contextlib import closing, contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path


def database_path():
    default = Path(__file__).parent / "data" / "saml_0708.sqlite3"
    return Path(os.environ.get("SAML_DB_PATH") or default).resolve()


@contextmanager
def connect():
    try:
        with closing(sqlite3.connect(database_path().as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            yield db
    except sqlite3.Error as exc:
        raise RuntimeError(f"거래 DB를 읽지 못했습니다: {database_path().name} ({exc})") from exc


def account_count(db, where="", params=()):
    # 송신과 수신 양쪽에 등장하는 계좌도 UNION으로 한 번만 센다.
    sql = f"""
        SELECT COUNT(*) FROM (
            SELECT sender_account FROM transactions {where}
            UNION
            SELECT receiver_account FROM transactions {where}
        )
    """
    return db.execute(sql, (*params, *params)).fetchone()[0]


def overview():
    with connect() as db:
        first, last = db.execute("SELECT MIN(timestamp), MAX(timestamp) FROM transactions").fetchone()
        if not first:
            raise ValueError("거래 DB가 비어 있습니다.")
        return date.fromisoformat(first[:10]), date.fromisoformat(last[:10]), account_count(db)


def period_stats(start, end):
    # 종료일 전체를 포함하기 위해 다음 날 0시를 상한으로 쓴다.
    bounds = (start.isoformat(), (end + timedelta(days=1)).isoformat())
    where = "WHERE timestamp >= ? AND timestamp < ?"
    with connect() as db:
        daily = dict(db.execute(f"""
            SELECT substr(timestamp, 1, 10), COUNT(*) FROM transactions
            {where} GROUP BY 1 ORDER BY 1
        """, bounds))
        return daily, account_count(db, where, bounds)


def transaction_details(ids):
    ids = list(dict.fromkeys(ids))
    details = {}
    with connect() as db:
        for offset in range(0, len(ids), 500):
            batch = ids[offset:offset + 500]
            marks = ",".join("?" for _ in batch)
            rows = db.execute(f"""
                SELECT transaction_id, sender_account, receiver_account,
                       amount, payment_currency AS currency, timestamp
                FROM transactions WHERE transaction_id IN ({marks})
            """, batch)
            for row in rows:
                item = dict(row)
                # SAML 원본의 시간대 없는 시각은 Results API와 동일하게 UTC로 해석한다.
                stamp = datetime.fromisoformat(item["timestamp"])
                if stamp.tzinfo is None:
                    stamp = stamp.replace(tzinfo=timezone.utc)
                item["timestamp"] = stamp.astimezone(timezone.utc).isoformat()
                details[item["transaction_id"]] = item
    return details

