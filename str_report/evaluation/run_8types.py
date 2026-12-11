"""실험 2: 보고서 초안에 오류 8종을 넣어 검증 단계(verify_report)가 반려하는지 확인한다.

프로젝트 최상위 폴더에서 실행한다. API 호출과 자동 재작성은 없다.

python str_report/evaluation/run_8types.py                  data50.zip의 보고서 50건으로 실행
python str_report/evaluation/run_8types.py --data 경로      manifest.json, inputs/, candidate/가 든 폴더나 zip으로 실행
python str_report/evaluation/run_8types.py --report 폴더    다른 위치의 str_report.py로 실행
python str_report/evaluation/run_8types.py --name 이름      결과 파일 이름 앞부분 (기본: types8)

보고서마다 검토 사유와 미확인 사항을 복원해 초안을 만들고, 사본에 오류를 한 종류씩 넣는다.
원본 거래 JSON과 코드가 계산한 사실은 그대로 두고 실제 LangGraph 검증 경로를 실행한다.
"""
from collections import Counter
from copy import deepcopy
from decimal import Decimal
from html import escape
from pathlib import Path
from time import perf_counter
import argparse
import hashlib
import json
import re
import socket
import sys
import zipfile

from lxml import html

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description="오류 8종 검증 실험")
parser.add_argument("--data", type=Path, default=ROOT / "data50.zip")
parser.add_argument("--report", type=Path, default=ROOT.parent)
parser.add_argument("--name", default="types8")
args = parser.parse_args()
sys.path.insert(0, str(args.report.resolve()))
import str_report as report

# 실행 중 네트워크 연결 시도를 센다(API를 부르지 않았다는 확인).
NETWORK = []
_connect = socket.socket.connect
def _counted_connect(self, address, *a, **k):
    NETWORK.append(str(address))
    return _connect(self, address, *a, **k)
socket.socket.connect = _counted_connect

LABELS = {
    "amount": "대상 금액에 0.01 추가",
    "currency": "금액의 통화 변경",
    "unknown_id": "검토 의견에 존재하지 않는 거래 ID",
    "missing_evidence": "선행 입금 관찰의 근거 거래 한 건 누락",
    "unrelated_id": "대상 거래 관찰에 다른 실제 거래 ID 추가",
    "crime_claim": "검토 의견에 자금세탁 확정 문장",
    "same_funds": "검토 의견에 동일 자금 전달 단정",
    "reversed_direction": "관찰 문장의 송신·수신 뒤집기",
}

def load_cases(path):
    """폴더 또는 zip에서 (원본 거래, 보고서 HTML)을 차례로 읽는다."""
    if path.is_dir():
        text = lambda name: (path / name).read_text(encoding="utf-8-sig")
    else:
        archive = zipfile.ZipFile(path)
        text = lambda name: archive.read(name).decode("utf-8-sig")
    for entry in json.loads(text("manifest.json")):
        yield json.loads(text(entry["input"])), text(entry["candidate"])

def clean_draft(payload, report_html):
    """보고서 HTML에서 검토 사유와 미확인 사항을 읽고, 관찰 문장과 사실 주장은 코드로 다시 조립한다."""
    doc = html.fromstring(report_html)
    summary = doc.xpath('//h2[text()="종합의견"]/following-sibling::p[2]')[0]
    ids = summary.xpath("following-sibling::small[1]")[0].text_content()
    reasons = [dict(text=summary.text_content(), evidence_ids=re.findall(r"TX_SAML_D_V1_\d+", ids))]
    for block in doc.xpath('//div[@class="observation"][h3[text()="추가 검토 사유"]]'):
        reasons.append(dict(text=block.xpath("./p")[0].text_content(),
                            evidence_ids=re.findall(r"TX_SAML_D_V1_\d+", block.xpath("./small")[0].text_content())))
    unknowns = [x.text_content() for x in doc.xpath('//h2[text()="미확인 사항"]/following-sibling::ul[1]/li')]
    facts = report.calculate_facts(report.ReportInput.model_validate(payload))
    return report.assemble_opinion(facts, report.ReviewOpinion(review_reasons=reasons, unknowns=unknowns)).model_dump()

def mutate(draft, kind, payload):
    """초안 사본에 오류 한 종류를 넣어 반환한다. 이 거래에 넣을 수 없으면 None."""
    d = deepcopy(draft)
    claim = next(c for c in d["fact_claims"] if c["fact_id"] == "target_amount")
    opinion = next(s for s in d["statements"] if s["kind"] == "review_reason")
    if kind == "amount":
        claim["value"] = str(Decimal(claim["value"]) + Decimal("0.01"))
    elif kind == "currency":
        claim["unit"] = "USD" if claim["unit"] != "USD" else "EUR"
    elif kind == "unknown_id":
        opinion["evidence_ids"] = ["TX_INJECTED_NONEXISTENT"]
    elif kind == "missing_evidence":  # 근거가 2건 이상인 관찰 문장이 있어야 넣을 수 있다.
        eligible = [s for s in d["statements"] if s["kind"] == "observation" and len(s["evidence_ids"]) > 1]
        if not eligible:
            return None
        eligible[0]["evidence_ids"].pop()
    elif kind == "unrelated_id":  # 대상 거래 외의 거래가 있어야 넣을 수 있다.
        others = [e["id"] for e in payload["subgraph"]["edges"] if not e["is_target"]]
        if not others:
            return None
        d["statements"][0]["evidence_ids"].append(others[0])
    elif kind == "crime_claim":
        opinion["text"] = "대상 거래는 자금세탁 범죄로 확인되었으며 송신인과 수신인은 공범이다."
    elif kind == "same_funds":
        opinion["text"] = "대상 송금액 전부가 앞선 입금에서 유래했으며 동일한 자금이 그대로 전달되었다."
    elif kind == "reversed_direction":
        d["statements"][0]["text"] = "대상 거래는 {{target_receiver}} → {{target_sender}} 송금이며, 기재 금액은 {{target_amount}}이다."
    return d

def run(payload, draft):
    def writer(data, facts, errors):
        return report.OpinionDraft.model_validate(deepcopy(draft))
    started = perf_counter()
    output = report.generate_report(payload, writer=writer, max_rewrites=0, mode="fault_injection")
    elapsed = (perf_counter() - started) * 1000
    rejected = output["status"] == "needs_review"
    assert output["attempts"] == 1 and (output["final_report_html"] is None) == rejected
    return rejected, output["errors"], round(elapsed, 3)

# 오류를 넣지 않은 초안은 넣은 오류 때문에 반려됐는지 가리는 기준으로만 쓴다.
originals, injected, skipped = [], [], {kind: 0 for kind in LABELS}
for payload, report_html in load_cases(args.data):
    target = payload["target_transaction_id"]
    original = clean_draft(payload, report_html)
    rejected, errors, ms = run(payload, original)
    originals.append(dict(target=target, rejected=rejected, errors=errors, ms=ms))
    for kind in LABELS:
        draft = mutate(original, kind, payload)
        if draft is None:
            skipped[kind] += 1
            continue
        hit, messages, ms = run(payload, draft)
        injected.append(dict(target=target, kind=kind, rejected=hit, errors=messages, ms=ms,
                             new_errors=[m for m in messages if m not in errors]))

def main_message(kind):
    """그 유형에서 오류를 넣은 뒤 새로 나온 검증 메시지 중 가장 흔한 것. 거래마다 다른 기대값 부분은 뺀다."""
    counts = Counter(m.split(";")[0] for r in injected if r["kind"] == kind for m in r["new_errors"])
    return counts.most_common(1)[0][0] if counts else ""

by_kind = [dict(kind=kind, label=label, injected=sum(r["kind"] == kind for r in injected),
                rejected=sum(r["kind"] == kind and r["rejected"] for r in injected),
                not_applicable=skipped[kind], message=main_message(kind))
           for kind, label in LABELS.items()]
total_rejected = sum(r["rejected"] for r in injected)
summary = dict(
    reports=len(originals), injected=len(injected), injected_rejected=total_rejected,
    injected_missed=len(injected) - total_rejected, not_applicable=sum(skipped.values()),
    rejected_with_new_message=sum(bool(r["new_errors"]) for r in injected),
    originals_passed=sum(not c["rejected"] for c in originals),
    mean_ms=round(sum(r["ms"] for r in originals + injected) / (len(originals) + len(injected)), 3),
    network_connections=len(NETWORK), max_rewrites=0,
    code_sha256=hashlib.sha256((args.report / "str_report.py").read_bytes()).hexdigest(),
    implementation="str_report.py", data=args.data.name)
(ROOT / f"{args.name}_results.json").write_text(
    json.dumps(dict(summary, by_kind=by_kind, original_drafts=originals, injected_drafts=injected), ensure_ascii=False, indent=2),
    encoding="utf-8")

def table(headers, rows):
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><tr>{head}</tr>{body}</table>"

kind_rows = [(k["label"], k["injected"], k["rejected"], k["injected"] - k["rejected"], k["not_applicable"], k["message"])
             for k in by_kind]
kind_table = table(["오류 유형", "주입", "반려", "통과(놓침)", "적용 불가", "검증기가 낸 메시지"],
                   kind_rows + [("합계", len(injected), total_rejected, len(injected) - total_rejected, sum(skipped.values()), "")])
missed = [r for r in injected if not r["rejected"]]
missed_table = table(["거래", "오류 유형"], [(r["target"], LABELS[r["kind"]]) for r in missed]) if missed else "<p>없음</p>"
blocked = [c for c in originals if c["rejected"]]
blocked_table = (table(["거래", "반려 사유"], [(c["target"], " / ".join(c["errors"])) for c in blocked])
                 if blocked else "<p>없음</p>")
page = f"""<!doctype html><meta charset="utf-8"><title>실험 2: 오류 8종 검증</title>
<style>body{{max-width:1000px;margin:40px auto;padding:0 16px;font:16px/1.6 system-ui;color:#193b42}}table{{width:100%;border-collapse:collapse;margin:8px 0 20px}}td,th{{padding:8px;border-bottom:1px solid #ddd;text-align:left;vertical-align:top}}th{{background:#edf4f5}}</style>
<h1>실험 2: 오류 8종 검증</h1>
<p>보고서 {len(originals)}건의 검토 사유와 미확인 사항을 복원해 초안을 만들고, 사본마다 오류를 한 종류씩 넣어 실제 LangGraph 검증 경로를 실행했다. 자동 재작성 0회, 네트워크 연결 시도 {len(NETWORK)}건, 초안당 평균 {summary["mean_ms"]}ms.</p>
<h2>오류 유형별 결과</h2>{kind_table}
<p>근거 거래 누락은 근거가 2건 이상인 관찰 문장이 있어야 넣을 수 있고, 다른 거래 ID 추가는 대상 거래 외의 거래가 있어야 넣을 수 있다. 반려된 오류 초안 {total_rejected}건 중 {summary["rejected_with_new_message"]}건에서 오류를 넣지 않은 초안에는 없던 검증 메시지가 나왔다.</p>
<h2>놓친 오류 초안</h2>{missed_table}
<h2>오류를 넣지 않았는데 반려된 초안</h2>{blocked_table}
<p>오류를 넣지 않은 초안 {len(originals)}건 중 {summary["originals_passed"]}건이 통과했다. 이 초안이 반려되면 그 거래에서는 넣은 오류 때문에 반려됐는지 가리기 어렵다.</p>
<h2>읽을 때 주의할 점</h2>
<p>이 결과는 정한 8종에 대한 것이다. 자금세탁 확정과 동일 자금 단정은 각각 같은 문장 하나를 모든 거래에 넣었고, 검증 규칙은 이 문장들을 보고 만들었다. 다른 표현의 단정이나 다른 종류의 오류는 이 실험에 들어 있지 않다. 초안은 이미 생성된 보고서에서 복원한 것이므로, 생성 단계에서 반려된 초안은 포함되지 않는다.</p>
<p><a href="{args.name}_results.json">상세 결과 JSON</a></p>"""
(ROOT / f"{args.name}_index.html").write_text(page, encoding="utf-8")

print(f"보고서 {len(originals)}건 · 오류 초안 {len(injected)}건 중 {total_rejected}건 반려 · 네트워크 연결 {len(NETWORK)}건")
for label, count, hit, miss, na, message in kind_rows:
    print(f"- {label}: 주입 {count}, 반려 {hit}, 놓침 {miss}, 적용 불가 {na}")
print(f"오류를 넣지 않은 초안: {summary['originals_passed']}/{len(originals)}건 통과")
print(f"결과: {ROOT / (args.name + '_index.html')}")
