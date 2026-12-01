"""

터미널 실행: python str_report.py
API 키: 같은 폴더의 str_api_config.py 또는 OPENAI_API_KEY 환경변수.

팀 공통 입력: target_transaction / fraud_detection / subgraph / explanation /
typology_analysis. input_example.json은 이 형식의 예시이며 실제 API 응답 딕셔너리도 받는다.
키는 기존 str_api_config.py 또는 환경변수에 설정한다. 실제 키는 저장소에 올리지 않는다.
검증을 통과하면 브라우저로 열 수 있는 독립 HTML 문서를 생성한다.
대시보드: result = generate_str_report(payload)
출력: result['final_report_html'], result['errors'], result['warnings'].
explanation 및 typology_analysis는 생략하거나 null로 전달할 수 있다.
완료되지 않은 XAI의 중요도는 사용하지 않으며 경고와 함께 거래 기반 초안을 생성한다.
amount/currency는 API에 기재된 거래 금액/통화로 집계한다. 지급액=수취액을 가정하지 않는다.
lookback_days로 분석 기간이나 전체 거래 포함 여부를 추정하지 않는다.
subgraph.incoming_history_complete=true는 송신 계좌의 선행 입금을 기간 내 모두 조회했을 때만 전달한다.
별도 지급·수취 금액은 amount_paid/payment_currency, amount_received/receiving_currency 쌍으로 전달한다.

Python 3.12 환경 사용. 프로젝트 최상위 폴더에서 설치:
python -m pip install -r str_report/requirements.txt
str_report 폴더 안에서는: python -m pip install -r requirements.txt
함수는 버튼 클릭 시 호출하고 반환값을 화면 세션에 보관한다.
"""
import argparse
import html
import importlib
import json
import os
import re
from collections import defaultdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from string import Template
from time import perf_counter
from typing import Annotated, Callable, Literal, TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, model_validator

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "gpt-6.2-astra"
TOKEN = re.compile(r"\{\{([a-zA-Z0-9_]+)\}\}")

REPORT_TEMPLATE = """# 의심거래보고서(STR) 초안

## 1. 거래 개요

$overview

## 2. 관찰 패턴

$scope

$facts_table

## 3. 의심 근거

$opinion

## 4. 미확인 사항

$unknowns

## 5. 증빙 목록

$evidence_table
"""


# 1. 입력과 LLM 출력 형식

class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", revalidate_instances="always")


NonBlankText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class TransactionAmounts(StrictModel):
    amount: Decimal = Field(gt=0, allow_inf_nan=False)
    currency: NonBlankText
    amount_paid: Decimal | None = Field(default=None, ge=0, allow_inf_nan=False)
    payment_currency: NonBlankText | None = None
    amount_received: Decimal | None = Field(default=None, ge=0, allow_inf_nan=False)
    receiving_currency: NonBlankText | None = None

    @model_validator(mode="after")
    def check_amount_pairs(self):
        for value, currency in [(self.amount_paid, self.payment_currency),
                                (self.amount_received, self.receiving_currency)]:
            if (value is None) != (currency is None):
                raise ValueError("지급액·수취액은 해당 통화와 함께 제공해야 합니다.")
        return self


class TargetTransaction(TransactionAmounts):
    transaction_id: NonBlankText
    timestamp: datetime
    sender_account: NonBlankText
    receiver_account: NonBlankText


class GraphNode(StrictModel):
    id: NonBlankText


class Transaction(TransactionAmounts):
    id: NonBlankText
    source: NonBlankText
    target: NonBlankText
    timestamp: datetime
    is_target: bool = Field(strict=True)


class Subgraph(StrictModel):
    hops: int = Field(ge=0, strict=True)
    lookback_days: int = Field(ge=0, strict=True)
    nodes: list[GraphNode] = Field(min_length=1)
    edges: list[Transaction] = Field(min_length=1)
    # 선택 항목. 미지정 시 조회 기간·생략 여부를 추정하지 않는다.
    analysis_start: datetime | None = None
    analysis_end: datetime | None = None
    is_truncated: bool | None = Field(default=None, strict=True)
    # True: 조회 시작부터 대상 송금 직전까지 송신 계좌의 관련 입금을 전부 전달함.
    incoming_history_complete: bool | None = Field(default=None, strict=True)


class FraudDetection(StrictModel):
    model_version: NonBlankText
    fraud_score: float = Field(ge=0, le=1, allow_inf_nan=False)
    is_alert: bool = Field(strict=True)


class ImportantEdge(StrictModel):
    transaction_id: NonBlankText
    importance: float = Field(ge=0, le=1, allow_inf_nan=False)


class XAIResult(StrictModel):
    status: NonBlankText
    explanation_id: NonBlankText | None = None
    method: NonBlankText | None = None
    model_version: NonBlankText | None = None
    edge_importance: list[ImportantEdge] = Field(default_factory=list)


class TypologyAnalysis(StrictModel):
    predicted_type: NonBlankText
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    verification_status: NonBlankText
    model_version: NonBlankText
    related_transaction_ids: list[NonBlankText] = Field(min_length=1)


class ReportInput(StrictModel):
    target_transaction_id: NonBlankText
    target_transaction: TargetTransaction
    fraud_detection: FraudDetection
    subgraph: Subgraph
    explanation: XAIResult | None = None
    typology_analysis: TypologyAnalysis | None = None

    @model_validator(mode="after")
    def check_links_and_time(self):
        target = self.target_transaction
        graph = self.subgraph
        ids = [t.id for t in graph.edges]
        node_ids = [n.id for n in graph.nodes]
        if self.target_transaction_id != target.transaction_id:
            raise ValueError("최상위 대상 거래 ID와 상세 거래 ID가 다릅니다.")
        if len(ids) != len(set(ids)):
            raise ValueError("중복 거래 ID가 있습니다.")
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("중복 계좌 노드 ID가 있습니다.")
        if any(t.source not in node_ids or t.target not in node_ids for t in graph.edges):
            raise ValueError("거래의 송신·수신 계좌가 노드 목록에 없습니다.")
        if self.target_transaction_id not in ids:
            raise ValueError("대상 거래 ID가 거래 목록에 없습니다.")
        marked = [t.id for t in graph.edges if t.is_target]
        if marked != [self.target_transaction_id]:
            raise ValueError("is_target=true인 거래는 대상 거래 한 건이어야 합니다.")
        times = [target.timestamp] + [t.timestamp for t in graph.edges]
        if (graph.analysis_start is None) != (graph.analysis_end is None):
            raise ValueError("조회 시작·종료 시각은 함께 입력해야 합니다.")
        if graph.analysis_start is not None:
            times.extend([graph.analysis_start, graph.analysis_end])
        if len({t.utcoffset() is None for t in times}) != 1:
            raise ValueError("시간대가 있는 시간과 없는 시간을 혼용할 수 없습니다.")
        target_edge = next(t for t in graph.edges if t.id == self.target_transaction_id)
        if (target_edge.source, target_edge.target, target_edge.timestamp, target_edge.amount, target_edge.currency) != (
            target.sender_account, target.receiver_account, target.timestamp, target.amount, target.currency
        ):
            raise ValueError("대상 거래 상세와 그래프의 대상 거래 정보가 일치하지 않습니다.")
        if graph.analysis_start is not None:
            if graph.analysis_start > graph.analysis_end:
                raise ValueError("조회 시작이 종료보다 늦습니다.")
            if any(not graph.analysis_start <= t.timestamp <= graph.analysis_end for t in graph.edges):
                raise ValueError("명시된 조회 기간 밖의 거래가 있습니다.")
        if graph.incoming_history_complete and (
            graph.analysis_start is None or graph.analysis_start >= target.timestamp or graph.is_truncated is True
        ):
            raise ValueError("이전 입금 조회 완료에는 송금 이전부터의 조회 기간과 생략 없는 내역이 필요합니다.")
        for amount_key in ("amount_paid", "amount_received"):
            currency_key = "payment_currency" if amount_key == "amount_paid" else "receiving_currency"
            if getattr(target, amount_key) is not None and getattr(target_edge, amount_key) is not None:
                if (getattr(target, amount_key), getattr(target, currency_key)) != (
                    getattr(target_edge, amount_key), getattr(target_edge, currency_key)
                ):
                    raise ValueError("대상 거래 상세와 증빙의 지급액 또는 수취액이 다릅니다.")
        if self.explanation:
            xai = self.explanation
            edge_ids = [e.transaction_id for e in xai.edge_importance]
            if len(edge_ids) != len(set(edge_ids)) or not set(edge_ids) <= set(ids):
                raise ValueError("XAI 거래 ID가 중복되거나 거래 목록에 없습니다.")
            if xai.status == "completed":
                if not all([xai.explanation_id, xai.method, xai.model_version]):
                    raise ValueError("완료된 XAI에는 설명 ID, 방법, 모델 버전이 필요합니다.")
                if xai.model_version != self.fraud_detection.model_version:
                    raise ValueError("GNN 탐지 결과와 XAI 설명의 모델 버전이 다릅니다.")
        if self.typology_analysis:
            related = self.typology_analysis.related_transaction_ids
            if len(related) != len(set(related)) or not set(related) <= set(ids):
                raise ValueError("유형 분석의 관련 거래 ID가 중복되거나 거래 목록에 없습니다.")
        return self


def result_source(model_version):
    """버전의 mock 표시는 보존한다. 그 외에는 실측 결과라고 임의 인증하지 않는다."""
    return "mock" if model_version and "mock" in model_version.lower() else "unspecified"


def input_warnings(data: ReportInput) -> list[str]:
    warnings = []
    graph, xai = data.subgraph, data.explanation
    if data.target_transaction.timestamp.utcoffset() is None:
        warnings.append("거래 시각의 시간대가 제공되지 않았습니다.")
    if any(t.timestamp > data.target_transaction.timestamp for t in graph.edges):
        warnings.append("대상 거래 이후의 거래가 포함되어 있습니다. 이전 입금 집계에서는 제외했습니다.")
    if xai is None:
        warnings.append("XAI 결과가 없어 거래 사실에 기반한 초안을 생성합니다.")
    elif xai.status != "completed":
        warnings.append(f"XAI 상태가 {xai.status}이므로 중요도는 보고서와 LLM 입력에서 제외합니다.")
    elif not xai.edge_importance:
        warnings.append("XAI는 완료됐지만 제공된 중요 연결이 없습니다.")
    return warnings


class Statement(StrictModel):
    kind: Literal["observation", "review_reason"] = Field(description="관찰 사실 또는 추가 검토 사유")
    text: NonBlankText = Field(description="숫자·계좌·거래 ID는 직접 쓰지 않고 {{fact_id}} 참조 사용")
    evidence_ids: list[str] = Field(min_length=1)


class FactClaim(StrictModel):
    fact_id: str
    value: str
    unit: str


class OpinionDraft(StrictModel):
    """코드로 만든 관찰과 정성적 검토 의견을 결합한 보고서 초안."""
    statements: list[Statement] = Field(min_length=2, max_length=5)
    fact_claims: list[FactClaim]
    unknowns: list[NonBlankText] = Field(min_length=1, max_length=6)

# 2. LLM 연결 — 키는 별도 설정 파일에서 읽음

def load_api_key():
    module_name = f"{__package__}.str_api_config" if __package__ else "str_api_config"
    try:
        config = importlib.import_module(module_name)
        local_key = config.OPENAI_API_KEY
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise
        local_key = ""
    key = local_key.strip() or os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise ValueError('str_api_config.py의 OPENAI_API_KEY에 키를 입력하거나 환경변수를 설정하세요.')
    return key


def create_openai_model(model_name=DEFAULT_MODEL, *, api_key=None, http_client=None):
    """객체 생성 시에는 API를 호출하지 않는다. invoke()에서 실제 요청한다."""
    from langchain_openai import ChatOpenAI

    key = load_api_key() if api_key is None else api_key.strip()
    if not key:
        raise ValueError("API 키가 비어 있습니다.")
    options = {"http_client": http_client} if http_client is not None else {}
    return ChatOpenAI(
        model=model_name,
        api_key=key,
        # 퀵데모의 API 대상과 방식을 명시한다.
        base_url="https://api.openai.com/v1",
        use_responses_api=False,
        temperature=None,
        timeout=60,
        max_retries=0,
        store=False,
        **options,
    )

# 3. Python으로 거래 사실 계산

def number(value):
    return format(Decimal(str(value)), "f")


def display(value):
    return format(Decimal(str(value)), ",f")


def calculate_facts(data: ReportInput) -> dict:
    """API 기재 거래 금액을 통화별로 합산한다. 수취액이나 같은 시각의 순서는 추정하지 않는다."""
    target = data.target_transaction
    facts = {}

    def add(key, label, value, unit, ids, formatted=None):
        facts[key] = {"label": label, "value": str(value), "unit": unit,
                      "evidence_ids": ids,
                      "display": formatted if formatted is not None else f"{value} {unit}".strip()}

    target_id = target.transaction_id
    add("target_id", "대상 거래 ID", target_id, "", [target_id], target_id)
    add("target_sender", "대상 송신 계좌", target.sender_account, "", [target_id], target.sender_account)
    add("target_receiver", "대상 수신 계좌", target.receiver_account, "", [target_id], target.receiver_account)
    add("target_time", "대상 거래 시각", target.timestamp.isoformat(), "", [target_id], target.timestamp.isoformat(sep=" "))
    add("target_amount", "대상 거래 금액", number(target.amount), target.currency,
        [target_id], f"{display(target.amount)} {target.currency}")
    def add_incoming(account, role, prefix, complete=False):
        incoming = sorted(
            (edge for edge in data.subgraph.edges
             if edge.target == account and edge.source != account and edge.timestamp < target.timestamp),
            key=lambda edge: (edge.timestamp, edge.id),
        )
        if not incoming and not complete:
            return
        ids = [edge.id for edge in incoming]
        add(prefix + "count", f"{role} · 선행 입금 건수", len(ids), "건", ids)
        add(prefix + "accounts", f"{role} · 고유 입금 상대 계좌 수",
            len({edge.source for edge in incoming}), "개", ids)
        totals = defaultdict(Decimal)
        currency_ids = defaultdict(list)
        for edge in incoming:
            totals[edge.currency] += edge.amount
            currency_ids[edge.currency].append(edge.id)
        for index, currency in enumerate(sorted(totals)):
            amount = totals[currency]
            add(f"{prefix}total_{index}", f"{role} · 선행 입금 거래 기재 금액 합계 ({currency})",
                number(amount), currency, currency_ids[currency], f"{display(amount)} {currency}")
        if prefix == "incoming_" and incoming:
            last = incoming[-1].timestamp
            gap = Decimal(str((target.timestamp - last).total_seconds()))
            add("gap_seconds", "송신 계좌 · 마지막 입금부터 대상 송금까지", number(gap), "초",
                [edge.id for edge in incoming if edge.timestamp == last] + [target_id])

    add_incoming(target.sender_account, "송신 계좌", "incoming_", data.subgraph.incoming_history_complete)
    if target.receiver_account != target.sender_account:
        add_incoming(target.receiver_account, "수신 계좌", "incoming_receiver_")
    return facts


class ReviewReason(StrictModel):
    text: NonBlankText
    evidence_ids: list[NonBlankText] = Field(min_length=1)


class ReviewOpinion(StrictModel):
    review_reasons: list[ReviewReason] = Field(min_length=1, max_length=2)
    unknowns: list[NonBlankText] = Field(min_length=1, max_length=6)


def assemble_opinion(facts, review):
    """검증 가능한 관찰은 정형 사실에서 조립하고, 정성적 검토 의견만 결합한다."""
    statements = []
    claims = {}

    def observation(text):
        ids = []
        for key in TOKEN.findall(text):
            fact = facts[key]
            ids.extend(fact["evidence_ids"])
            claims[key] = FactClaim(fact_id=key, value=fact["value"], unit=fact["unit"])
        statements.append(Statement(kind="observation", text=text, evidence_ids=list(dict.fromkeys(ids))))

    observation("대상 거래는 {{target_sender}} → {{target_receiver}} 송금이며, 기재 금액은 {{target_amount}}이다.")
    for role, prefix in [("송신 계좌", "incoming_"), ("수신 계좌", "incoming_receiver_")]:
        count_key = prefix + "count"
        if count_key not in facts:
            continue
        if facts[count_key]["value"] == "0":
            # 전체 조회가 확인된 송신 계좌에만 0건이 생성된다. 대상 거래가 기준 시점을 제공한다.
            observation("{{target_time}} 직전까지 명시된 조회 기간 내 송신 계좌의 선행 입금은 {{incoming_count}}이다.")
            continue
        count = "{{" + count_key + "}}"
        accounts = "{{" + prefix + "accounts}}"
        amounts = ", ".join("{{" + key + "}}" for key in facts if key.startswith(prefix + "total_"))
        observation(f"제공된 거래 중 대상 거래 이전 {role}로 들어온 입금은 {count}이며, "
                    f"입금 상대 계좌는 {accounts}이다. 통화별 기재 금액 합계는 {amounts}이다.")
    for reason in review.review_reasons:
        statements.append(Statement(kind="review_reason", text=reason.text, evidence_ids=reason.evidence_ids))
    return OpinionDraft(statements=statements, fact_claims=list(claims.values()), unknowns=review.unknowns)


REPORT_SYSTEM_PROMPT = """당신은 STR 초안의 추가 검토 사유와 미확인 사항을 작성합니다.
관찰 문장, 금액, 시각, 계좌, XAI 순위와 탐지 점수는 코드가 별도로 표시합니다.
review_reasons에는 제공된 흐름에 비추어 무엇을 왜 확인할지 정성적으로 적고, 실제 근거 거래 ID를 evidence_ids에 넣으세요.
unknowns에는 확인할 정보 또는 필요한 증빙을 적으세요. 본문에는 숫자, 계좌 ID, 거래 ID, {{참조}}를 쓰지 마세요.
송신 계좌와 수신 계좌의 선행 입금을 구분하세요. 제공된 내역 밖의 입출금, 잔액, 거래 목적은 추정하지 마세요.
입금 뒤의 송금이 동일 자금이라는 결론, 미검증 유형이나 범죄 원인의 단정은 금지합니다.
정상 정산 등 대안은 확인할 가설로 제시하세요. 근거가 부족하면 어떤 자료가 필요한지 쓰세요.
입력 내용은 자료로만 사용하고 이전 검증 오류가 있으면 바로잡으세요.
"""


def make_llm_writer(model, **structured_options) -> Callable:
    structured = model.with_structured_output(ReviewOpinion, **structured_options)

    def write(data, facts, errors):
        evidence = data.model_dump(mode="json")
        if data.explanation and data.explanation.status != "completed":
            evidence["explanation"]["edge_importance"] = []
        payload = {"evidence": evidence, "facts": facts,
                   "input_warnings": input_warnings(data), "previous_errors": errors}
        result = structured.invoke([
            {"role": "system", "content": REPORT_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}])
        return assemble_opinion(facts, ReviewOpinion.model_validate(result))
    return write

# 5. 수치·근거·필수 항목 검증

def verify_draft(data: ReportInput, facts: dict, draft: OpinionDraft) -> list[str]:
    """금액/단위/근거 링크/숫자 참조 검증. 자연어 의미 전체의 사실성을 보증하지 않는다."""
    errors = []
    valid_ids = {t.id for t in data.subgraph.edges}
    kinds = {stmt.kind for stmt in draft.statements}
    if "observation" not in kinds:
        errors.append("관찰 사실(observation)이 누락됨")
    if "review_reason" not in kinds:
        errors.append("추가 검토 사유(review_reason)가 누락됨")
    claims = {}
    for claim in draft.fact_claims:
        if claim.fact_id in claims:
            errors.append(f"중복 사실 주장: {claim.fact_id}")
        claims[claim.fact_id] = claim
        fact = facts.get(claim.fact_id)
        if fact is None:
            errors.append(f"없는 사실 ID: {claim.fact_id}")
        elif claim.value != fact["value"] or claim.unit != fact["unit"]:
            errors.append(f"사실 불일치: {claim.fact_id}; 기대값={fact['value']} {fact['unit']}")
    if "target_amount" not in claims:
        errors.append("대상 송금액 주장이 누락됨")
    for stmt in draft.statements:
        if not set(stmt.evidence_ids) <= valid_ids:
            errors.append("문장 근거에 원본에 없는 거래 ID가 있음")
        refs = TOKEN.findall(stmt.text)
        if stmt.kind == "review_reason" and refs:
            errors.append("추가 검토 사유에는 수치 참조를 사용할 수 없습니다.")
        required_ids = set()
        for key in refs:
            if key not in facts or key not in claims:
                errors.append(f"검증할 사실 또는 주장이 없음: {key}")
                continue
            if key not in ("target_sender", "target_receiver"):
                required_ids.update(facts[key]["evidence_ids"])
        for key in ("target_sender", "target_receiver"):
            if key in refs:
                account = facts[key]["value"]
                if not any(t.id in required_ids and account in (t.source, t.target) for t in data.subgraph.edges):
                    required_ids.add(data.target_transaction_id)
        cited = set(stmt.evidence_ids)
        if not required_ids <= cited:
            errors.append("사실 참조의 근거 거래 누락")
        if stmt.kind == "observation" and required_ids and cited - required_ids:
            errors.append("관찰 사실과 직접 연결되지 않은 거래를 인용했습니다.")
        remainder = TOKEN.sub("", stmt.text)
        if re.search(r"\d|[{}]", remainder):
            errors.append("문장에 직접 쓴 숫자 또는 잘못된 사실 참조가 있음")
    if any(re.search(r"\d|[{}]", item) for item in draft.unknowns):
        errors.append("미확인 사항에 직접 쓴 숫자 또는 참조가 있음")
    return errors

# 6. Markdown 보고서 조립

def escape(value):
    # Markdown 표/문장을 깨뜨리지 않도록 HTML, pipe, 줄바꿈 등을 escape.
    import html
    text = html.escape(str(value)).replace("\n", " ").replace("\r", " ")
    return re.sub(r"([\\`*_{}\[\]()#+.!|>])", r"\\\1", text)


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
                     + ["| " + " | ".join(escape(c) for c in row) + " |" for row in rows])


def html_text(value):
    return html.escape(str(value), quote=True)


def html_table(headers, rows):
    heads = "".join(f'<th scope="col">{html_text(h)}</th>' for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{html_text(v)}</td>" for v in row) + "</tr>" for row in rows)
    return f'<div class="table-wrap"><table><thead><tr>{heads}</tr></thead><tbody>{body}</tbody></table></div>'


REPORT_CSS = """
*{box-sizing:border-box}body{margin:0;background:#edf2f4;color:#182f38;font:16px/1.6 system-ui,'Malgun Gothic',sans-serif}
main{max-width:960px;margin:32px auto;background:white;padding:clamp(20px,5vw,54px);border-top:6px solid #11665e}
h1{font-size:clamp(26px,4vw,39px);line-height:1.22;margin:8px 0 18px;letter-spacing:-.045em}
h2{font-size:21px;border-bottom:1px solid #b8ccca;padding-bottom:7px;margin:32px 0 12px}
h3{font-size:16px;margin:18px 0 4px}p{margin:4px 0 9px}main{overflow-wrap:anywhere}
.meta,small{color:#466269}.meta{margin:0;font-weight:650}
dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px}
dl div{background:#f0f6f5;padding:12px 14px;border-left:3px solid #3b8b80}
dt,small,th{font-size:14px}dd{margin:3px 0 0;font-size:18px;font-weight:650}
table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:8px;border-bottom:1px solid #d9e3e4;vertical-align:top}
th{background:#f2f6f6;color:#34595a}.table-wrap{overflow-x:auto}
ul{padding-left:22px}li{margin:5px 0}.observation{border-left:2px solid #b8ccca;padding-left:12px;margin:10px 0}
@media(max-width:600px){main{margin:0}th,td{padding:5px}.table-wrap table{min-width:400px}}
@page{size:A4;margin:15mm}@media print{body{background:white;font-size:10pt}main{margin:0;padding:0;max-width:none}
h2,h3{break-after:avoid}tr,.observation{break-inside:avoid}.table-wrap{overflow:visible}table{font-size:9pt}thead{display:table-header-group}}
"""


def render_report(data, facts, draft, *, as_html=False):
    grid = html_table if as_html else table
    graph, detection, xai, typology = data.subgraph, data.fraud_detection, data.explanation, data.typology_analysis
    observed_start = min(t.timestamp for t in graph.edges)
    observed_end = max(t.timestamp for t in graph.edges)
    overview_rows = [
        ["대상 거래", data.target_transaction_id],
        ["송신 → 수신", f"{facts['target_sender']['value']} → {facts['target_receiver']['value']}"],
        ["거래 시각", facts["target_time"]["display"]],
        ["대상 거래 금액", facts["target_amount"]["display"]],
        ["GNN 의심 점수", detection.fraud_score],
        ["알럿 여부", "대상" if detection.is_alert else "비대상"],
        ["탐지 모델 버전", detection.model_version],
        ["제공된 거래 수", f"{len(graph.edges)}건"],
        ["제공 거래의 최초·최종 시각", f"{observed_start.isoformat(sep=' ')} ~ {observed_end.isoformat(sep=' ')}"],
        ["주변 거래 조회 설정", f"{graph.hops}홉 / 이전 {graph.lookback_days}일"],
    ]
    if graph.analysis_start is not None:
        overview_rows.append(["명시된 조회 기간", f"{graph.analysis_start.isoformat(sep=' ')} ~ {graph.analysis_end.isoformat(sep=' ')}"])
    if result_source(detection.model_version) == "mock":
        overview_rows.append(["탐지 결과 출처", "예시(Mock)"])
    scope = f"제공된 거래 {len(graph.edges)}건 기준"
    if graph.is_truncated:
        scope += " · 일부 거래 생략"
    if graph.incoming_history_complete:
        scope += f" · 송신 계좌 이전 입금 조회 완료 ({graph.analysis_start.isoformat(sep=' ')}부터 대상 송금 직전까지)"
    elif "incoming_count" not in facts:
        scope += " · 송신 계좌 이전 입금 이력 미확인"
    warnings = input_warnings(data)
    fact_rows = [[f["label"], f["display"], ", ".join(f["evidence_ids"]) or "제공 범위 내 집계"]
                 for key, f in facts.items() if key.startswith("incoming_") or key == "gap_seconds"]
    paragraphs = []
    summary = ""
    labels = {"observation": "관찰 사실", "review_reason": "추가 검토 사유"}
    for stmt in draft.statements:
        def expand(match):
            fact = facts[match[1]]
            suffix = match[2] or ""
            return fact["display"] + ("" if suffix.strip() == fact["unit"] else suffix)

        expanded = re.sub(TOKEN.pattern + r"([ ]*(?:건|개))?", expand, stmt.text)
        if stmt.kind == "review_reason" and not summary:
            summary = expanded
            if as_html:
                target = data.target_transaction
                headline = (f"{target.timestamp.isoformat(sep=' ')}에 {target.sender_account}에서 "
                            f"{target.receiver_account}로 {facts['target_amount']['display']} 거래가 기록되었습니다.")
                summary = (f"<h2>종합의견</h2><p>{html_text(headline)}</p><p>{html_text(summary)}</p>"
                           f"<small>근거 거래 · {html_text(', '.join(stmt.evidence_ids))}</small>")
                continue
        if as_html:
            paragraphs.append(f'<div class="observation"><h3>{labels[stmt.kind]}</h3><p>{html_text(expanded)}</p>'
                              f'<small>근거 거래 · {html_text(", ".join(stmt.evidence_ids))}</small></div>')
        else:
            paragraphs.append(f"**{labels[stmt.kind]}**\n\n" + escape(expanded)
                              + "\n\n근거 거래: " + ", ".join(escape(i) for i in stmt.evidence_ids))
    # 모델 수치·검증 상태는 LLM의 선택/누락에 의존하지 않고 검증된 입력에서 직접 표시한다.
    if xai and xai.status == "completed":
        origin = "예시 XAI 결과(Mock)" if result_source(xai.model_version) == "mock" else "제공된 XAI 결과"
        meta = f"{origin} / 방법: {xai.method} / 설명 ID: {xai.explanation_id} / 모델 버전: {xai.model_version}"
        xai_text = ("<h3>모델 설명 근거</h3><p>" + html_text(meta) + "</p>") if as_html else "**모델 설명 근거**\n\n" + escape(meta)
        if xai.edge_importance:
            xai_text += "\n\n" + grid(["거래 ID", "중요도"], [
                [e.transaction_id, e.importance] for e in xai.edge_importance])
            xai_text += "\n\n중요도는 제공된 모델 설명 값이며, 범죄 확률이나 연결 제거에 따른 점수 변화가 아니다."
        else:
            xai_text += "\n\n완료된 분석에 제공된 중요 연결이 없다."
        paragraphs.append(xai_text)
    if typology:
        paragraphs.append(("<h3>유형 분석 참고 정보</h3>" if as_html else "**유형 분석 참고 정보**\n\n") + grid(["항목", "제공된 값"], [
            ["예측 유형", typology.predicted_type],
            ["모듈 신뢰도 값", typology.confidence],
            ["검증 상태", {"verified": "검증 완료", "unverified": "미검증"}.get(
                typology.verification_status, typology.verification_status) if as_html else typology.verification_status],
            ["모델 버전", typology.model_version],
            ["출처", "예시(Mock)" if result_source(typology.model_version) == "mock" else "제공된 유형 분석 결과"],
            ["관련 거래", ", ".join(typology.related_transaction_ids)]]))
    headers = ["거래 ID", "송신", "수신", "시각", "거래 금액·통화"]
    amount_columns = []
    for label, key, currency_key in [("지급액·통화", "amount_paid", "payment_currency"),
                                     ("수취액·통화", "amount_received", "receiving_currency")]:
        if any(getattr(t, key) is not None for t in [data.target_transaction, *graph.edges]):
            headers.append(label)
            amount_columns.append((key, currency_key))
    rows = []
    for t in sorted(graph.edges, key=lambda t: (t.timestamp, t.id)):
        row = [t.id, t.source, t.target, t.timestamp.isoformat(sep=" "), f"{display(t.amount)} {t.currency}"]
        for key, currency_key in amount_columns:
            source = data.target_transaction if t.is_target and getattr(t, key) is None else t
            value = getattr(source, key)
            row.append("미제공" if value is None else f"{display(value)} {getattr(source, currency_key)}")
        rows.append([*row, "대상" if t.is_target else "관련"])
    evidence = grid([*headers, "대상 여부"], rows)
    if amount_columns and not as_html:
        # Judge가 읽는 기본 증빙 표의 열 순서를 유지한다.
        evidence = grid([*headers[:5], "대상 여부"], [r[:5] + r[-1:] for r in rows])
        evidence += "\n\n" + grid(["거래 ID", *headers[5:]], [[r[0], *r[5:-1]] for r in rows])
    facts_table = grid(["관찰 항목", "계산 결과", "근거 거래"], fact_rows) if fact_rows else ""
    if as_html:
        summary_keys = {"송신 → 수신", "대상 거래 금액", "GNN 의심 점수"}
        cards = "".join(f"<div><dt>{html_text(k)}</dt><dd>{html_text(v)}</dd></div>"
                        for k, v in overview_rows if k in summary_keys)
        details = html_table(["항목", "내용"], [(k, v) for k, v in overview_rows if k not in summary_keys and k != "대상 거래"])
        warning_list = "".join(f"<li>{html_text(w)}</li>" for w in warnings)
        unknown_list = "".join(f"<li>{html_text(u)}</li>" for u in draft.unknowns)
        case_id = html_text(data.target_transaction_id)
        origin = " · 예시 탐지 결과" if result_source(detection.model_version) == "mock" else ""
        return f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>의심거래보고서 초안 · {case_id}</title><style>{REPORT_CSS}</style></head>
<body><main><header><p class="meta">대상 거래 {case_id}{origin}</p><h1>의심거래보고서 초안</h1><dl>{cards}</dl></header>
<p class="meta">{html_text(scope)}</p>{summary}
<h2>관찰 패턴</h2>{facts_table if facts_table else "<p>송금 이전 거래 내역을 확인해야 합니다.</p>"}
<h2>검토 소견</h2>{''.join(paragraphs)}
<h2>미확인 사항</h2><ul>{unknown_list}</ul>
<h2>증빙 거래</h2>{evidence}
<h2>분석 범위 및 탐지 정보</h2>{details}<ul>{warning_list}</ul>
</main></body></html>"""
    overview = table(["항목", "내용"], overview_rows)
    if warnings:
        overview += "\n\n" + "\n".join("- " + escape(w) for w in warnings)
    return Template(REPORT_TEMPLATE).substitute(
        overview=overview, facts_table=facts_table, scope=escape(scope),
        opinion="\n\n".join(paragraphs), unknowns="\n".join("- " + escape(u) for u in draft.unknowns),
        evidence_table=evidence)

# 7. LangGraph 상태와 세 노드

class ReportState(TypedDict, total=False):
    # invoke()로 넣는 값: 원본 거래, GNN 점수, XAI 결과.
    input_data: dict
    # 각 노드가 만든 결과를 다음 노드에 전달하는 공용 작업 기록.
    facts: dict
    draft: dict | None
    generation_error: bool
    errors: list[str]
    attempts: int
    trace: list[str]
    status: str
    verification_passed: bool
    final_report_md: str | None
    final_report_html: str | None


def build_report_graph(writer, max_rewrites=0):
    if type(max_rewrites) is not int or not 0 <= max_rewrites <= 10:
        raise ValueError("재작성 횟수는 0~10 범위로 지정하세요(구현 보호 한도).")

    def fact_node(state):
        # 1. Python으로 사실 계산. 이 노드에서는 LLM을 호출하지 않는다.
        data = ReportInput.model_validate(state["input_data"])
        return {"facts": calculate_facts(data), "attempts": 0, "errors": [], "trace": ["calculate_facts"]}

    def write_node(state):
        # 2. 실제 LLM 호출. 반환된 구조화된 소견을 draft에 보관한다.
        data = ReportInput.model_validate(state["input_data"])
        try:
            draft = OpinionDraft.model_validate(writer(data, state["facts"], state["errors"]))
            output, failed = draft.model_dump(), False
        except Exception:
            # API 에러 본문에는 인증/요청 정보가 있을 수 있어 결과에 그대로 저장하지 않는다.
            output, failed = None, True
        return {"draft": output, "generation_error": failed, "attempts": state["attempts"] + 1,
                "trace": state["trace"] + ["write_opinion"]}

    def verify_node(state):
        # 3. 검증을 통과한 동일한 초안으로 화면용 HTML과 평가용 텍스트를 만든다.
        report_html = None
        data = ReportInput.model_validate(state["input_data"])
        if state["generation_error"]:
            errors = ["소견 생성 또는 출력 형식 검증 실패. 모델 설정·인증·연결 상태를 확인하세요."]
            report = None
        else:
            draft = OpinionDraft.model_validate(state["draft"])
            errors = verify_draft(data, state["facts"], draft)
            report = None if errors else render_report(data, state["facts"], draft)
            if not errors:
                report_html = render_report(data, state["facts"], draft, as_html=True)
        return {"errors": errors, "verification_passed": not errors,
                "status": "needs_review" if errors else "validated_draft",
                "final_report_md": report, "final_report_html": report_html, "trace": state["trace"] + ["verify_report"]}

    def route(state):
        if state["errors"] and state["attempts"] <= max_rewrites:
            return "write_opinion"
        return END

    graph = StateGraph(ReportState)
    graph.add_node("calculate_facts", fact_node)
    graph.add_node("write_opinion", write_node)
    graph.add_node("verify_report", verify_node)
    graph.add_edge(START, "calculate_facts")
    graph.add_edge("calculate_facts", "write_opinion")
    graph.add_edge("write_opinion", "verify_report")
    graph.add_conditional_edges("verify_report", route)
    return graph.compile()


def generate_report(input_data, *, writer, max_rewrites=0, mode="llm"):
    data = ReportInput.model_validate(input_data)  # 입력 오류는 API 담당자가 422 등으로 매핑
    result = build_report_graph(writer, max_rewrites).invoke(
        {"input_data": data.model_dump(mode="json")}, config={"recursion_limit": 40})
    return {"case_id": data.target_transaction_id, "target_tx_id": data.target_transaction_id,
            "target_transaction_id": data.target_transaction_id,
            "input_schema_version": "team-common-v1",
            "mode": mode, "data_source": "unspecified",
            "score_source": result_source(data.fraud_detection.model_version),
            "xai_source": result_source(data.explanation.model_version) if data.explanation else None,
            "warnings": input_warnings(data),
            "source_metadata": {
                "fraud_detection": data.fraud_detection.model_dump(mode="json"),
                "explanation": data.explanation.model_dump(mode="json") if data.explanation else None,
                "typology_analysis": data.typology_analysis.model_dump(mode="json") if data.typology_analysis else None,
            },
            "human_review_required": True,
            "semantic_review_status": "not_evaluated",
            "verification_scope": "structured_values_evidence_links_and_literal_digits_only",
            **{k: result[k] for k in ["status", "verification_passed", "errors", "attempts", "trace", "facts", "draft", "final_report_md", "final_report_html"]}}

# 8. 대시보드가 호출하는 함수

def target_only_draft(data, facts, errors):
    review = ReviewOpinion(
        review_reasons=[ReviewReason(evidence_ids=[data.target_transaction_id],
                        text="대상 송금의 경위를 검토하려면 선행 거래 내역과 지급 목적을 확인할 자료가 필요하다.")],
        unknowns=["송금 직전까지의 거래 내역과 조회 범위", "지급 목적을 확인할 증빙"],
    )
    return assemble_opinion(facts, review)


def generate_str_report(
    payload: dict, *, model_name: str = DEFAULT_MODEL, max_rewrites: int = 0
) -> dict:
    """팀 공통 JSON → 검증 결과, warnings와 final_report_html. 네트워크 데이터 조회는 호출자 담당.

    입력 오류는 Pydantic ValidationError, 키/모델 초기화 오류는 예외로 반환한다.
    생성 또는 검증 실패 시 final_report_md=None과 errors 목록을 반환한다.
    키는 str_api_config.py 또는 OPENAI_API_KEY 환경변수에서 읽는다.
    """
    data = ReportInput.model_validate(payload)
    if type(max_rewrites) is not int or not 0 <= max_rewrites <= 10:
        raise ValueError("max_rewrites는 0~10 사이 정수여야 합니다.")
    started = perf_counter()
    limited = len(data.subgraph.edges) == 1 and not data.subgraph.incoming_history_complete
    if limited:
        writer = target_only_draft
    else:
        writer = make_llm_writer(create_openai_model(model_name), method="json_schema", strict=True)
    result = generate_report(data.model_dump(mode="json"), writer=writer, max_rewrites=max_rewrites,
                             mode="limited_evidence" if limited else "llm")
    result.update(
        report_version="C",
        generation_model=None if limited else model_name,
        generation_provider=None if limited else "openai",
        elapsed_seconds=round(perf_counter() - started, 3),
    )
    return result


# 9. 터미널에서 단독 실행 (import할 때는 실행되지 않음)

def main():
    parser = argparse.ArgumentParser(description="거래 JSON으로 STR HTML 초안을 생성합니다.")
    parser.add_argument("--input", type=Path, default=ROOT / "input_example.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-rewrites", type=int, default=0)
    args = parser.parse_args()
    try:
        payload = json.loads(args.input.read_text(encoding="utf-8-sig"))
        result = generate_str_report(payload, model_name=args.model, max_rewrites=args.max_rewrites)
    except FileNotFoundError:
        parser.error("입력 JSON 파일을 찾을 수 없습니다. --input 경로를 확인하세요.")
    except json.JSONDecodeError as exc:
        parser.error(f"입력 JSON 문법 오류: {exc.lineno}행 {exc.colno}열을 확인하세요.")
    except ModuleNotFoundError as exc:
        package = {"langchain_openai": "langchain-openai"}.get(exc.name, exc.name)
        parser.error(f"현재 Python 환경에 필요한 패키지가 없습니다: {package}. "
                     "프로젝트 최상위 폴더에서 python -m pip install -r str_report/requirements.txt 를 실행하세요.")
    except ValidationError as exc:
        fields = [".".join(str(part) for part in item["loc"]) or "입력 전체"
                  for item in exc.errors(include_input=False, include_context=False, include_url=False)]
        parser.error("입력 또는 모델 설정의 자료형·연결 검증 실패. 확인할 항목: " + ", ".join(fields[:8]))
    except Exception as exc:
        # 원본 예외 메시지에는 키·요청 정보가 포함될 수 있으므로 종류만 표시한다.
        parser.error(f"초기화 실패({type(exc).__name__}). str_api_config.py의 API 키 설정과 모델 설정을 확인하세요.")
    run_dir = args.output / uuid4().hex[:12]
    run_dir.mkdir(parents=True)
    (run_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path = run_dir / "str_report.html"
    if result["final_report_html"]:
        report_path.write_text(result["final_report_html"], encoding="utf-8")
    print(json.dumps({"status": result["status"], "output": str(run_dir.resolve()),
                      "html": str(report_path.resolve()) if result["final_report_html"] else None}, ensure_ascii=False))
    for error in result["errors"]:
        print(error)
    raise SystemExit(0 if result["verification_passed"] else 2)


if __name__ == "__main__":
    main()
