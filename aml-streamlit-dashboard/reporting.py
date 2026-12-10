"""[3/4] Graph API -> STR 입력 변환 -> 보고서 작성 -> PDF 출력.

OpenAI 키가 있으면 C 담당자의 LangGraph 모듈을 사용합니다.
키가 없으면 계산 가능한 거래 사실만 담은 '비LLM 데모 초안'을 생성합니다.
"""
import os
from io import BytesIO
from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def report_explanation(alert: dict, graph_response: dict) -> dict | None:
    """Results API의 설명 응답에서 보고서용 메타데이터와 거래별 중요도를 가져온다."""
    raw = graph_response.get("explanation")
    if raw is None:
        return None
    if raw["transaction_id"] != alert["transaction_id"]:
        raise ValueError("XAI 설명의 대상 거래가 보고서의 대상 거래와 다릅니다.")
    if raw["status"] != "completed":
        return {"status": raw["status"]}

    model_version = alert["model_version"]
    xai_version = raw["model_version"]
    if not xai_version or xai_version != model_version:
        raise ValueError("XAI 설명과 탐지 결과의 모델 버전이 일치하지 않습니다.")

    # 원장에 없어 그래프에서 빠진 거래는 중요도 표에서도 제외한다.
    missing_ids = set(graph_response.get("missing_transaction_ids", []))
    return {
        "status": raw["status"],
        "explanation_id": raw["explanation_id"],
        "method": raw["method"],
        "model_version": model_version,
        "edge_importance": [
            {"transaction_id": item["transaction_id"], "importance": item["importance"]}
            for item in raw["edge_importance"]
            if item["transaction_id"] not in missing_ids
        ],
    }


def make_payload(alert: dict, graph_response: dict) -> dict:
    graph = graph_response["graph"]
    snapshot = graph_response.get("graph_snapshot", {})
    target_id = str(alert["transaction_id"])

    # 실제 그래프 조회 설정 확인
    hops = graph.get("hops", snapshot.get("hops"))
    lookback_days = graph.get(
        "lookback_days", snapshot.get("lookback_days")
    )

    if hops is None or lookback_days is None:
        raise ValueError("그래프의 실제 조회 설정이 필요합니다.")

    # 관련 거래 변환
    edges = []

    for edge in graph["edges"]:
        edges.append({
            "id": str(edge["id"]),
            "source": str(edge["source"]),
            "target": str(edge["target"]),
            "amount": edge["amount"],
            "currency": str(edge["currency"]),
            "timestamp": edge["timestamp"],
            "is_target": str(edge["id"]) == target_id,
        })

    if not any(e["id"] == target_id for e in edges):
        raise ValueError("대상 거래가 선택 그래프에 없습니다.")

    return {
        "target_transaction_id": target_id,

        "target_transaction": {
            "transaction_id": target_id,
            "timestamp": alert["timestamp"],
            "sender_account": str(alert["sender_account"]),
            "receiver_account": str(alert["receiver_account"]),
            "amount": alert["amount"],
            "currency": str(alert["currency"]),
        },

        "fraud_detection": {
            "model_version": alert["model_version"],
            "fraud_score": float(alert["fraud_score"]),
            "is_alert": alert["is_alert"],
        },

        "subgraph": {
            "hops": hops,
            "lookback_days": lookback_days,
            "nodes": [
                {"id": str(node["id"])}
                for node in graph["nodes"]
            ],
            "edges": edges,
            "is_truncated": (
                True if graph_response.get("missing_transaction_ids")
                else None
            ),
        },

        "explanation": report_explanation(alert, graph_response),
        "typology_analysis": None,
    }



def report_ready() -> bool:
    """C 조원의 LangGraph 실행을 위한 API 키 설정 확인."""
    return bool(
        os.getenv("OPENAI_API_KEY", "").strip()
        or Path(__file__).with_name("str_api_config.py").is_file()
    )


def create_report_formats(alert: dict, graph_response: dict) -> tuple[str, str]:
    """같은 검증 결과에서 Markdown 편집본과 독립 HTML 문서를 함께 가져온다."""

    if not report_ready():
        raise RuntimeError(
            "OPENAI_API_KEY가 설정되지 않았습니다."
        )

    # 1. Mock API 데이터를 보고서 입력 형식으로 변환
    payload = make_payload(alert, graph_response)

    # 2. C 조원의 LangGraph 함수 불러오기
    from str_report import generate_str_report

    # 3. 실제 AI 보고서 생성
    result = generate_str_report(payload, max_rewrites=2)

    # 4. 보고서 검증 결과 확인
    if (
        result.get("status") != "validated_draft"
        or result.get("verification_passed") is not True
    ):
        errors = result.get("errors", [])
        raise RuntimeError(
            f"보고서 검증 실패: {errors}"
        )

    # 5. 생성된 Markdown 보고서 반환
    report_md = result.get("final_report_md")

    if not isinstance(report_md, str) or not report_md.strip():
        raise RuntimeError("보고서 내용이 비어 있습니다.")

    report_html = result.get("final_report_html")
    if not isinstance(report_html, str) or not report_html.strip():
        raise RuntimeError("HTML 보고서가 생성되지 않았습니다.")
    return report_md, report_html


def create_report(alert: dict, graph_response: dict) -> str:
    """Markdown만 사용하는 기존 호출자용."""
    return create_report_formats(alert, graph_response)[0]


def to_pdf(markdown_text: str) -> bytes:
    """편집된 Markdown을 한글을 지원하는 A4 PDF로 내보냅니다."""
    pdfmetrics.registerFont(UnicodeCIDFont("HYGothic-Medium"))
    font = "HYGothic-Medium"
    basic = ParagraphStyle("body", fontName=font, fontSize=9, leading=15, wordWrap="CJK", alignment=TA_LEFT, spaceAfter=5)
    heading = ParagraphStyle("heading", parent=basic, fontSize=13, leading=20, spaceBefore=13, spaceAfter=8)
    title = ParagraphStyle("title", parent=heading, fontSize=18, leading=25)
    small = ParagraphStyle("small", parent=basic, fontSize=7, leading=11)
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18*mm, rightMargin=18*mm,
                            topMargin=18*mm, bottomMargin=18*mm,
                            title="STR 거래 분석 보고서")
    blocks = []
    table_rows = []

    def write_table():
        if not table_rows:
            return
        # Markdown의 | --- | 구분선은 출력에서 제거합니다.
        rows = [r for r in table_rows if not all(set(cell) <= set(":- ") for cell in r)]
        if rows:
            width = (A4[0] - 36*mm) / max(len(r) for r in rows)
            cells = [[Paragraph(escape(cell).replace("\\|", "|"), small) for cell in row] for row in rows]
            tbl = Table(cells, colWidths=[width]*max(len(r) for r in rows), repeatRows=1, hAlign="LEFT")
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0,0),(-1,0), colors.HexColor("#EDF2F8")),
                ("GRID", (0,0),(-1,-1), 0.35, colors.HexColor("#D5DFEB")),
                ("VALIGN",(0,0),(-1,-1),"TOP"),
                ("LEFTPADDING",(0,0),(-1,-1),5),
                ("RIGHTPADDING",(0,0),(-1,-1),5),
                ("TOPPADDING",(0,0),(-1,-1),5),
                ("BOTTOMPADDING",(0,0),(-1,-1),5),
            ]))
            blocks.append(tbl)
            blocks.append(Spacer(1, 6))
        table_rows.clear()

    for raw in markdown_text.splitlines():
        line = raw.strip()
        if line.startswith("|") and line.endswith("|"):
            table_rows.append([cell.strip() for cell in line.strip("|").split("|")])
            continue
        write_table()
        if not line:
            blocks.append(Spacer(1, 5))
            continue
        if line.startswith("# "):
            style, line = title, line[2:]
        elif line.startswith("## "):
            style, line = heading, line[3:]
        else:
            style = basic
            line = line.lstrip("- ").replace("**", "").replace("\\", "")
        blocks.append(Paragraph(escape(line), style))
    write_table()
    doc.build(blocks or [Paragraph("내용 없음", basic)])
    return buf.getvalue()
