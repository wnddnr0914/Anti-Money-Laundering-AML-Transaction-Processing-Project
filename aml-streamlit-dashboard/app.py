"""이상거래 대시보드: 기간 요약 → 탐지 목록 → 관계망 → STR 초안."""
from collections import Counter
from decimal import Decimal, InvalidOperation
from datetime import timedelta
from functools import partial
from html import escape
from pathlib import Path
from unicodedata import normalize
import json

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from api import get_alerts, get_graph
from ledger import overview, period_stats, transaction_details
from reporting import create_report_formats, report_ready


ALERTS_PER_PAGE = 7
PAGE_GROUP_SIZE = 5
# 거래선의 범례 문구, 색, 굵기(px). 계좌 노드의 위험도 색과 별도로 적용한다.
EDGE_STYLES = {
    "peak": ("최고 중요도", "#ff4757", 5),
    "high": ("0.5 이상", "#fb923c", 3),
    "low": ("0 초과 ~ 0.5 미만", "#facc15", 2),
    "neutral": ("0 또는 미제공", "#667085", 1),
}

st.set_page_config(page_title="이상거래 탐지 대시보드", layout="wide")
st.html(Path(__file__).with_name("dashboard.css"))

# 반복 조회는 잠시 캐시한다. API 오류는 0건으로 저장하지 않는다.
load_overview = st.cache_data(ttl=3600)(overview)
load_stats = st.cache_data(ttl=300)(period_stats)
load_alerts = st.cache_data(ttl=300, show_spinner=False)(get_alerts)
load_trend_ledger = st.cache_data(ttl=300, max_entries=8, show_spinner=False)(transaction_details)


def graph_key(alert):
    return alert["transaction_id"], alert.get("model_version")


@st.cache_data(ttl=600, max_entries=64, show_spinner=False)
def fetch_graph(tx, version):
    graph = get_graph(tx)
    loaded_version = (graph.get("explanation") or {}).get("model_version")
    if version and loaded_version and version != loaded_version:
        raise RuntimeError("경보와 관계망의 모델 버전이 다릅니다. 목록을 새로 조회해 주세요.")
    return graph


def metric(column, title, value, note, samples=(), alert=False):
    number = "—" if value is None else f"{value:,}"
    bars = ""

    if samples:
        # 미니 그래프 생성
        days_per_bar = (len(samples) + 27) // 28
        samples = [
            sum(samples[i:i + days_per_bar])
            for i in range(0, len(samples), days_per_bar)
        ]
        peak = max(samples) or 1
        marks = "".join(
            f'<i style="height:{n/peak:.1%};--bar-delay:{i * 12}ms"></i>'
            for i, n in enumerate(samples)
        )
        bars = f'<div class="mini {"alert" if alert else ""}" aria-hidden="true">{marks}</div>'

    icons = {
        "총 계좌 수": "groups",
        "활성 계좌 수": "person_check",
        "거래 수": "swap_horiz",
        "이상 탐지 건수": "shield",
    }

    icon = icons.get(title, "analytics")

    column.html(
        f'<div class="kpi">'
        f'<small class="kpi-title">'
        f'<span class="fg-symbol kpi-icon" aria-hidden="true">{icon}</span>'
        f'{escape(title)}</small>'
        f'<strong>{number}</strong>'
        f'<span>{escape(note)}</span>{bars}</div>'
    )


TREND_BANDS = {
    "기타 원장 거래": "#5B57D3",
    "중위험 경보": "#0D9A87",
    "고위험 경보": "#E65B12",
}


def daily_trend_rows(start, end, daily, alerts, ledger_details):
    """원장에 일치하는 경보를 원장 시각으로 배정해 당일 전체 거래 수를 보존한다."""
    scores = {
        alert["transaction_id"]: alert.get("fraud_score") for alert in alerts if alert.get("is_alert") is True
    }
    counts = Counter(
        (ledger_details[tx]["timestamp"][:10], risk_style(score)[0])
        for tx, score in scores.items() if tx in ledger_details and score is not None
    )
    rows = []
    for day in pd.date_range(start, end):
        key = day.date().isoformat()
        total = daily.get(key, 0)
        medium, high = counts[key, "중위험"], counts[key, "고위험"]
        other = total - medium - high
        if other < 0:
            raise ValueError("원장 거래 수와 대조한 경보 수가 일치하지 않습니다.")
        rows.append({"날짜": day, "전체 거래": total, "기타 원장 거래": other,
                     "중위험 경보": medium, "고위험 경보": high})
    return rows


@st.fragment
def trend(rows, warning=None):
    with st.container(key="trend_toolbar", horizontal=True, horizontal_alignment="distribute",
                      vertical_alignment="center"):
        st.html('<div class="panel-heading"><h2>일별 거래 추이</h2></div>', width="content")
        mode = st.segmented_control("거래 추이 표시 단위", ["건수", "비율"], default="건수",
                                    key="trend_mode", label_visibility="collapsed")
    bands = TREND_BANDS if warning is None else {"원장 전체 거래": TREND_BANDS["기타 원장 거래"]}
    legend = "".join(f'<span style="--series-color:{color}">{label}</span>' for label, color in bands.items())
    st.html(f'<div class="chart-keys" aria-label="일별 거래 추이 범례">{legend}</div>')
    if warning:
        st.caption(warning)

    ratio = mode == "비율"
    daily = pd.DataFrame(rows)
    if warning:
        daily["원장 전체 거래"] = daily["전체 거래"]
    if ratio:
        denominator = daily["전체 거래"].where(daily["전체 거래"] > 0, 1)
        daily[list(bands)] = daily[list(bands)].div(denominator, axis=0)

    # 각 띠의 하단과 상단을 함께 그려 누적 경계선과 채움이 일치한다.
    bottom = pd.Series(0, index=daily.index)
    layers = []
    for band in bands:
        top = bottom + daily[band]
        layers.append(pd.DataFrame({"날짜": daily["날짜"], "구분": band, "하단": bottom, "상단": top}))
        bottom = top
    x = alt.X("날짜:T", title=None, axis=alt.Axis(format="%m/%d", grid=False, tickCount=8))
    number_format = ".0%" if ratio else ",d"
    y = alt.Y("상단:Q", title=None, stack=None, axis=alt.Axis(format=number_format, tickCount=6),
              scale=alt.Scale(domain=[0, 1]) if ratio else alt.Scale(zero=True))
    color = alt.Color("구분:N", legend=None, scale=alt.Scale(domain=list(bands), range=list(bands.values())))
    base = alt.Chart(pd.concat(layers, ignore_index=True)).encode(x=x, y=y, color=color)
    area = (base.mark_area(interpolate="monotone", opacity=.27, clip=True) if len(rows) > 1
            else base.mark_bar(size=44, opacity=.75)).encode(y2="하단:Q")
    line = base.mark_line(interpolate="monotone", strokeWidth=2.2, point=len(rows) == 1, clip=True)

    tooltip = [alt.Tooltip("날짜:T", format="%Y-%m-%d"),
               alt.Tooltip("전체 거래:Q", title="원장 합계", format=",d")]
    tooltip.extend(alt.Tooltip(field=band, type="quantitative", format=".1%" if ratio else ",d")
                   for band in bands if band != "원장 전체 거래")
    hover = alt.selection_point(fields=["날짜"], nearest=True, on="pointerover",
                                clear="pointerout", empty=False)
    dates = alt.Chart(daily).encode(x=x)
    guide = dates.mark_rule(color="#908ba5", strokeDash=[4, 4]).encode(
        opacity=alt.when(hover).then(alt.value(.8)).otherwise(alt.value(0))
    )
    track = dates.mark_point(opacity=0).encode(y=alt.value(0), tooltip=tooltip).add_params(hover)
    chart = (area + line + guide + track).properties(height=325).configure_view(stroke=None).configure_axis(
        gridColor="#eeedf5", domain=False, tickSize=0, labelPadding=9, labelColor="#5f6477"
    )
    st.altair_chart(chart, theme=None, width="stretch", key="daily_stacked_trend")


def account_label(account_id: str) -> str:
    """숫자 계좌 ID는 화면에서 앞 3자리·다음 3자리·나머지로 나누어 읽는다."""
    if account_id.isascii() and account_id.isdigit() and len(account_id) > 6:
        return f"{account_id[:3]}-{account_id[3:6]}-{account_id[6:]}"
    return account_id


# 색은 계좌 자체의 신용도가 아니라, 그래프에 포함된 경보 거래의 점수를 뜻한다.
def risk_style(score):
    if score is None:
        return "정상", "#64748b", "#eef1f5"
    if score >= 0.90:
        return "고위험", "#cc374c", "#fff0f2"
    return "중위험", "#b8660c", "#fff4dd"


def edge_band(importance, peak):
    if importance is None or importance <= 0:
        return "neutral"
    if importance == peak:
        return "peak"
    if importance >= 0.5:
        return "high"
    return "low"


def show_network(nodes, edges, alerts, height=280):
    """Graph API의 nodes/edges를 웹브라우저의 Cytoscape.js에 전달합니다."""
    scores = {a["transaction_id"]: a["fraud_score"] for a in alerts}
    account_scores = {}
    for edge in edges:
        score = scores.get(edge["id"])
        if score is not None:
            for account in (edge["source"], edge["target"]):
                account_scores[account] = max(score, account_scores.get(account, 0))

    elements = []
    for node in nodes:
        account = str(node["id"])
        risk, color, _ = risk_style(account_scores.get(account))
        elements.append({"data": {"id": account, "label": account_label(account),
                                  "risk": risk, "color": color}})
    peak = max((e["importance"] for e in edges if e.get("importance") is not None), default=0)
    for edge in edges:
        importance = edge.get("importance")
        _, color, width = EDGE_STYLES[edge_band(importance, peak)]
        elements.append({
            "data": {"id": str(edge["id"]), "source": str(edge["source"]),
                     "target": str(edge["target"]), "amount": edge.get("amount"),
                     "currency": edge.get("currency", ""), "importance": importance,
                     "lineColor": color, "lineWidth": width},
            "classes": "target" if edge.get("is_target") else "",
        })
    # JSON을 HTML의 <script>에 넣을 때 태그 종료 구문은 반드시 이스케이프합니다.
    data = json.dumps(elements, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    html = """<!doctype html><html><head><meta charset="utf-8">
<script src="https://cdnjs.cloudflare.com/ajax/libs/cytoscape/3.30.4/cytoscape.min.js"></script>
<style>body{margin:0;font:12px sans-serif;background:#ffffff;color:#211e35}
body{position:relative;border-radius:9px;overflow:hidden;background:#ffffff}
#cy{height:__HEIGHT__px;background-image:linear-gradient(#eeedf5 1px,transparent 1px),linear-gradient(90deg,#eeedf5 1px,transparent 1px);background-size:32px 32px}
#legend,#info{position:absolute;background:#ffffffed;color:#494b58;font-size:10px;border:1px solid #e4e1ed;border-radius:7px;padding:6px 9px;pointer-events:none}
#legend{top:8px;left:8px;line-height:1.7}#info{bottom:7px;left:7px;max-width:85%;overflow-wrap:anywhere}#info:empty{display:none}
@media(prefers-reduced-motion:no-preference){
  canvas{animation:network-in .36s ease-out backwards}
  @keyframes network-in{from{opacity:0}to{opacity:1}}
}</style>
</head><body><div id="cy"></div><div id="legend"><b style="color:#ee5265">●</b> 고위험 경보<br><b style="color:#e3942a">●</b> 중위험 경보<br><b style="color:#8996ab">●</b> 정상</div><div id="info"></div>
<script>
const items=__DATA__;
if(typeof cytoscape==='undefined'){
  document.getElementById('info').textContent='그래프 라이브러리를 불러오지 못했습니다.';
}else{
const cy=cytoscape({container:document.getElementById('cy'),elements:items,
 layout:{name:'cose',animate:false,padding:32},
 style:[
  {selector:'node',style:{'label':'','background-color':'data(color)','color':'#211e35',
  'text-valign':'center','text-halign':'center','width':22,'height':22,'border-width':2,'border-color':'#ffffff'}},
  {selector:'edge',style:{'width':'data(lineWidth)','line-color':'data(lineColor)',
    'target-arrow-color':'data(lineColor)','target-arrow-shape':'triangle',
    'curve-style':'bezier','z-index':'data(lineWidth)'}},
    {selector:'edge.target', style:{
    'width': 8,
    'line-color': '#e11d48',
    'target-arrow-color': '#e11d48',
    'target-arrow-scale': 1.35,
    'line-style': 'dashed',
    'line-dash-pattern': [14, 4],
    'z-index': 10
  }}]});
cy.on('tap','edge',ev=>{const d=ev.target.data();
 document.getElementById('info').textContent=d.id+' · '+ev.target.source().data('label')+' → '+ev.target.target().data('label')+
 ' · '+Number(d.amount).toLocaleString('ko-KR')+' '+d.currency+
 ' · XAI 중요도 '+(d.importance == null ? ': 해당 거래' : d.importance);});
cy.on('tap','node',ev=>{document.getElementById('info').textContent='계좌 ID: '+ev.target.data('label')+' · '+ev.target.data('risk');});
const canvasArea = document.getElementById('cy');
new ResizeObserver(() => {
  cy.resize();
  cy.fit(undefined, 32);
}).observe(canvasArea);
}
</script></body></html>""".replace("__DATA__", data)
    components.html(html.replace("__HEIGHT__", str(height)), height=height + 2, scrolling=False)
    swatches = "".join(
        f'<span><i style="border-top:{width}px solid {color}"></i>{label}</span>'
        for label, color, width in EDGE_STYLES.values()
    )
    st.markdown('<div class="edge-legend"><b>거래선 · XAI 중요도</b>' + swatches +
                '<span><i style="border-top:5px dashed #e11d48"></i>선택한 경보 거래</span></div>',
                unsafe_allow_html=True)



def download_html(alert, graph):
    _, html = create_report_formats(alert, graph)
    return html.encode("utf-8")


def select_row(alert):
    st.session_state["graph_selection"] = graph_key(alert)


def set_alert_page(page):
    st.session_state["alert_page"] = page


def alert_pager(page, page_count, total):
    if page_count == 1:
        st.caption(f"탐지 합계 {total:,}건")
        return

    first = ((page - 1) // PAGE_GROUP_SIZE) * PAGE_GROUP_SIZE + 1
    last = min(first + PAGE_GROUP_SIZE - 1, page_count)
    summary, controls = st.columns([1, 2], gap=None, vertical_alignment="center")
    summary.caption(f"탐지 합계 {total:,}건 · {page} / {page_count} 페이지")
    with controls.container(key="alert_pager", horizontal=True, horizontal_alignment="right", gap=None):
        if first > 1:
            st.button("‹", key="alerts_prev_group", help="이전 페이지 묶음",
                      on_click=set_alert_page, args=(first - PAGE_GROUP_SIZE,))
        for number in range(first, last + 1):
            st.button(str(number), key=f"alerts_page_{number}",
                      type="primary" if number == page else "secondary",
                      help=f"{number}페이지", on_click=set_alert_page, args=(number,))
        if last < page_count:
            st.button("›", key="alerts_next_group", help="다음 페이지 묶음",
                      on_click=set_alert_page, args=(last + 1,))


ALERT_SORT_OPTIONS = {
    "timestamp": ("거래 일시", "오래된 순", "최신순"),
    "amount": ("거래 금액", "작은 금액순", "큰 금액순"),
    "fraud_score": ("위험 점수", "낮은 순", "높은 순"),
}
ALERT_COLUMNS = [1.76, 2.05, 1.25, 1.2, 1.3, 1.18]


def set_alert_sort(field, descending):
    st.session_state["alert_sort_order"] = (field, descending)
    set_alert_page(1)


def alert_sort_header(column, field, order):
    title, low, high = ALERT_SORT_OPTIONS[field]
    arrow = ("↓ " if order[1] else "↑ ") if order[0] == field else ""
    with column.container(key=f"alert_sort_{field}"):
        with st.popover(arrow + title, type="tertiary", width="stretch"):
            with st.container(key=f"alert_sort_menu_{field}"):
                if field == "timestamp":
                    st.caption("UTC")
                elif field == "amount":
                    st.caption("같은 통화 안에서 금액 비교")
                for descending, label, direction in ((False, low, "asc"), (True, high, "desc")):
                    st.button(label, key=f"alert_order_{field}_{direction}",
                              icon=":material/arrow_downward:" if descending else ":material/arrow_upward:",
                              type="tertiary", width="stretch",
                              on_click=set_alert_sort, args=(field, descending))

def decimal_value(value):
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def alert_stamp(alert):
    return pd.to_datetime(alert.get("timestamp"), utc=True, errors="coerce")


def sort_alerts(alerts, field, descending):
    def key(alert):
        tx = alert["transaction_id"]
        if field == "timestamp":
            stamp = alert_stamp(alert)
            if pd.isna(stamp):
                return True, 0, tx
            return False, -stamp.value if descending else stamp.value, tx

        # 통화 간 금액은 비교할 수 없으므로 같은 통화 안에서 원장의 금액으로 정렬한다.
        currency = str(alert.get("currency") or "").strip().casefold() if field == "amount" else ""
        number = decimal_value(alert.get(field))
        if number is None:
            return currency, True, Decimal(0), tx
        return currency, False, number.copy_negate() if descending else number, tx

    return sorted(alerts, key=key)


# SAML-D 유형 이름의 구분 기호를 무시해 표시 아이콘을 고른다.
# 탐지 유형의 실제 문구와 집계는 Results API에서 전달된 값을 사용한다.
TYPE_VISUALS = {
    "structuring": ("splitscreen", "amber"),
    "cashwithdrawal": ("account_balance_wallet", "amber"),
    "depositsend": ("swap_horiz", "amber"),
    "smurfing": ("grid_view", "amber"),
    "layeredfanin": ("layers", "violet"),
    "layeredfanout": ("device_hub", "violet"),
    "stackedbipartite": ("stacks", "violet"),
    "behaviouralchange1": ("timeline", "blue"),
    "behaviouralchange2": ("query_stats", "blue"),
    "bipartite": ("settings_ethernet", "teal"),
    "cycle": ("cycle", "teal"),
    "fanin": ("call_merge", "teal"),
    "gatherscatter": ("compare_arrows", "teal"),
    "scattergather": ("sync_alt", "teal"),
    "singlelarge": ("paid", "rose"),
    "fanout": ("call_split", "teal"),
    "overinvoicing": ("receipt_long", "rose"),
    "behavioralchange1": ("timeline", "blue"),
    "behavioralchange2": ("query_stats", "blue"),
    "layering": ("layers", "violet"),
    "largepayment": ("paid", "rose"),
    "rapidmovement": ("speed", "blue"),
}


def model_typology(alert):
    """모델 유형의 유효한 문자열을 반환한다. 원장 유형이나 위험 점수로 추정하지 않는다."""
    label = alert.get("predicted_typology")
    if not isinstance(label, str):
        return None
    return label.strip() or None


def alert_typology(alert):
    """표시 유형, 의미에 맞는 아이콘, 색 계열을 반환한다."""
    label = model_typology(alert)
    if label is None:
        return "미제공", "remove", "muted"
    normalized = "".join(
        char for char in normalize("NFKC", label).casefold() if char.isalnum()
    )
    icon, tone = TYPE_VISUALS.get(normalized, ("category", "muted"))
    return label, icon, tone


def type_icon_html(label, symbol, tone):
    accessible = escape(f"탐지 유형: {label}")
    return (
        f'<span class="typology-icon typology-tone-{tone}" role="img" '
        f'aria-label="{accessible}" title="{accessible}">'
        f'<span class="typology-symbol" aria-hidden="true">{symbol}</span></span>'
    )


def typology_counts(alerts):
    counts = Counter(model_typology(alert) for alert in alerts)
    missing = counts.pop(None, 0)
    counts = sorted(counts.items(), key=lambda item: (-item[1], item[0].casefold(), item[0]))
    return counts, missing


def _summary_rows(counts, total):
    rows = []
    for label, count in counts:
        display, _, tone = alert_typology({"predicted_typology": label})
        rows.append(
            f'<div class="typology-summary-row typology-tone-{tone}" role="listitem">'
            f'<span class="typology-summary-label" title="{escape(display)}">{escape(display)}</span>'
            f'<b>{count:,}건</b>'
            f'<span class="typology-summary-track" aria-hidden="true">'
            f'<i style="width:{count / total:.1%}"></i></span></div>'
        )
    return '<div class="typology-summary" role="list">' + "".join(rows) + "</div>"


def typology_summary(alerts, failed=False):
    """선택 기간에 받은 경보의 모델 유형별 건수를 표시한다."""
    if failed:
        st.caption("탐지 유형 데이터를 불러오지 못했습니다.")
        return
    if not alerts:
        st.caption("선택한 기간에 탐지된 거래가 없습니다.")
        return

    counts, missing = typology_counts(alerts)
    total = len(alerts)
    palette = ["#5B57D3", "#0D9A87", "#E65B12", "#CD3E98", "#0C83D7", "#B57B09"]
    available = len(palette) - bool(missing)
    limit = available if len(counts) <= available else available - 1
    shown, remaining = counts[:limit], counts[limit:]
    if remaining:
        shown.append(("기타 유형", sum(count for _, count in remaining)))
    labels = [label for label, _ in shown]
    colors = palette[:len(shown)]
    if missing:
        shown.append(("미제공", missing))
        labels.append("미제공")
        colors.append("#9699AD")

    records = pd.DataFrame([
        {"유형": label, "경보 건수": count, "비율": count / total, "순서": position}
        for position, (label, count) in enumerate(shown)
    ])
    hovered = alt.selection_point(fields=["유형"], on="pointerover", clear="pointerout")
    ring = alt.Chart(records).mark_arc(
        innerRadius=93, outerRadius=125, cornerRadius=6, padAngle=0.025,
        stroke="#FFFFFF", strokeWidth=1,
    ).encode(
        theta=alt.Theta("경보 건수:Q", stack=True),
        color=alt.Color("유형:N", scale=alt.Scale(domain=labels, range=colors), legend=None),
        order=alt.Order("순서:Q", sort="ascending"),
        opacity=alt.when(hovered).then(alt.value(1)).otherwise(alt.value(.55)),
        tooltip=[alt.Tooltip("유형:N"), alt.Tooltip("경보 건수:Q", format=",d"),
                 alt.Tooltip("비율:Q", format=".1%")],
    ).add_params(hovered)
    center = alt.Chart(pd.DataFrame({"값": [f"{total:,}건"]}))
    number = center.mark_text(fontSize=26, fontWeight=700, dy=-12, color="#14151C").encode(text="값:N")
    caption = center.mark_text(text="총 경보", fontSize=12, dy=16, color="#625F77")
    chart = (ring + number + caption).properties(
        height=270, description="선택 기간에 발생한 경보의 탐지 유형별 건수와 비율",
    ).configure_view(stroke=None)
    st.altair_chart(chart, theme=None, width="stretch", key="typology_donut")

    legend = []
    for (label, count), color in zip(shown, colors):
        detail = escape(f"{label} · {count:,}건 ({count / total:.1%})")
        legend.append(
            f'<li class="typology-legend-item" data-count="{count}" title="{detail}">'
            f'<i style="background:{color}" aria-hidden="true"></i>{escape(label)}</li>'
        )
    st.html(f'<ul class="typology-legend" aria-label="탐지 유형별 경보, 총 {total:,}건">'
            f'{"".join(legend)}</ul>')

    if remaining:
        with st.container(key="other_types_menu"):
            with st.popover(
                f"기타 탐지 유형 · {len(remaining)}개",
                icon=":material/layers:",
                width="stretch"
            ):
                st.markdown("**기타 탐지 유형**")
                st.caption(f"{len(remaining)}개 유형 · {sum(count for _, count in remaining):,}건")

                st.html(
                    '<div class="other-types-popup">'
                    + _summary_rows(remaining, total)
                    + '</div>'
                )

def alert_list(alerts, api_error, selection):
    ready = report_ready()
    with st.container(key="alert_toolbar", horizontal=True, horizontal_alignment="distribute",
                      vertical_alignment="center"):
        st.subheader("이상거래 탐지 내역", anchor="alert-list", width="content")
        export_slot = st.empty()

    if not alerts:
        st.info("경보 조회에 실패했습니다." if api_error else "선택 기간에 탐지된 거래가 없습니다.")
        return export_slot

    if not ready:
        st.caption("보고서 다운로드에는 서버의 OpenAI API 키가 필요합니다.")

    order = st.session_state.get("alert_sort_order", ("fraud_score", True))
    ordered = sort_alerts(alerts, *order)
    page_count = (len(ordered) + ALERTS_PER_PAGE - 1) // ALERTS_PER_PAGE
    page = min(st.session_state.get("alert_page", 1), page_count)
    offset = (page - 1) * ALERTS_PER_PAGE
    visible = ordered[offset:offset + ALERTS_PER_PAGE]

    with st.container(key="alert_grid"):
        with st.container(key="alert_columns"):
            who, tx_col, when, money, kind, badge = st.columns(
                ALERT_COLUMNS, gap=None, vertical_alignment="center",
            )
            for column, label in ((who, "탐지 계좌"), (tx_col, "거래 ID"),
                                  (kind, "탐지 유형")):
                column.html(f'<div class="alert-column-title">{label}</div>')
            alert_sort_header(when, "timestamp", order)
            alert_sort_header(money, "amount", order)
            alert_sort_header(badge, "fraud_score", order)
        for alert in visible:
            render_alert_row(alert, selection)
    alert_pager(page, page_count, len(ordered))
    return export_slot


def render_alert_row(alert, selection):
    tx = alert["transaction_id"]
    selected = graph_key(alert) == selection
    row = st.container(key="alert_row_" + tx)
    sender = account_label(str(alert["sender_account"]))
    receiver = account_label(str(alert["receiver_account"]))
    selection_label = f"{tx} · {sender} · " + ("관계망 선택됨" if selected else "관계망 보기")
    row.button(selection_label, key="select_alert_" + tx, type="primary" if selected else "tertiary",
               width="stretch", on_click=select_row, args=(alert,))
    who, tx_col, when, money, kind, badge = row.columns(
        ALERT_COLUMNS, gap=None, vertical_alignment="center",
    )
    label, symbol, tone = alert_typology(alert)
    icon = type_icon_html(label, symbol, tone)
    who.html(f'<div class="alert-account">{icon}<div><b>{escape(sender)}</b>'
             f'<small>수취 {escape(receiver)}</small></div></div>')
    tx_col.html(f'<span class="transaction-id">{escape(tx)}</span>')

    stamp = alert_stamp(alert)
    if pd.isna(stamp):
        when.html('<span class="cell-muted">미제공</span>')
    else:
        when.html(f'<time class="alert-time" datetime="{stamp.isoformat()}">'
                  f'{stamp:%Y.%m.%d}<small>{stamp:%H:%M:%S}</small></time>')
    amount = decimal_value(alert.get("amount"))
    currency = escape(str(alert.get("currency") or ""))
    if amount is None:
        money.html('<span class="cell-muted">미제공</span>')
    else:
        money.html(f'<span class="alert-amount">{amount:,}<small>{currency}</small></span>')
    kind.html(f'<span class="alert-type-pill typology-tone-{tone}">{escape(label)}</span>')

    score = alert["fraud_score"]
    if score is None:
        badge.html('<span class="cell-muted">미제공</span>')
    else:
        risk, ink, fill = risk_style(score)
        badge.html(f'<div class="alert-score" style="--score-ink:{ink};--score-fill:{fill}" '
                   f'title="{risk} · 모델 점수 {score:.4f}">'
                   f'<meter min="0" max="1" value="{score}" aria-label="{risk} 모델 점수"></meter>'
                   f'<span>{score:.3f}</span></div>')


def update_graph_panel(alerts, selected):
    tx, version = graph_key(selected)
    label, symbol, tone = alert_typology(selected)
    st.html(f'<div class="graph-type">{type_icon_html(label, symbol, tone)}'
            f'<span>탐지 유형 <strong>{escape(label)}</strong>'
            f'<small class="graph-transaction">{escape(tx)}</small></span></div>')
    try:
        with st.spinner("관계망을 불러오는 중…"):
            graph = fetch_graph(tx, version)
    except (RuntimeError, ValueError) as exc:
        st.warning(str(exc))
        st.button("관계망 다시 조회", key="retry_graph")
        return None

    data = graph["graph"]
    show_network(data["nodes"], data["edges"], alerts)
    stats = [(len(data["nodes"]), "연결 계좌 수"), (len(data["edges"]), "송금 거래 수")]
    st.html('<div class="network-stats">' + "".join(
        f"<div><b>{n:,}</b><small>{name}</small></div>" for n, name in stats
    ) + "</div>")
    return graph


def main():
    st.html("""
        <nav class="fg-nav" data-fraudgt-navigation aria-label="대시보드 내비게이션">
          <a class="fg-mark" href="#overview" target="_self" aria-label="FraudGT 거래 개요">
            <span aria-hidden="true"></span><span aria-hidden="true"></span><span aria-hidden="true"></span>
          </a>
          <div class="fg-nav-links">
            <a class="fg-tab-overview" href="#overview" target="_self" aria-current="location">
              <span class="fg-symbol" aria-hidden="true">insights</span>거래 개요
            </a>
            <a class="fg-tab-alerts" href="#alert-list" target="_self">
              <span class="fg-symbol" aria-hidden="true">groups</span>탐지 내역
            </a>
            <a class="fg-tab-graph" href="#flow-graph" target="_self">
              <span class="fg-symbol" aria-hidden="true">filter_alt</span>거래 관계망
            </a>
          </div>
        </nav>
        <header class="fg-heading">
          <h1 id="overview"><span class="fg-symbol" aria-hidden="true">insights</span>AML Dashboard</h2>
          <p>기간별 거래 활동 · 이상거래 탐지</p>
        </header>
        <script>
          (() => {
            const source = document.querySelector("[data-fraudgt-navigation]");
            if (!source) return;
            // Put the navigation above the app's clipped scroll area, next to Streamlit's toolbar.
            const nav = source.cloneNode(true);
            nav.removeAttribute("data-fraudgt-navigation");
            nav.removeAttribute("hidden");
            nav.id = "fraudgt-navigation";
            const previous = document.getElementById(nav.id);
            if (previous) previous.replaceWith(nav);
            else document.body.append(nav);
            source.hidden = true;
            const tabs = [...nav.querySelectorAll(".fg-nav-links a")];
            function markCurrent(hash) {
              const current = tabs.find(tab => tab.hash === hash) || tabs[0];
              tabs.forEach(tab => {
                if (tab === current) tab.setAttribute("aria-current", "location");
                else tab.removeAttribute("aria-current");
              });
            }
            markCurrent(window.location.hash);
            window.fraudgtNavigation?.abort();
            const events = new AbortController();
            window.fraudgtNavigation = events;
            nav.addEventListener("click", event => {
              const link = event.target.closest("a");
              if (link) markCurrent(link.hash);
            }, { signal: events.signal });
            window.addEventListener("hashchange", () => markCurrent(window.location.hash), { signal: events.signal });
            window.addEventListener("popstate", () => markCurrent(window.location.hash), { signal: events.signal });
          })();
        </script>
    """, unsafe_allow_javascript=True)
    try:
        first, last, total_accounts = load_overview()
        with st.container(horizontal=True, vertical_alignment="center", key="period_controls"):
            preset_controls = st.container(horizontal=True, width="content", gap=None, key="date_presets")
            dates = st.date_input("분석 기간 (UTC)", width=285, key="period_range",
                                  value=(max(first, last.replace(day=1)), last),
                                  min_value=first, max_value=last, format="YYYY-MM-DD",
                                  label_visibility="collapsed")
            st.caption("UTC")
            presets = [("7D", max(first, last - timedelta(days=6))),
                       ("30D", max(first, last - timedelta(days=29))),
                       ("All", first)]
            with preset_controls:
                # 데이터가 짧아 여러 단축 기간이 일치하면 전체 기간을 강조한다.
                active_preset = next((label for label, since in reversed(presets)
                                      if dates == (since, last)), None)
                for label, since in presets:
                    st.button(label, key=f"preset_{label}", on_click=st.session_state.update,
                              type="primary" if label == active_preset else "secondary",
                              args=({"period_range": (since, last)},), help="원장 마지막 거래일 기준")
        if len(dates) != 2:
            st.info("종료일을 선택해 주세요.")
            return
        start, end = dates
        daily, active = load_stats(start, end)
    except (RuntimeError, ValueError) as exc:
        st.error(str(exc))
        return

    with st.container(key="overview_metrics"):
        cols = st.columns(4)
    metric(cols[0], "총 계좌 수", total_accounts, "연결된 DB 전체 · 고유 계좌")
    metric(cols[1], "활성 계좌 수", active, "선택 기간 · 송금 또는 수취")
    days = pd.date_range(start, end)
    metric(cols[2], "거래 수", sum(daily.values()), "선택 기간 · 일별 거래량",
           [daily.get(d.date().isoformat(), 0) for d in days])

    alerts = []
    api_error = None
    try:
        with cols[3], st.spinner("탐지 내역 조회 중…"):
            alerts = sorted(load_alerts(start, end), key=lambda a: a["timestamp"], reverse=True)
    except (RuntimeError, ValueError) as exc:
        api_error = str(exc)
        st.error(api_error)

    counts = Counter(a["timestamp"][:10] for a in alerts)
    metric(cols[3], "이상 탐지 건수", None if api_error else len(alerts), "선택 기간 · 일별 경보",
           [] if api_error else [counts[d.date().isoformat()] for d in days], alert=True)
    with st.container(key="analysis_charts"):
        timeline, risk = st.columns([1.3, 1])
    with timeline.container(border=True, key="trend_panel"):
        trend_warning = "경보를 불러오지 못해 원장 전체 거래를 표시합니다." if api_error else None
        try:
            ids = tuple(sorted({a["transaction_id"] for a in alerts}))
            ledger_details = load_trend_ledger(ids) if ids else {}
            trend_rows = daily_trend_rows(start, end, daily, alerts, ledger_details)
        except (RuntimeError, ValueError):
            trend_warning = "경보와 원장을 대조할 수 없어 원장 전체 거래를 표시합니다."
            trend_rows = daily_trend_rows(start, end, daily, [], {})
        trend(trend_rows, trend_warning)

    with risk.container(border=True, key="risk_panel"):
        st.html('<div class="panel-heading"><h2>탐지 유형별 경보</h2></div>')
        typology_summary(alerts, api_error)

    investigation(alerts, api_error, start, end)


@st.fragment
def investigation(alerts, api_error, start, end):
    with st.container(key="investigation"):
        list_col, graph_col = st.columns([2.65, 1])
    with list_col, st.container(border=True, key="alert_panel", height=530):
        if alerts:
            scope = (start, end, frozenset(graph_key(a) for a in alerts))
            if st.session_state.get("table_scope") != scope:
                st.session_state["table_scope"] = scope
                st.session_state["alert_page"] = 1

                # 첫 번째 거래 자동 선택
                order = st.session_state.get(
                    "alert_sort_order", ("fraud_score", True)
                )
                ordered = sort_alerts(alerts, *order)
                select_row(ordered[0])
        else:
            st.session_state.pop("table_scope", None)
            st.session_state.pop("graph_selection", None)
        selection = st.session_state.get("graph_selection")
        export_slot = alert_list(alerts, api_error, selection)

    with graph_col, st.container(border=True, key="graph_panel", height=530):
        st.subheader("선택 거래 관계망", anchor="flow-graph")
        selected = next((a for a in alerts if graph_key(a) == selection), None)
        graph = None
        if selected:
            graph = update_graph_panel(alerts, selected)
        else:
            st.html('<div class="network-empty">계좌 관계망을 표시할 거래가 없습니다.</div>')

    can_export = graph is not None and report_ready()
    export_slot.download_button(
        "Export", data=partial(download_html, selected, graph) if can_export else b"",
        file_name=f"STR_{selected['transaction_id']}.html" if selected else "보고서.html",
        mime="text/html", icon=":material/download:", key="alert_export",
        on_click="ignore", disabled=not can_export,
    )


main()
