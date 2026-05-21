"""Streamlit UI for segment-finder.

    streamlit run segment_finder/app.py

Upload usage / survey data, discover behavioural segments, and read LLM-generated
profiles for each one. LLM enrichment is on by default; toggle it off to stay
fully offline. Styled to match the CPR Orbital house aesthetic (DM Sans + DM Mono).
"""

from __future__ import annotations

import io
import json

import pandas as pd
import streamlit as st

from segment_finder.llm import BACKEND_MODELS, DEFAULT_BACKEND, enrich_segments
from segment_finder.segmentation import find_segments

st.set_page_config(page_title="segment-finder", page_icon="◐", layout="wide")

SEGMENT_COLORS = ["#1D9E75", "#185FA5", "#BA7517", "#7F77DD", "#D85A30", "#854F0B", "#0F6E56", "#993C1D"]

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,700&family=DM+Mono:wght@400;500&display=swap');
    html, body, [class*="css"], .stMarkdown, .stTextInput, .stSelectbox { font-family: 'DM Sans', sans-serif; }
    .block-container { padding-top: 2.2rem; max-width: 1100px; }
    h1, h2, h3 { font-weight: 500; letter-spacing: -0.01em; }
    code, .mono, .stMetricValue { font-family: 'DM Mono', monospace !important; }
    .sf-title { font-size: 26px; font-weight: 500; margin-bottom: 2px; }
    .sf-sub { color: #888; font-size: 13px; margin-bottom: 18px; }
    .sf-card { border: 0.5px solid #e5e5e5; border-left-width: 3px; border-radius: 8px;
               padding: 16px 18px; margin-bottom: 14px; background: #fcfcfb; }
    .sf-seg-name { font-family: 'DM Mono', monospace; font-size: 15px; font-weight: 500; color: #222; }
    .sf-seg-meta { font-size: 12px; color: #999; margin-bottom: 10px; }
    .sf-pill { display:inline-block; font-size: 11px; padding: 1px 8px; border-radius: 99px;
               border: 0.5px solid #ccc; color: #555; margin-right: 5px; }
    .sf-llm-name { font-size: 14px; font-weight: 700; color: #111; margin: 4px 0; }
    .sf-llm-sec { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em;
                  color: #999; margin: 10px 0 3px; }
    .sf-note { font-size: 11px; color: #aaa; border-top: 0.5px solid #eee; padding-top: 10px; margin-top: 12px; }
    .stDataFrame { font-size: 12px; }
    [data-testid="stMetricLabel"] { font-size: 11px; color: #999; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="sf-title">◐ segment-finder</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sf-sub">Automated behavioural segmentation from usage &amp; survey data, '
    "with LLM-generated segment profiles · CPR Orbital Series</div>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Data")
    up = st.file_uploader("Usage / survey file", type=["csv", "tsv", "json"])
    use_sample = st.checkbox("Use bundled sample (290 users)", value=up is None)

    st.markdown("### Segmentation")
    auto_k = st.checkbox("Choose number of segments automatically", value=True)
    k = st.slider("Number of segments", 2, 8, 4, disabled=auto_k)

    st.markdown("### LLM enrichment")
    enrich = st.checkbox("Generate LLM segment profiles", value=True,
                         help="On by default. Requires the matching provider API key.")
    backend = st.selectbox(
        "Backend",
        options=list(BACKEND_MODELS.keys()),
        index=list(BACKEND_MODELS.keys()).index(DEFAULT_BACKEND),
        format_func=lambda a: f"{a}  ·  {BACKEND_MODELS[a]}",
        disabled=not enrich,
    )
    run = st.button("Find segments", type="primary", use_container_width=True)


@st.cache_data(show_spinner=False)
def _load(file_bytes: bytes | None, name: str | None, sample: bool) -> pd.DataFrame:
    if sample or file_bytes is None:
        return pd.read_csv("examples/sample_users.csv")
    if name and name.endswith(".json"):
        return pd.read_json(io.BytesIO(file_bytes))
    sep = "\t" if name and name.endswith(".tsv") else ","
    return pd.read_csv(io.BytesIO(file_bytes), sep=sep)


def _segment_chart(result):
    data = pd.DataFrame(
        {"segment": [f"S{s.id}" for s in result.segments], "users": [s.size for s in result.segments]}
    ).set_index("segment")
    st.bar_chart(data, height=220, color="#1D9E75")


def _render(result):
    c1, c2, c3 = st.columns(3)
    c1.metric("Segments", result.n_segments)
    c2.metric("Records", result.total_records)
    sil = f"{result.silhouette:.2f}" if result.silhouette is not None else "—"
    c3.metric("Separation", result.quality_band, delta=f"silhouette {sil}", delta_color="off")

    st.markdown("##### Segment sizes")
    _segment_chart(result)

    for i, seg in enumerate(result.segments):
        color = SEGMENT_COLORS[i % len(SEGMENT_COLORS)]
        with st.container():
            st.markdown(
                f'<div class="sf-card" style="border-left-color:{color}">'
                f'<span class="sf-seg-name">Segment {seg.id}</span> '
                f'<span class="sf-pill">{seg.size} users</span>'
                f'<span class="sf-pill">{seg.share_pct}%</span>'
                f'<div class="sf-seg-meta">{seg.label}</div>',
                unsafe_allow_html=True,
            )
            left, right = st.columns([1, 1])
            with left:
                rows = [
                    {"feature": fp.name, "direction": fp.direction, "detail": fp.detail}
                    for fp in seg.distinctive_features
                ]
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            with right:
                if seg.llm_profile:
                    p = seg.llm_profile
                    st.markdown(f'<div class="sf-llm-name">{p.name}</div>', unsafe_allow_html=True)
                    st.markdown(f"<div style='font-size:13px;color:#444'>{p.summary}</div>", unsafe_allow_html=True)
                    for title, items in (
                        ("Characteristics", p.characteristics),
                        ("Likely needs", p.likely_needs),
                        ("Recommended next steps", p.recommended_actions),
                    ):
                        if items:
                            st.markdown(f'<div class="sf-llm-sec">{title}</div>', unsafe_allow_html=True)
                            st.markdown(
                                "".join(f"<div style='font-size:12px;color:#444'>• {x}</div>" for x in items),
                                unsafe_allow_html=True,
                            )
                else:
                    st.caption("No LLM profile (enrichment off or unavailable).")
            st.markdown("</div>", unsafe_allow_html=True)

    if result.notes:
        st.markdown('<div class="sf-note">' + " · ".join(result.notes) + "</div>", unsafe_allow_html=True)
    st.markdown(
        '<div class="sf-note">Segment profiles are probe signals and rehearsal-stage hypotheses — '
        "evidence for analyst judgement, not validated descriptions of real users.</div>",
        unsafe_allow_html=True,
    )

    st.download_button(
        "Download JSON",
        data=json.dumps(result.to_dict(), indent=2),
        file_name="segments.json",
        mime="application/json",
    )


# ---------------------------------------------------------------- main
if run:
    df = _load(up.getvalue() if up else None, up.name if up else None, use_sample)
    with st.spinner("Segmenting…"):
        result = find_segments(df, n_clusters=None if auto_k else k)
        if enrich:
            result = enrich_segments(result, backend=backend)
    _render(result)
else:
    st.info("Upload a file or use the bundled sample, then press **Find segments**.")
    st.caption(
        "Expected input: one row per user / respondent, with numeric columns "
        "(activity, frequency, scores) and/or low-cardinality categorical columns (plan, device, segment tags)."
    )
