"""Simulator page: describe a provider's billing and see where the frozen model ranks them."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from dashboard import simulator as sim

GRID = "#e1e0d9"
RAISES, LOWERS = "#d64545", "#2a78d6"  # diverging pair: red raises risk, blue lowers it
CAPACITIES = (0.01, 0.05, 0.10)

st.markdown(
    """
<style>
.headline {font-size: 1.3rem; line-height: 1.55; margin: 0.2rem 0 0.4rem 0;}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the model and 2024 provider data...")
def context() -> sim.Context:
    return sim.load_context()


def styled(chart: alt.Chart, height: int) -> alt.Chart:
    return (chart.properties(height=height).configure_view(stroke=None)
            .configure_axis(grid=True, gridColor=GRID, domain=False, tickSize=0, labelFontSize=12, titleFontSize=13,
                            titleFontWeight="normal", labelPadding=6, labelLimit=320)
            .configure_legend(labelFontSize=12))


st.title("Simulator (Beta)")
st.markdown(
    "Enter a provider's yearly Medicare billing to see where the trained model would rank them among all Medicare "
    "Part B providers in 2024. The provider is hypothetical. No real provider is scored on this page.")

try:
    ctx = context()
except (FileNotFoundError, RuntimeError) as exc:
    st.warning(f"The simulator is unavailable: {exc}.")
    st.stop()

specialties = list(ctx.typical.index)


def label(s: str) -> str:
    return s.title().replace("Md", "MD").replace("Of ", "of ").replace("And ", "and ").replace("In ", "in ")


# ---------------------------------------------------------------- inputs
def load_typical(specialty: str) -> None:
    t = sim.typical_profile(ctx, specialty)
    st.session_state.update({  # clamped to the slider ranges below
        "patients": int(min(max(t.patients, 11), 200_000)),
        "services_per_patient": round(min(max(t.services_per_patient, 0.1), max(30.0, t.services_per_patient * 10)), 1),
        "payment_per_service": int(min(max(round(t.payment_per_service), 1), max(300, t.payment_per_service * 5))),
        "markup": round(min(max(t.markup, 1.0), 10.0), 1),
        "drug_share": int(min(max(round(100 * t.drug_share), 0), 100)),
        "risk_score": round(min(max(t.risk_score, 0.3), 5.0), 2),
        "organisation": t.organisation, "loaded_for": specialty,
    })


left, right = st.columns([2, 3], gap="large")
with left, st.container(border=True):
    st.subheader("Provider profile")
    default = specialties.index("INTERNAL MEDICINE") if "INTERNAL MEDICINE" in specialties else 0
    specialty = st.selectbox("Specialty", specialties, index=default, format_func=label,
                             help="Sorted by number of providers.")
    if st.session_state.get("loaded_for") != specialty:
        load_typical(specialty)
    typical = sim.typical_profile(ctx, specialty)
    st.caption(f"Starting values are the 2024 median for {label(specialty)} "
               f"({int(ctx.typical.loc[specialty, 'providers']):,} providers).")
    if st.button("Reset to specialty median"):
        load_typical(specialty)
        st.rerun()

    st.number_input("Medicare patients", min_value=11, max_value=200_000, step=10, key="patients",
                    help=f"Median: {typical.patients:,.0f}. Number of Medicare patients treated in the year. CMS "
                         "publishes providers with at least 11.")
    st.slider("Services per patient", 0.1, float(max(30.0, round(typical.services_per_patient * 10, 1))),
              step=0.1, key="services_per_patient",
              help=f"Median: {typical.services_per_patient:.1f}. Billed services per patient over the year.")
    st.slider("Standardized payment per service (USD)", 1, int(max(300, typical.payment_per_service * 5)),
              key="payment_per_service",
              help=f"Median: ${typical.payment_per_service:,.0f}. Average Medicare payment per service, adjusted to "
                   "remove regional price differences.")
    st.slider("Charge-to-allowed ratio", 1.0, 10.0, step=0.1, key="markup",
              help=f"Median: {typical.markup:.1f}. Amount billed divided by the Medicare allowed amount. A ratio of 3 "
                   "means the provider charged three times the allowed amount.")
    st.slider("Drug share of payment (%)", 0, 100, key="drug_share",
              help=f"Median: {100 * typical.drug_share:.0f}%. Share of Medicare payment for drugs administered by "
                   "the provider.")
    st.slider("Patient risk score", 0.3, 5.0, step=0.05, key="risk_score",
              help=f"Median: {typical.risk_score:.2f}. CMS measure of expected patient costs. 1.0 is an average "
                   "Medicare patient; higher scores mean sicker patients.")
    st.checkbox("Organization (for example a clinic, lab or ambulance service)", key="organisation")

profile = replace(typical, patients=float(st.session_state.patients),
                  services_per_patient=float(st.session_state.services_per_patient),
                  payment_per_service=float(st.session_state.payment_per_service),
                  markup=float(st.session_state.markup), drug_share=st.session_state.drug_share / 100,
                  risk_score=float(st.session_state.risk_score), organisation=bool(st.session_state.organisation))

# ---------------------------------------------------------------- results
score, typical_score = sim.score(ctx, [profile, typical])
rank, higher_than = sim.rank_of(ctx, score)
_, typical_higher = sim.rank_of(ctx, typical_score)

with right:
    with st.container(border=True):
        st.markdown(
            f"<p class='headline'>Ranked higher than <b>{higher_than:.1%}</b> of providers "
            f"(about {rank:,} of {ctx.n:,}).</p>", unsafe_allow_html=True)
        st.caption(f"The median {label(specialty)} provider ranks higher than {typical_higher:.0%}.")
        cols = st.columns(len(CAPACITIES))
        for col, cap in zip(cols, CAPACITIES, strict=True):
            inside = higher_than >= 1 - cap
            col.metric(f"Within top {cap:.0%}", "Yes" if inside else "No", border=True,
                       help=f"The top {cap:.0%} is the {round(cap * ctx.n):,} highest-ranked providers.")

    st.subheader("Main factors")
    ex = sim.explain(ctx, profile)
    bars = alt.Chart(ex).mark_bar(cornerRadiusEnd=3, height=18).encode(
        x=alt.X("contribution:Q", title="Effect on estimate", axis=alt.Axis(labels=False, grid=False)),
        y=alt.Y("Factor:N", sort=None, title=None),
        color=alt.Color("Effect:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"], range=[RAISES, LOWERS]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Factor:N", "Effect:N", alt.Tooltip("contribution:Q", title="Contribution (log-odds)",
                                                      format="+.2f")])
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#8a8984").encode(x="x:Q")
    st.altair_chart(styled(bars + zero, 40 * len(ex) + 30), width="stretch")
    st.caption("The six inputs with the largest effect on this estimate, relative to the model's average provider. "
               "Labels ending in \"vs specialty\" compare the provider with others in the same specialty.")

st.divider()
st.subheader("Effect of a single input")
VARY = {
    "services_per_patient": ("Services per patient", np.linspace(0.2, max(30, typical.services_per_patient * 10), 80)),
    "payment_per_service": ("Standardized payment per service (USD)",
                            np.linspace(1, max(300, typical.payment_per_service * 5), 80)),
    "markup": ("Charge-to-allowed ratio", np.linspace(1, 10, 80)),
    "patients": ("Medicare patients", np.unique(np.geomspace(11, 20_000, 80).round())),
}
factor = st.radio("Input", list(VARY), format_func=lambda k: VARY[k][0], horizontal=True,
                  label_visibility="collapsed")
title, values = VARY[factor]
sw = sim.sweep(ctx, profile, factor, values)
current = getattr(profile, factor)
line = alt.Chart(sw).mark_line(strokeWidth=2, color=LOWERS, interpolate="monotone").encode(
    x=alt.X("value:Q", title=title, scale=alt.Scale(type="log" if factor == "patients" else "linear")),
    y=alt.Y("higher_than:Q", title="Ranked higher than", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
    tooltip=[alt.Tooltip("value:Q", title=title, format=",.1f"),
             alt.Tooltip("higher_than:Q", title="Ranked higher than", format=".1%")])
marker = alt.Chart(pd.DataFrame({"value": [current]})).mark_rule(color="#3d3d3a", strokeWidth=1.5).encode(x="value:Q")
band = alt.Chart(pd.DataFrame({"y": [0.95], "y2": [1.0]})).mark_rect(color="#d64545", opacity=0.08).encode(
    y="y:Q", y2="y2:Q")
st.altair_chart(styled(band + line + marker, 320), width="stretch")
st.caption("Other inputs stay as set above. The vertical line marks the current value, and the shaded band is the "
           "top 5%. The curve reflects patterns in past exclusions, so it is not always smooth or rising.")

st.info("The estimate shows how closely a billing pattern resembles providers excluded in 2023–2024. A high rank "
        "warrants a closer look but is not evidence of wrongdoing. Legitimately high billing, such as care for very "
        "sick patients, can also rank high.")
