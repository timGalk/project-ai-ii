"""Evaluation results page of the dashboard.

Written for a non-technical audience (directors, compliance leads): the result
first, plain method names, counts instead of rates, and the technical detail in
the last tab. Reads the pipeline's outputs (run ``python run.py`` first) and
shows totals only.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # `streamlit run` puts dashboard/ on the path, not the repo root
    sys.path.insert(0, str(ROOT))

import altair as alt
import pandas as pd
import streamlit as st

from dashboard import data

WINDOW = ("2025-01-01", "2026-10-20")  # evaluation window for exclusions
BUDGETS = {"1%": 0.01, "2%": 0.02, "5%": 0.05, "10%": 0.10}
LABEL_SETS = {"primary": "Fraud-related", "sensitivity": "All serious"}
METHODS = list(data.SERIES.values())
SERIES_ORDER = list(data.COLOURS)
COLOUR_SCALE = alt.Scale(domain=SERIES_ORDER, range=list(data.COLOURS.values()))
GRID = "#e1e0d9"

st.markdown(
    """
<style>
.headline {font-size: 1.3rem; line-height: 1.55; margin: 0.2rem 0 0.4rem 0;}
.cm {border-collapse: collapse; width: 100%; font-size: 1.05rem;}
.cm th, .cm td {border: 1px solid #e1e0d9; padding: 0.7rem 1rem; text-align: right;}
.cm th {font-weight: 600; background: #f6f6f4;}
.cm th.row {text-align: left;}
.cm td.hit {background: #e8f1fc; font-weight: 600;}
.cm td.miss {font-weight: 600;}
.cm .sub {display: block; font-size: 0.8rem; font-weight: 400; color: #6b6a66;}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading providers and risk scores...")
def cohort(label_set: str) -> data.Cohort:
    return data.load_cohort(label_set)


@st.cache_data
def curves(label_set: str) -> pd.DataFrame:
    return data.curves(cohort(label_set))


@st.cache_data
def metrics(label_set: str) -> pd.DataFrame:
    return data.metrics_table(cohort(label_set))


@st.cache_data
def effort(label_set: str) -> pd.DataFrame:
    return data.effort_to_find(cohort(label_set))


@st.cache_data
def confusion(label_set: str, budget: float, method: str) -> dict[str, int]:
    return data.confusion(cohort(label_set), budget, method)


@st.cache_data
def replay(label_set: str, budget: float) -> pd.DataFrame:
    c = cohort(label_set)
    return data.replay(c.excl_date, c.y, data.flagged(c, budget), budget, *WINDOW)


def styled(chart: alt.Chart, height: int) -> alt.Chart:
    return (chart.properties(height=height).configure_view(stroke=None)
            .configure_axis(grid=True, gridColor=GRID, domain=False, tickSize=0, labelFontSize=12, titleFontSize=13,
                            titleFontWeight="normal", labelPadding=6)
            .configure_legend(labelFontSize=12, symbolStrokeWidth=3))


def one_in(count: int, total: int) -> str:
    return f"1 in {round(total / count):,}" if count else "none"


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.subheader("Settings")
    budget_label = st.select_slider(
        "Review capacity", list(BUDGETS), value="5%",
        help="Share of providers your team can review, starting from the top of the risk list.")
    budget = BUDGETS[budget_label]
    label_set = st.radio(
        "Exclusion types", list(LABEL_SETS), format_func=LABEL_SETS.get,
        help="Fraud-related covers health care fraud, program-related crimes, kickbacks and civil monetary "
             "penalties. All serious also includes drug convictions, unnecessary services, obstruction and "
             "breached settlement agreements.")
    st.divider()
    src_df, leie = data.sources()
    stamp = pd.Timestamp(leie["max_excldate"]) if leie.get("max_excldate") else None
    updated = f" (records through {stamp:%B} {stamp.day}, {stamp.year})" if stamp is not None else ""
    st.caption(f"Data: CMS Medicare Part B by provider, 2022 and 2024; HHS-OIG exclusion list{updated}.")
    st.caption("Totals only. No individual providers are shown.")

# ---------------------------------------------------------------- header
passed = data.audit_status()
quality = data.quality_status()
checks_ok = passed and quality is not None and quality.passed

st.title("Medicare Provider Exclusion Risk")
st.markdown(
    "Every provider who billed Medicare Part B in 2024 is ranked by risk of exclusion from Medicare. The results "
    "below compare those rankings with the exclusions announced between January 2025 and October 2026.")
st.caption("All data checks passed. See Technical details." if checks_ok
           else "Some data checks have not passed. See Technical details.")

if not passed:
    st.warning("Results are hidden because the data checks did not pass. Run the pipeline again "
               "(`python run.py`) to refresh them.")
    tab_summary = tab_effort = tab_month = None
    tab_how, tab_appendix = st.tabs(["Methodology", "Technical details"])
else:
    tab_summary, tab_effort, tab_month, tab_how, tab_appendix = st.tabs(
        ["Summary", "Review workload", "Month by month", "Methodology", "Technical details"])

# ---------------------------------------------------------------- summary
if tab_summary is not None:
    c = cohort(label_set)
    ef = effort(label_set).set_index("Method")
    best = confusion(label_set, budget, "Trained model")
    expected = budget * c.n_pos
    with tab_summary:
        with st.container(border=True):
            st.markdown(
                f"<p class='headline'>The top {budget_label} of the trained model's list "
                f"({best['reviewed']:,} providers) included <b>{best['tp']} of the {c.n_pos}</b> providers "
                f"excluded since January 2025. A random review of the same size would include about "
                f"<b>{expected:.1f}</b>.</p>", unsafe_allow_html=True)

        half = ef.loc["Trained model", 0.5]
        half_random = ef.loc[data.RANDOM, 0.5]
        a, b, d = st.columns(3)
        a.metric("Providers ranked", f"{c.n:,}", border=True,
                 help="Providers who billed Medicare Part B in 2024 and were not already excluded.")
        b.metric("Excluded since January 2025", f"{c.n_pos}", border=True,
                 help="Excluded by the HHS Office of Inspector General between January 2025 and October 2026.")
        d.metric("Reviews to find half of them", f"{half:,}", border=True,
                 help="Number of providers reviewed from the top of the trained model's list.")
        a.caption("All Part B providers in 2024")
        b.caption(f"About {one_in(c.n_pos, c.n)} providers")
        d.caption(f"Random review: about {half_random:,}")

        st.subheader("Model performance")
        auc = metrics(label_set).set_index("Ranking")["AUC"]
        rows = []
        for name in METHODS:
            cmx = confusion(label_set, budget, name)
            rows.append({"Method": name, "AUC": auc[name], "Recall": cmx["tp"] / c.n_pos,
                         "Found": f"{cmx['tp']} of {c.n_pos}"})
        rows.append({"Method": data.RANDOM, "AUC": 0.5, "Recall": budget, "Found": f"about {expected:.1f}"})
        st.dataframe(
            pd.DataFrame(rows), hide_index=True, width="stretch",
            column_config={
                "AUC": st.column_config.ProgressColumn(
                    "AUC", format="%.2f", min_value=0.5, max_value=1.0,
                    help="How well the method orders the whole list. 0.5 is random, 1.0 is perfect."),
                "Recall": st.column_config.ProgressColumn(
                    f"Recall at {budget_label}", format="percent", min_value=0, max_value=1,
                    help=f"Share of excluded providers within the top {budget_label} of the list."),
                "Found": st.column_config.TextColumn(f"Found in top {budget_label}"),
            })
        st.caption(
            "AUC measures how well a method orders the entire list, from 0.5 (random) to 1.0 (perfect). Recall is the "
            "share of excluded providers that fall within the review capacity. The trained model has the highest "
            "AUC, but near the very top of the list all three methods find a similar number of excluded providers.")

        st.subheader(f"Outcome of reviewing the top {budget_label}")
        method = st.radio("Method", METHODS, horizontal=True, key="cm_method",
                          help="The methods are described in the Methodology tab.")
        cm = confusion(label_set, budget, method)
        not_reviewed = cm["fn"] + cm["tn"]
        st.markdown(
            f"""
<table class="cm">
<tr><th></th><th>Excluded later</th><th>Not excluded</th><th>Total</th></tr>
<tr><th class="row">Reviewed</th>
    <td class="hit">{cm['tp']:,}<span class="sub">found</span></td>
    <td>{cm['fp']:,}</td><td>{cm['reviewed']:,}</td></tr>
<tr><th class="row">Not reviewed</th>
    <td class="miss">{cm['fn']:,}<span class="sub">missed</span></td>
    <td>{cm['tn']:,}</td><td>{not_reviewed:,}</td></tr>
</table>
""",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"{cm['tp']} of the {cm['reviewed']:,} reviewed providers were excluded later "
            f"({one_in(cm['tp'], cm['reviewed'])}). Across all providers the rate is {one_in(c.n_pos, c.n)}. "
            f"{cm['fn']} excluded providers were outside the review.")
        with st.expander("Why accuracy isn't shown"):
            st.markdown(
                f"Exclusions are rare enough that flagging no one at all would score {1 - c.n_pos / c.n:.3%} "
                "accuracy. Recall and the number of reviews needed are more useful measures for a problem like this.")

        st.subheader("Takeaways")
        st.markdown(
            f"""
- Use the list to decide where to look first. Most providers near the top are never excluded, so a high rank on
  its own is not a finding.
- The trained model roughly halves the review work. Finding half of the excluded providers takes about {half:,}
  reviews from its list, compared with about {half_random:,} for a random review.
- Comparing providers with their specialty peers works about as well as reviewing the highest-paid providers.
- Billing often falls in the year before an exclusion, which limits what billing data can show. Complaints, audit
  results and licensing actions would add useful signal.
"""
        )

# ---------------------------------------------------------------- review workload
if tab_effort is not None:
    with tab_effort:
        c = cohort(label_set)
        st.subheader("Excluded providers found by review effort")
        st.markdown("Each line follows one method down its risk list. A higher line finds more excluded providers "
                    "for the same number of reviews.")
        zoom = st.radio("Range", ["Top 10% of the list", "Full list"], horizontal=True,
                        label_visibility="collapsed")
        max_share = 0.10 if zoom.startswith("Top") else 1.0
        cv = curves(label_set)
        cv = cv[cv["share"] <= max_share + 1e-12]
        base = alt.Chart(cv).encode(
            x=alt.X("share:Q", title="Providers reviewed (share of list)", axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, max_share])),
            y=alt.Y("recall:Q", title=f"Recall (share of {c.n_pos} excluded providers found)",
                    axis=alt.Axis(format="%")),
            color=alt.Color("Ranking:N", scale=COLOUR_SCALE, sort=SERIES_ORDER,
                            legend=alt.Legend(orient="top", title=None)),
        )
        lines = base.mark_line(strokeWidth=2, interpolate="step-after", strokeCap="round")
        hover = alt.selection_point(fields=["share"], nearest=True, on="pointerover", empty=False)
        points = base.mark_point(size=60, filled=True, opacity=0).encode(
            tooltip=[alt.Tooltip("Ranking:N", title="Method"),
                     alt.Tooltip("share:Q", title="Providers reviewed", format=".1%"),
                     alt.Tooltip("recall:Q", title="Recall", format=".0%")]).add_params(hover)
        rule = alt.Chart(cv).mark_rule(color="#b5b3ab").encode(x="share:Q").transform_filter(hover)
        st.altair_chart(styled(lines + rule + points, 400), width="stretch")
        st.caption("The grey line shows a random review. Hover over the chart for exact values.")

        st.subheader("Reviews needed")
        ef = effort(label_set)
        table = pd.DataFrame({"Method": ef["Method"]})
        for t, col in ((0.25, "To find 25%"), (0.5, "To find 50%"), (0.75, "To find 75%")):
            table[col] = [f"{v:,}  ({v / c.n:.0%})" for v in ef[t]]
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption(f"Number of reviews, with the share of all {c.n:,} providers in brackets.")

# ---------------------------------------------------------------- month by month
if tab_month is not None:
    with tab_month:
        st.subheader("Month by month")
        st.markdown(
            f"The risk lists were built from 2024 billing and stayed fixed. As exclusions were announced, this view "
            f"counts how many were already in the top {budget_label} of each list.")
        rp = replay(label_set, budget)
        months = list(rp["month"].dt.strftime("%b %Y"))
        if "month_idx" not in st.session_state or st.session_state.month_idx >= len(months):
            st.session_state.month_idx = len(months) - 1

        ctl1, ctl2 = st.columns([1, 6])
        play = ctl1.button("Play", width="stretch")
        picked = ctl2.select_slider("Month", months, value=months[st.session_state.month_idx],
                                    label_visibility="collapsed")
        st.session_state.month_idx = months.index(picked)

        tiles = st.empty()
        chart = st.empty()
        long = rp.melt(id_vars="month", value_vars=["Excluded so far", *data.SERIES.values(), data.RANDOM],
                       var_name="Series", value_name="Providers")
        colours = {"Excluded so far": "#3d3d3a", **data.COLOURS}
        scale = alt.Scale(domain=list(colours), range=list(colours.values()))

        def draw(i: int) -> None:
            row = rp.iloc[i]
            seen = int(row["Excluded so far"])
            with tiles.container():
                cols = st.columns(4)
                cols[0].metric(f"Excluded by {row['month']:%b %Y}", seen, border=True,
                               delta=f"{int(row['New this month'])} this month", delta_color="off",
                               delta_arrow="off")
                for col, label in zip(cols[1:], data.SERIES.values(), strict=True):
                    col.metric(f"{label} list", f"{int(row[label])} of {seen}", border=True,
                               help=f"Excluded providers already in the top {budget_label} of this list. A random "
                                    f"review of the same size would include about {row[data.RANDOM]:.1f}.")
            upto = long[long["month"] <= row["month"]]
            line = alt.Chart(upto).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=36, filled=True)).encode(
                x=alt.X("month:T", title=None, scale=alt.Scale(domain=[rp["month"].min(), rp["month"].max()]),
                        axis=alt.Axis(format="%b %Y", labelAngle=0, tickCount=8)),
                y=alt.Y("Providers:Q", title="Excluded providers (cumulative)",
                        scale=alt.Scale(domain=[0, int(rp["Excluded so far"].max()) + 2])),
                color=alt.Color("Series:N", scale=scale, sort=list(colours),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=[alt.Tooltip("month:T", format="%B %Y", title="Month"), "Series:N",
                         alt.Tooltip("Providers:Q", format=".1f")])
            chart.altair_chart(styled(line, 380), width="stretch")

        if play:
            for i in range(len(months)):
                draw(i)
                time.sleep(0.35)
            st.session_state.month_idx = len(months) - 1
        else:
            draw(st.session_state.month_idx)
        st.caption("The dark line is all exclusions to date. Each colored line counts the ones a method had already "
                   "placed within the review capacity. The gap between them is what a review team would have missed.")

# ---------------------------------------------------------------- methodology
with tab_how:
    st.subheader("Purpose")
    st.markdown(
        "The HHS Office of Inspector General (OIG) excludes providers from federal health care programs for fraud, "
        "patient abuse and other misconduct. This analysis tests whether a risk list built from one year of billing "
        "data would have pointed to the providers excluded in the following two years.")

    st.subheader("Data")
    st.markdown(
        """
- Billing comes from the public CMS summary of each provider's Medicare Part B activity (patients, services,
  payments and charges) for 2022 and 2024. CMS does not publish providers with fewer than 11 Medicare patients.
- Exclusions come from the OIG List of Excluded Individuals/Entities, including providers who were later
  reinstated.
- Exclusions are linked to billing records by National Provider Identifier (NPI). In a hand check of 50 random
  matches, all 50 were correct.
"""
    )

    st.subheader("Methods")
    st.markdown(
        """
| Method | Description |
|---|---|
| Trained model | A gradient-boosted model trained on 2022 billing and the exclusions of 2023–2024, then applied to 2024 billing. |
| Peer comparison | Scores how far a provider's billing ratios, such as services per patient, are from the norm for their specialty. It uses no exclusion data. |
| Highest payments | Ranks providers by total Medicare payment. Used as a simple benchmark. |
| Random review | The expected result of reviewing providers at random. |
"""
    )

    st.subheader("Safeguards")
    st.markdown(
        "All methods use only data available before 2025, and none were adjusted after the 2025–2026 exclusions were "
        "known. An automated check confirms this each time the results are built. If the check fails, the "
        "dashboard hides the results.")

    st.subheader("Limitations")
    st.markdown(
        """
- Exclusion is an imperfect stand-in for fraud. Many fraudulent providers are never excluded.
- The evaluation includes about 50 excluded providers, so small differences between methods may be due to chance.
- The data contains yearly totals for each provider, without individual claims.
"""
    )

# ---------------------------------------------------------------- technical details
with tab_appendix:
    st.subheader("Data checks")
    q1, q2 = st.columns(2)
    with q1.container(border=True):
        st.markdown(f"**Leakage check: {'Passed' if passed else 'Failed'}**")
        st.caption("Training uses 2022 billing and 2023–2024 exclusions; evaluation uses 2024 billing and 2025–2026 "
                   "exclusions. No provider is a positive case in both, and the inputs have not changed since the "
                   "check ran.")
    with q2.container(border=True):
        if quality:
            ci = (f" 95% confidence interval: {quality.ci_low:.1f}–{quality.ci_high:.1f}%."
                  if quality.ci_low is not None else "")
            st.markdown(f"**Match quality: {'Passed' if quality.passed else 'Failed'}**")
            st.caption(f"{quality.correct} of {quality.checked} sampled NPI matches confirmed by hand "
                       f"(required: 95%).{ci}")
        else:
            st.markdown("**Match quality: not available**")

    if passed:
        st.subheader("Evaluation metrics")
        st.dataframe(
            metrics(label_set).rename(columns={"Ranking": "Method"}), hide_index=True, width="stretch",
            column_config={
                "AUC": st.column_config.NumberColumn(format="%.3f"),
                "Recall @ top 1%": st.column_config.NumberColumn("Recall at 1%", format="%.3f"),
                "Recall @ top 5%": st.column_config.NumberColumn("Recall at 5%", format="%.3f"),
                "Caught in top 1%": st.column_config.NumberColumn("Hits at 1%", format="%g"),
                "Caught in top 5%": st.column_config.NumberColumn("Hits at 5%", format="%g"),
            })
        st.caption("Trained model: gradient-boosted trees (depth 3), chosen by repeated 5-fold cross-validation on "
                   "2022 data. Peer comparison: robust z-score (median and MAD within specialty) over five "
                   "log-transformed billing ratios. Tied scores place excluded providers last, and unscored providers "
                   "are ranked last. With about 50 positive cases, differences below about 0.08 AUC or 0.10 recall "
                   "cannot be distinguished. Bootstrap confidence intervals are in the evaluation report.")

    st.subheader("Pipeline outputs")
    ps = data.pipeline_status()
    ps["Present"] = ps["Present"].map({True: "Yes", False: "Missing"})
    st.dataframe(ps.rename(columns={"Step": "Stage", "Output": "Output file", "Present": "Available"}),
                 hide_index=True, width="stretch")
    st.caption("Built with `python run.py`. Rerun it after each monthly exclusion list update to refresh all figures.")

    left, right = st.columns(2)
    with left:
        st.subheader("Sources")
        if src_df.empty:
            st.info("No downloads recorded yet. Run `python run.py --only download`.")
        else:
            st.dataframe(src_df, hide_index=True, width="stretch",
                         column_config={"Size (MB)": st.column_config.NumberColumn(format="%.1f")})
    with right:
        st.subheader("Provider groups")
        summary = data.PROCESSED / "labels_summary.csv"
        if summary.exists():
            s = pd.read_csv(summary)
            s["Group"] = s["split"].map({"train": "Training (2022 billing)", "test": "Evaluation (2024 billing)"})
            s["Exclusion types"] = s["label_set"].map(LABEL_SETS)
            s["Rate"] = [one_in(p, n) for p, n in zip(s["positives"], s["eligible_providers"], strict=True)]
            st.dataframe(
                s[["Group", "Exclusion types", "eligible_providers", "prior_exclusions_removed", "positives",
                   "Rate"]].rename(columns={
                    "eligible_providers": "Providers", "prior_exclusions_removed": "Excluded before period",
                    "positives": "Excluded in period"}),
                hide_index=True, width="stretch")
        else:
            st.info("No provider groups yet. Run `python run.py --to labels`.")
