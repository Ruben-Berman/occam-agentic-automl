"""Occam chart: CV score vs complexity, with the one-SE threshold."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

LOSS_METRICS = {"rmse", "mae", "brier"}  # stored negated in `score`

CHOSEN = "#257de0"      # categorical slot 1 (reference palette, light)
OTHER = "#9c9c9c"       # neutral for non-chosen models
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#ececec"


def occam_chart(board: pd.DataFrame, selection: dict) -> alt.LayerChart:
    metric = selection.get("primary_metric") or "score"
    sign = -1 if metric in LOSS_METRICS else 1
    better = "lower" if sign == -1 else "higher"

    d = board.dropna(subset=["score"])
    base_row = d[d["model"] == "baseline"]
    d = d[d["model"] != "baseline"].copy()
    d["value"] = d["score"] * sign
    d["lo"], d["hi"] = d["value"] - d["se"], d["value"] + d["se"]
    d["role"] = ["Occam choice" if m == selection["chosen"] else "Other models" for m in d["model"]]
    # Nudge models that share a complexity rank so they don't overlap
    d["x"] = d["complexity"] + d.groupby("complexity").cumcount() * 0.18 \
        - d.groupby("complexity")["model"].transform("count").sub(1) * 0.09
    d["slot"] = d.groupby("complexity").cumcount()   # 0 = label left of dot, 1+ = right
    threshold = selection["threshold"]   # already in metric units

    x = alt.X("x:Q", title="Complexity rank (simpler on the left)",
              scale=alt.Scale(domain=[0.1, 6.9]), axis=alt.Axis(values=list(range(1, 7)), tickMinStep=1))
    y = alt.Y("value:Q", title=f"{metric.upper()} ({better} is better)", scale=alt.Scale(zero=False))
    color = alt.Color("role:N", scale=alt.Scale(domain=["Occam choice", "Other models"], range=[CHOSEN, OTHER]),
                      legend=alt.Legend(title=None, orient="top"))
    tooltip = [alt.Tooltip("model:N", title="Model"), alt.Tooltip("complexity:Q", title="Complexity"),
               alt.Tooltip("value:Q", title=metric.upper(), format=".4f"),
               alt.Tooltip("se:Q", title="Std error", format=".4f")]

    base = alt.Chart(d)
    bars = base.mark_rule(strokeWidth=2).encode(x=x, y="lo:Q", y2="hi:Q", color=color)
    dots = base.mark_circle(size=110, opacity=1, stroke="white", strokeWidth=2).encode(
        x=x, y=y, color=color, tooltip=tooltip)
    lab_l = base.transform_filter("datum.slot == 0").mark_text(align="right", dx=-9, dy=-9, fontSize=12,
                                                               color=TEXT).encode(x=x, y=y, text="model:N")
    lab_r = base.transform_filter("datum.slot > 0").mark_text(align="left", dx=9, dy=-9, fontSize=12,
                                                              color=TEXT).encode(x=x, y=y, text="model:N")

    # Threshold line; its label lives in the caption under the chart to avoid collisions
    rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(
        strokeDash=[5, 4], strokeWidth=1.5, color=TEXT_2).encode(y="t:Q")

    layers = rule + bars + dots + lab_l + lab_r
    if not base_row.empty:   # dotted line: the no-signal baseline
        b = pd.DataFrame({"b": [float(base_row.iloc[0]["score"]) * sign]})
        layers = alt.Chart(b).mark_rule(strokeDash=[2, 3], strokeWidth=1.5, color=OTHER).encode(y="b:Q") + layers

    return layers.properties(height=360).configure_axis(
        gridColor=GRID, domainColor=GRID, tickColor=GRID, labelColor=TEXT_2, titleColor=TEXT_2,
        labelFontSize=11, titleFontSize=12).configure_view(strokeWidth=0)


def shap_beeswarm(points: pd.DataFrame, order: list[str], unit: str) -> alt.Chart:
    """SHAP beeswarm: one row per feature, one dot per row explained.

    x = SHAP value (right raises the prediction), colour = the row's feature value
    (blue low, red high, grey for categorical).
    """
    d = points.copy()
    rng = np.random.default_rng(0)
    d["jitter"] = rng.uniform(-1, 1, len(d))
    d["value_pct"] = d["value_pct"].astype(float)
    color = alt.condition(
        "isValid(datum.value_pct)",
        alt.Color("value_pct:Q", scale=alt.Scale(domain=[0, 0.5, 1], range=["#2a78d6", "#d8d6cf", "#e34948"]),
                  legend=alt.Legend(title="Feature value", orient="top", gradientLength=120,
                                    labelExpr="datum.value == 0 ? 'low' : datum.value == 1 ? 'high' : ''",
                                    values=[0, 0.5, 1])),
        alt.value(OTHER))
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=TEXT_2, strokeWidth=1).encode(x="x:Q")
    dots = alt.Chart(d).mark_circle(size=28, opacity=0.85).encode(
        x=alt.X("shap:Q", title="SHAP value (change in probability)" if unit.startswith("probability")
                else "SHAP value (change in target)"),
        y=alt.Y("feature:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)),
        yOffset=alt.YOffset("jitter:Q", scale=alt.Scale(domain=[-1.4, 1.4])),
        color=color,
        tooltip=[alt.Tooltip("feature:N", title="Feature"), alt.Tooltip("value:N", title="Value"),
                 alt.Tooltip("shap:Q", title="SHAP", format=".4f")])
    return (zero + dots).properties(height=42 * len(order)).configure_axis(
        gridColor=GRID, domainColor=GRID, tickColor=GRID, labelColor=TEXT_2, titleColor=TEXT_2,
        labelFontSize=11, titleFontSize=12).configure_view(strokeWidth=0).configure_legend(
        labelColor=TEXT_2, titleColor=TEXT_2)
