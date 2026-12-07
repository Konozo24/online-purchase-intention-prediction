"""Page 2: score one session with a trained model and decide whether to send an offer."""

import math
import random

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app_pages.common import best_models, load_data, load_model, model_label
from src.features import FEATURES, RAW_FEATURES, add_derived_features

MONTHS = {
    "Feb": "February",
    "Mar": "March",
    "May": "May",
    "June": "June",
    "Jul": "July",
    "Aug": "August",
    "Sep": "September",
    "Oct": "October",
    "Nov": "November",
    "Dec": "December",
}  # no Jan or Apr in the data
VISITORS = {"Returning_Visitor": "Returning", "New_Visitor": "New", "Other": "Other"}
PAGES = [  # (column, count label, time label)
    ("Administrative", "Account pages", "Time on account pages (min)"),
    ("Informational", "Info pages", "Time on info pages (min)"),
    ("ProductRelated", "Product pages", "Time on product pages (min)"),
]
# Shown in friendlier units than the dataset stores: model value = shown value * factor
UNITS = {
    "Administrative_Duration": 60,
    "Informational_Duration": 60,
    "ProductRelated_Duration": 60,  # minutes
    "BounceRates": 0.01,
    "ExitRates": 0.01,
}  # percent
BUY, NO_BUY = "#E69F00", "#0072B2"  # Okabe-Ito orange / blue, the app's "Bought" / "Did not buy" colours
LABELS = {
    "Administrative": "Account pages",
    "Administrative_Duration": "Time on account pages",
    "Informational": "Info pages",
    "Informational_Duration": "Time on info pages",
    "ProductRelated": "Product pages",
    "ProductRelated_Duration": "Time on products",
    "BounceRates": "Bounce rate",
    "ExitRates": "Exit rate",
    "PageValues": "Page value",
    "SpecialDay": "Special day",
    "Weekend": "Weekend",
    "Month": "Month",
    "VisitorType": "Visitor type",
}

*_, X_test, y_test = load_data()

# Visitor profiles: each button loads a random *real* test session from its pool, so inputs stay realistic and the
# true outcome is known. An empty pool falls back to all sessions.
PROFILES = {
    "Serious buyer": (":material/shopping_bag:", (y_test == 1) & (X_test.PageValues > 20)),
    "Window shopper": (
        ":material/visibility:",
        (y_test == 0) & (X_test.ProductRelated >= 30) & (X_test.PageValues == 0),
    ),
    "Quick bouncer": (":material/logout:", X_test.BounceRates >= 0.1),
    "Random": (":material/shuffle:", pd.Series(True, index=X_test.index)),
}


def slider_max(col):
    """Largest value in the test data, in the units shown on screen, so every loaded session fits the slider."""
    top = X_test[col].max() / UNITS.get(col, 1)
    return int(top) if pd.api.types.is_integer_dtype(X_test[col]) else float(math.ceil(top))


def load_session(profile="Random"):
    pool = np.flatnonzero(PROFILES[profile][1].to_numpy()) if profile in PROFILES else []
    st.session_state.idx = int(random.choice(pool)) if len(pool) else random.randrange(len(X_test))
    st.session_state.profile = profile
    s = X_test.iloc[[st.session_state.idx]].to_dict("records")[0]  # plain Python values, not numpy scalars
    st.session_state.update(
        s,
        SpecialDay=round(s["SpecialDay"] * 20) / 20,
        Weekend=bool(s["Weekend"]),
        **{f"{c}_shown": round(s[c] / f, 2) for c, f in UNITS.items()},
    )
    st.session_state.loaded = input_values()  # to tell later whether the inputs are still this real session


def input_values():
    """The inputs as the widgets hold them (durations in on-screen units)."""
    keys = [f"{c}_shown" if c in UNITS else c for c in RAW_FEATURES]
    return {k: st.session_state.get(k) for k in keys}


@st.cache_data
def typical_visitor():
    """A typical session: the median of each number and the most common month / visitor type / weekend value."""
    X, *_ = load_data()
    numeric = [c for c in RAW_FEATURES if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
    return {c: X[c].median() if c in numeric else X[c].mode()[0] for c in RAW_FEATURES}


def drivers(session):
    """How much each input moves the model: the score now minus the score with only that input reset to a typical
    visitor's value (one predict call). Positive = this input makes buying more likely than for a typical visitor."""
    typical = typical_visitor()
    copies = pd.concat([session.assign(**{c: typical[c]}) for c in RAW_FEATURES], ignore_index=True)
    X_reset = add_derived_features(copies.astype(session.dtypes.to_dict()))[FEATURES]
    new = model.predict_proba(X_reset)[:, 1] if has_probability else model.decision_function(X_reset)
    return pd.DataFrame({"Input": [LABELS[c] for c in RAW_FEATURES], "effect": p - new})


# Candidate actions: (how to do it, the change it should bring), one per behaviour a business can act on directly.
# Page value, month, weekend, visitor type and special day are left out: nobody can change those directly.
NUDGES = {
    "Keep them from exiting": ("Exit-intent offer or a cart reminder.", {"ExitRates": -0.02}),
    "Better landing page": ("A faster, clearer first page so fewer leave at once.", {"BounceRates": -0.02}),
    "Recommend more products": (
        "Show similar items and “others also bought”.",
        {"ProductRelated": 10, "ProductRelated_Duration": 300},
    ),
    "Prompt login / wishlist": (
        "Invite them to sign in or save items for later.",
        {"Administrative": 2, "Administrative_Duration": 60},
    ),
    "Clearer shipping & returns info": (
        "Put delivery costs and the returns policy where they shop.",
        {"Informational": 2, "Informational_Duration": 60},
    ),
}
# How each change is described on screen: (name, divide the stored value by this, unit)
CHANGE_TEXT = {
    "ExitRates": ("exit rate", 0.01, "%"),
    "BounceRates": ("bounce rate", 0.01, "%"),
    "ProductRelated": ("product pages", 1, ""),
    "ProductRelated_Duration": ("time on products", 60, " min"),
    "Administrative": ("account pages", 1, ""),
    "Administrative_Duration": ("time on account pages", 60, " min"),
    "Informational": ("info pages", 1, ""),
    "Informational_Duration": ("time on info pages", 60, " min"),
}


def top_steps(session, n=3, include_all=False):
    """Score the session once per action (one predict call) and return up to n that raise the score, best first."""
    copies, rows = [], []
    for step, (how, changes) in NUDGES.items():
        copy = session.copy()
        parts, new_values = [], {}
        for col, delta in changes.items():
            if pd.api.types.is_integer_dtype(session[col]):
                delta = int(delta)
            upper = 0.2 if col in ("BounceRates", "ExitRates") else None  # rates are capped at 0.2 in the data
            copy[col] = (copy[col] + delta).clip(lower=0, upper=upper)
            label, factor, unit = CHANGE_TEXT[col]
            fmt = ".0f" if pd.api.types.is_integer_dtype(session[col]) else ".1f"
            before, after = session[col].iloc[0] / factor, copy[col].iloc[0] / factor
            parts.append(f"{label} {before:{fmt}}{unit} → {after:{fmt}}{unit}")
            new_values[col] = copy[col].iloc[0].item()  # plain Python value, for the Apply button
        copies.append(copy)
        rows.append({"Step": step, "how": how, "Change": ", ".join(parts), "new_values": new_values})
    X_steps = add_derived_features(pd.concat(copies, ignore_index=True))[FEATURES]
    new = model.predict_proba(X_steps)[:, 1] if has_probability else model.decision_function(X_steps)
    out = pd.DataFrame(rows).assign(new=new, gain=new - p)
    if include_all:
        return out.sort_values("gain", ascending=False)
    return out[out.gain >= 0.005].nlargest(n, "gain")  # original recommendation filter


def apply_step(new_values):
    """Set every input an action changes, exactly as simulated (the sliders store some in on-screen units)."""
    for col, value in new_values.items():
        if col in UNITS:
            st.session_state[f"{col}_shown"] = min(round(value / UNITS[col], 2), slider_max(col))
        else:
            st.session_state[col] = min(value, slider_max(col))


SVM_SPAN = 3  # shortcut: SVM scores further than this from the cut-off pin the needle at the end of the dial


def gauge(value, cutoff, svm=False):
    """Speedometer: blue zone below the model's cut-off, orange above, and a needle that takes the colour of the zone
    it points at; the needle and the value animate on change. A probability is drawn on 0-100%. An SVM score has no
    fixed range, so its dial runs from cut-off - SVM_SPAN to cut-off + SVM_SPAN: the cut-off sits straight up and the
    needle leans towards the side the visitor is on."""
    lo, hi = (cutoff - SVM_SPAN, cutoff + SVM_SPAN) if svm else (0.0, 1.0)
    position = float(np.clip((value - lo) / (hi - lo), 0, 1)) * 100
    colour = BUY if value >= cutoff else NO_BUY
    grey = "#999"
    if svm:
        text, name = ("Buyer side" if value >= cutoff else "Non-buyer side"), f"score {value:.2f}, cut-off {cutoff:.2f}"
    else:
        text, name = "{value}%", "chance of buying"
    return {
        "series": [
            {
                "type": "gauge",
                "min": 0,
                "max": 100,
                "startAngle": 210,
                "endAngle": -30,
                "radius": "92%",
                "splitNumber": 10,
                "axisLine": {"lineStyle": {"width": 16, "color": [[(cutoff - lo) / (hi - lo), NO_BUY], [1, BUY]]}},
                # tapered needle (the shape from the ECharts gauge examples)
                "pointer": {
                    "icon": "path://M2090.36389,615.30999 L2090.36389,615.30999 "
                    "C2091.48372,615.30999 2092.40383,616.194028 2092.44859,617.312956 "
                    "L2096.90698,728.755929 C2097.05155,732.369577 2094.2393,735.416212 "
                    "2090.62566,735.56078 C2090.53845,735.564269 2090.45117,735.566014 2090.36389,735.566014 "
                    "L2090.36389,735.566014 C2086.74736,735.566014 2083.81557,732.63423 2083.81557,729.017692 "
                    "C2083.81557,728.930412 2083.81732,728.84314 2083.82081,728.755929 L2088.2792,617.312956 "
                    "C2088.32396,616.194028 2089.24407,615.30999 2090.36389,615.30999 Z",
                    "length": "72%",
                    "width": 10,
                    "offsetCenter": [0, "6%"],
                    "itemStyle": {"color": colour},
                },
                "anchor": {
                    "show": True,
                    "showAbove": True,
                    "size": 18,
                    "itemStyle": {"color": "#fff", "borderColor": colour, "borderWidth": 5},
                },
                "axisTick": {"distance": 4, "length": 6, "splitNumber": 5, "lineStyle": {"color": grey, "width": 1}},
                "splitLine": {"distance": 4, "length": 12, "lineStyle": {"color": grey, "width": 2}},
                # 0-100 labels mean nothing on the SVM dial
                "axisLabel": {"show": not svm, "distance": 22, "fontSize": 11, "color": grey},
                "title": {"offsetCenter": [0, "72%"], "fontSize": 14, "color": grey},
                "detail": {
                    "valueAnimation": True,
                    "formatter": text,
                    "fontSize": 24 if svm else 34,
                    "fontWeight": "bold",
                    "offsetCenter": [0, "45%"],
                    "color": colour,
                },
                "data": [{"value": round(position, 1), "name": name}],
            }
        ],
        "animationDuration": 900,
        "animationDurationUpdate": 900,
    }


saved = best_models()  # one model per member, their best tier; the overall best model first
if not saved:
    st.error("No trained model found. Run `python -m src.train` first.", icon=":material/error:")
    st.stop()
if "idx" not in st.session_state:
    load_session()

if st.session_state.get("model") not in saved:  # e.g. a model picked before, which is no longer best
    st.session_state.model = saved[0]

heading, picker = st.columns([3, 1], vertical_alignment="bottom")  # top bar: title left, model picker right
with heading:
    st.title("Will this visitor buy?", anchor=False)
    st.caption("Pick a visitor profile or change the inputs; the prediction updates instantly.")
name = picker.selectbox(
    "Model",
    saved,
    format_func=lambda n: model_label(n) + (" (best)" if n == saved[0] else ""),
    key="model",
    help="Each member's best model (lowest test cost: 5 × missed buyers + wasted offers).",
)
model = load_model(name)
has_probability = hasattr(model, "predict_proba")
cutoff = float(model.best_threshold_)

with st.container(horizontal=True):  # above both columns, so their first cards start level
    for profile, (icon, _) in PROFILES.items():
        st.button(
            profile,
            icon=icon,
            on_click=load_session,
            args=(profile,),
            type="primary" if st.session_state.get("profile") == profile else "secondary",
            key=f"profile_{profile}",
        )

form, result = st.columns([3, 2], gap="large")

with form, st.container(border=True):
    st.subheader(":material/web: Pages viewed", anchor=False)
    for col, label, time_label in PAGES:
        a, b = st.columns(2)
        a.number_input(label, min_value=0, max_value=slider_max(col), step=1, key=col)  # a count: type it, +/- 1
        duration = f"{col}_Duration"
        b.slider(
            time_label,
            0.0,
            slider_max(duration),
            step=0.5,
            format="%.1f",
            key=f"{duration}_shown",
            help="Minutes spent on these pages in the session.",
        )

with form, st.container(border=True):
    st.subheader(":material/insights: Engagement", anchor=False)
    st.slider(
        "Page value",
        0.0,
        slider_max("PageValues"),
        step=0.5,
        format="%.1f",
        key="PageValues",
        help="Average value of the pages viewed, based on past sessions that ended in a purchase.",
    )
    a, b = st.columns(2)
    a.slider(
        "Bounce rate (%)",
        0.0,
        slider_max("BounceRates"),
        step=0.1,
        format="%.1f",
        key="BounceRates_shown",
        help="Share of visitors who left after viewing only the page they landed on.",
    )
    b.slider(
        "Exit rate (%)",
        0.0,
        slider_max("ExitRates"),
        step=0.1,
        format="%.1f",
        key="ExitRates_shown",
        help="Share of views of these pages that were the last in a session.",
    )

with form, st.container(border=True):
    st.subheader(":material/event: Visit", anchor=False)
    st.segmented_control("Visitor", list(VISITORS), format_func=VISITORS.get, key="VisitorType", required=True)
    a, b = st.columns(2, vertical_alignment="bottom")
    a.selectbox("Month", list(MONTHS), format_func=MONTHS.get, key="Month")
    b.toggle("Weekend", key="Weekend")
    st.slider(
        "Closeness to a special day",
        0.0,
        1.0,
        step=0.05,
        key="SpecialDay",
        help="0 = no special day nearby, 1 = on the day itself (e.g. Valentine's or Mother's Day).",
    )

shown = {c: st.session_state[f"{c}_shown"] * f for c, f in UNITS.items()}
session = pd.DataFrame([{k: shown.get(k, st.session_state.get(k)) for k in RAW_FEATURES}])
session = session.astype(X_test[RAW_FEATURES].dtypes.to_dict())
X_input = add_derived_features(session)[FEATURES]
p = float(model.predict_proba(X_input)[0, 1] if has_probability else model.decision_function(X_input)[0])
prediction = int(model.predict(X_input)[0])  # uses the model's own cost-tuned cut-off
is_svm = name.startswith("m2_")


# SVM has a simpler prediction display; all other families retain their original gauge.
with result, st.container(border=True):
    st.caption(f":material/model_training: {model_label(name)}")
    if is_svm:
        st.subheader("Purchase prediction", anchor=False)
        a, b = st.columns(2)
        if has_probability:
            a.metric("Estimated purchase probability", f"{p:.1%}")
            b.metric("Decision threshold", f"{cutoff:.2%}")
            st.progress(float(np.clip(p, 0, 1)))
            st.caption("Estimated probability, not a guarantee that this visitor will purchase.")
        else:
            a.metric("Decision score", f"{p:+.3f}")
            b.metric("Decision threshold", f"{cutoff:+.3f}")
            st.caption("This saved SVM returns a decision score, not a probability.")
    elif has_probability:
        st.echarts_chart(gauge(p, cutoff), height=300, alt=f"Gauge: {p:.0%} chance of buying")
        st.caption(f"Orange zone starts at the model's cut-off ({cutoff:.0%}).")
    else:
        side = "buyer" if p >= cutoff else "non-buyer"
        st.echarts_chart(gauge(p, cutoff, svm=True), height=300, alt=f"Gauge: SVM score leans to the {side} side")
        st.caption("The SVM rates visitors on a scale, not a percentage. Straight up = its cut-off.")

with result, st.container(border=True):
    st.subheader(":material/lightbulb: Recommended action", anchor=False)
    # Preserve the original model decision, not a new marketing policy.
    if prediction == 1:
        st.success(
            ("The visitor exceeds the cost-optimised decision threshold. "
             "Under the project's classification-cost rule, send the offer.")
            if is_svm else "Above the cut-off: a missed buyer would cost more than a wasted offer.",
            title="Send the offer",
            icon=":material/campaign:",
        )
    else:
        st.info(
            ("The visitor is below the cost-optimised decision threshold. "
             "Under the project's classification-cost rule, do not send an offer.")
            if is_svm else "Below the cut-off: the offer is more likely to be wasted than to win a buyer.",
            title="Don't send an offer",
            icon=":material/do_not_disturb_on:",
        )

    if is_svm:
        st.markdown("**Additional what-if analysis**")
        all_steps = top_steps(session, include_all=True)
        steps = all_steps[all_steps.gain >= 0.005].nlargest(3, "gain")
        if steps.empty:
            minimum = "0.5 percentage points" if has_probability else "0.005 score units"
            st.info(f"No tested change increases the predicted score by at least {minimum}. "
                    "The offer recommendation above is unchanged.")
        else:
            unit = 100 if has_probability else 1
            gain_label = "percentage points" if has_probability else "score units"
            for i, s in enumerate(steps.itertuples(), 1):
                text, button = st.columns([5, 1], vertical_alignment="center")
                text.markdown(f"{i}. **{s.Step}**: +{s.gain * unit:.2f} {gain_label}")
                text.caption(f"{s.how} ({s.Change})")
                button.button(
                    "Apply", key=f"apply_{s.Step}", on_click=apply_step,
                    args=(s.new_values,), help="Apply the simulated input change",
                )
        st.caption("What-if results describe model responses to hypothetical input changes, "
                   "not proven effects of promotions on real purchases.")
        with st.expander("See all tested changes"):
            d = all_steps[["Step", "Change", "new", "gain"]].copy()
            if has_probability:
                d["gain"] *= 100
            st.dataframe(
                d, hide_index=True,
                column_config={
                    "Step": "Action",
                    "Change": "Simulated input change",
                    "new": st.column_config.NumberColumn(
                        "Estimated probability" if has_probability else "New score",
                        format="percent" if has_probability else "%.4f",
                    ),
                    "gain": st.column_config.NumberColumn(
                        "Change (percentage points)" if has_probability else "Score change",
                        format="%+.3f",
                    ),
                },
            )
    else:
        st.markdown("**What would raise the chance most**")
        steps = top_steps(session)
        if steps.empty:
            st.markdown(":material/info: None of the actions raises the chance for this visitor.")
        else:
            # probability changes in % points; SVM score changes are small, so two decimals
            unit, gain_unit, gain_fmt = (100, "pts", "+.1f") if has_probability else (1, "score", "+.2f")
            for i, s in enumerate(steps.itertuples(), 1):
                flips = " · **flips to send**" if p < cutoff <= s.new else ""
                text, button = st.columns([5, 1], vertical_alignment="center")
                text.markdown(
                    f"{i}. **{s.Step}** :green[{s.gain * unit:{gain_fmt}} {gain_unit}]{flips}  \n   {s.how} ({s.Change})"
                )
                button.button(
                    "Apply",
                    key=f"apply_{s.Step}",
                    on_click=apply_step,
                    args=(s.new_values,),
                    help="Change the inputs exactly as described",
                )
            st.caption("Ranked by how the model responds to each change.")


# Under the inputs, so the right column keeps the decision and the other models' views together
with form, st.container(border=True):
    st.subheader(":material/query_stats: What drives this prediction", anchor=False)
    unit = 100 if has_probability else 1  # probability changes in percentage points
    effects = drivers(session).assign(shown=lambda d: d.effect * unit)
    # Every input that moves the prediction at all, even slightly: near 0% or 100% the MLP's curve is flat, so most
    # inputs move it by under half a point and hiding them left a single bar
    effects = effects[effects.shown.abs() > 0].sort_values("shown", key=abs, ascending=False)
    if is_svm:
        effects = effects.head(5)
    if effects.empty:
        st.info(
            "No single input changes this prediction compared with a typical visitor.",
            icon=":material/info:",
        )
    else:
        effects["Effect"] = np.where(effects.shown > 0, "Raises", "Lowers")
        st.altair_chart(
            alt.Chart(effects)
            .mark_bar()
            .encode(
                x=alt.X("shown:Q", title="Effect on chance of buying (pts)" if has_probability else "Effect on score"),
                y=alt.Y("Input:N", title=None, sort=list(effects.Input)),  # biggest effect on top
                color=alt.Color(
                    "Effect:N", scale=alt.Scale(domain=["Raises", "Lowers"], range=[BUY, NO_BUY]), legend=None
                ),
                tooltip=["Input", alt.Tooltip("shown:Q", format="+.2f", title="Effect")],
            ),
            alt="How much each input raises or lowers this visitor's chance of buying, biggest first",
        )
    st.caption(
        "Each bar: how the prediction changes because this input differs from a typical visitor's. "
        "Inputs interact, so the bars don't add up exactly to the score."
    )

with result, st.container(border=True):
    st.subheader(":material/compare_arrows: What the other models say", anchor=False)
    # The true outcome is known only while the inputs are still the loaded test session, untouched
    real = st.session_state.get("loaded") == input_values()
    bought = bool(y_test.iloc[st.session_state.idx]) if real else None
    if real:
        st.markdown(f"Actual outcome of this real test visitor: **{'Bought' if bought else 'Did not buy'}**")
    others = [n for n in saved if n != name]  # each other member's best model, scored on the same visitor
    sends = 0
    for other in others:
        m = load_model(other)
        if hasattr(m, "predict_proba"):
            score = f"{m.predict_proba(X_input)[0, 1]:.0%} chance, cut-off {m.best_threshold_:.0%}"
        else:  # SVM: a score, not a probability
            score = f"score {m.decision_function(X_input)[0]:+.2f}, cut-off {m.best_threshold_:+.2f}"
        send = int(m.predict(X_input)[0]) == 1
        sends += send
        verdict = ":green[**Send the offer**]" if send else ":gray[**Don't send**]"
        if real:
            mark = " :green[:material/check_circle: correct]" if send == bought else " :red[:material/cancel: wrong]"
        else:
            mark = ""
        st.markdown(f"**{model_label(other)}**  \n{verdict} ({score}){mark}")
    st.caption(
        f"{sends} of {len(others)} other models would send the offer. Each model uses its own cut-off, tuned on the "
        "validation set, so the same visitor can fall on different sides. "
        + (
            "One visitor is an example, not proof: the Compare page scores the models on 30,000."
            if real
            else "Load a visitor profile and leave the inputs as they are to see the real outcome."
        )
    )
