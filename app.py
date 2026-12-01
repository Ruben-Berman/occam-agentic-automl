"""Occam UI. Run with: streamlit run app.py"""
import io
import json
import os
import re

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from sklearn.datasets import load_breast_cancer, load_diabetes

load_dotenv()
from occam import agents  # noqa: E402  (after load_dotenv so env vars are set)
from occam.charts import occam_chart, shap_beeswarm  # noqa: E402
from occam.orchestrator import run  # noqa: E402

st.set_page_config(page_title="Occam", page_icon="🪒", layout="centered")

AVATARS = {"Profiler": "🔎", "Strategist": "🧭", "Modeler": "⚙️", "Critic": "🧐",
           "Occam rule": "🪒", "Explainer": "🔬", "Judge": "⚖️", "System": "⚠️"}

# ---------- state ----------
ss = st.session_state
ss.setdefault("feed", [])          # list of (event, payload) from the last run
ss.setdefault("uploader_key", 0)   # bump to clear the drop zone


def clear():
    ss.feed = []
    ss.uploader_key += 1
    ss.pop("demo", None)


# ---------- sidebar ----------
with st.sidebar:
    st.header("Settings")
    llm_ok = agents.llm_available()
    use_llm = st.toggle("Claude agents", value=llm_ok, disabled=not llm_ok,
                        help="Run `claude setup-token` and set CLAUDE_CODE_OAUTH_TOKEN in .env")
    profile = st.selectbox("Model profile", list(agents.PROFILES), index=list(agents.PROFILES).index(
        agents.profile_name()), disabled=not use_llm)
    os.environ["OCCAM_PROFILE"] = profile
    if use_llm:
        st.caption(" · ".join(f"{a}: {agents.model_for(a).replace('claude-', '')}" for a in agents.PROFILES[profile]))
    drop_dupes = st.toggle("Drop duplicate rows", value=True)
    do_shap = st.toggle("SHAP beeswarm", value=True, help="Explain the chosen model (adds up to a minute)")
    use_cache = st.toggle("Use cache", value=True, help="Reuse saved agent answers for identical inputs")

# ---------- header ----------
st.title("Occam")
st.caption("A team of AI agents picks the simplest model that is good enough.")

# ---------- data ----------
file = st.file_uploader("Drag and drop a CSV", type="csv", key=f"up_{ss.uploader_key}")
demo = st.selectbox("Or try a demo dataset", ["None", "Diabetes (regression)", "Breast cancer (classification)"],
                    key="demo")

def load_csv(raw: bytes) -> tuple[pd.DataFrame, str]:
    """Read a CSV whatever its regional format: detects the separator (, ; tab |),
    decimal commas (0,57) and non-UTF-8 encodings. Returns the frame and a note."""
    for enc in ("utf-8-sig", "latin-1"):
        try:
            text = raw[:50_000].decode(enc)
            break
        except UnicodeDecodeError:
            continue
    header = text.splitlines()[0] if text else ""
    sep = max([",", ";", "\t", "|"], key=header.count)
    decimal = "," if sep != "," and re.search(r"\d,\d", text) else "."
    df = pd.read_csv(io.BytesIO(raw), sep=sep, decimal=decimal, encoding=enc)
    df.columns = [str(c).strip() for c in df.columns]          # stray spaces in headers
    note = "" if (sep, decimal) == (",", ".") else \
        f"Detected '{'tab' if sep == chr(9) else sep}' separator and '{decimal}' decimals."
    return df, note


df = None
if file is not None:
    try:
        df, note = load_csv(file.getvalue())
        if note:
            st.caption(note)
    except Exception as exc:
        st.error(f"Could not read this CSV: {exc}")
elif demo != "None":
    df = (load_diabetes if demo.startswith("Diabetes") else load_breast_cancer)(as_frame=True).frame

if df is not None:
    st.caption(f"{df.shape[0]:,} rows × {df.shape[1]} columns")
    st.dataframe(df.head(), width="stretch", hide_index=True)
    target = st.selectbox("Target column", df.columns, index=len(df.columns) - 1)

c1, c2, _ = st.columns([1, 1, 3])
run_clicked = c1.button("Run", type="primary", disabled=df is None, width="stretch")
c2.button("Clear", on_click=clear, width="stretch")


# ---------- feed rendering ----------
def say(who: str, body):
    with st.chat_message(who, avatar=AVATARS[who]):
        st.markdown(f"**{who}**")
        body()


def render(event: str, p):
    err = p.get("agent_error") if isinstance(p, dict) else None
    if err:
        say("System", lambda: st.warning(f"Agent fell back to offline mode. {err}"))

    if event == "profile":
        def body():
            task = p["task"]
            bits = [f"This is a **{task}** problem with **{p['n_rows']:,} rows** and **{p['n_features']} features** "
                    f"(n/p = {p['n_over_p']})."]
            if task == "classification":
                bits.append(f"Minority class is {p['minority_class_pct']}%"
                            + (", so it is **imbalanced**." if p.get("imbalanced") else "."))
            if p.get("max_feature_corr", 0) > 0.8:
                bits.append(f"Strong collinearity (max |r| = {p['max_feature_corr']}).")
            if p.get("n_duplicate_rows"):
                bits.append(f"Found **{p['n_duplicate_rows']:,} duplicate rows**"
                            + (", dropped before CV." if p.get("duplicates_dropped") else ", kept."))
            if p.get("nonlinearity_gap", 0) > 0.05:
                bits.append("Signs of nonlinearity.")
            if p.get("target_skew", 0) > 1:
                bits.append(f"Target is right-skewed ({p['target_skew']}).")
            if p.get("id_like_columns"):
                bits.append(f"ID-like columns: {', '.join(p['id_like_columns'])}.")
            if p.get("top_features_auc"):
                name, auc = next(iter(p["top_features_auc"].items()))
                bits.append(f"Strongest single feature: {name} (AUC {auc}).")
            st.write(" ".join(bits))
            with st.expander("Full profile"):
                st.json(p)
        say("Profiler", body)

    elif event == "shortlist":
        def body():
            st.write(p["data_summary"])
            ap = p.get("applied", {})
            if ap.get("drop_columns"):
                st.markdown(f"**Dropped columns:** {', '.join(ap['drop_columns'])}"
                            + (f", {p['drop_reason']}" if p.get("drop_reason") else ""))
            if ap.get("target_transform") == "log":
                st.markdown("**Target transform:** log" + (f", {p['transform_reason']}" if p.get("transform_reason") else ""))
            for n in p.get("notes", []):
                st.caption(n)
            if all(m["reason"] == "offline default" for m in p["models"]):
                st.write(", ".join(f"**{m['name']}**" for m in p["models"]))
                return
            st.markdown("\n".join(f"- **{m['name']}**: {m['reason']}" for m in p["models"]))
        say("Strategist", body)

    elif event == "leaderboard":
        def body():
            ok = p.dropna(subset=["score"]) if "score" in p else p
            log = " on a log-transformed target" if p.attrs.get("target_transform") == "log" else ""
            st.write(f"Cross-validated **{len(ok)}** models with {p.attrs.get('cv', '5 folds')}{log}.")
            failed = p[p["error"].notna()] if "error" in p else []
            for _, r in (failed.iterrows() if len(failed) else []):
                st.caption(f"{r['model']} failed: {r['error']}")
        say("Modeler", body)

    elif event == "critique":
        def body():
            if p.get("skipped"):
                st.write("Skipped (agents off).")
                return
            st.write("Looks sound, I accept the results." if p["verdict"] == "accept"
                     else "I want more evidence before we decide.")
            for c in p["concerns"]:
                st.markdown(f"- {c}")
            if p.get("tested_extra"):
                st.write(f"Extra models tested: {', '.join(p['tested_extra'])}")
        say("Critic", body)

    elif event == "selection":
        sel, board = p

        def body():
            if not sel.get("signal", True):
                st.warning(f"**No detectable signal.** The chosen model ({sel['chosen']}) differs from the chance "
                           f"baseline by {sel['signal_gap']:+.4f} ± {sel['signal_gap_se']:.4f} (paired SE), which is not "
                           "a reliable improvement. "
                           "Treat the choice below as meaningless until the features are improved.")
            if sel["chosen"] == sel["best_model"]:
                st.write(f"**{sel['chosen']}** has the best score and is also the simplest eligible model.")
            else:
                st.write(f"**{sel['best_model']}** scored best, but **{sel['chosen']}** is within one standard "
                         f"error and simpler, so Occam picks **{sel['chosen']}**.")
            st.altair_chart(occam_chart(board, sel), width="stretch")
            st.caption("Dots are mean CV scores, bars are ±1 standard error. Any model on the better side of the dashed "
                       "one-SE line is as good as the best, so Occam takes the simplest of those. "
                       "The dotted grey line is the no-signal baseline.")
            with st.expander("Leaderboard"):
                cols = [c for c in board.columns if c not in ("score", "error", "fold_scores")]
                st.dataframe(board[cols], width="stretch", hide_index=True)
        say("Occam rule", body)

    elif event == "explain":
        def body():
            if "skipped" in p:
                st.caption(p["skipped"])
                return
            st.write(f"SHAP values for **{p['model']}** on {p['n_rows']} sample rows, in {p['unit']}.")
            if p.get("sample_note"):
                st.caption(p["sample_note"])
            st.altair_chart(shap_beeswarm(p["points"], p["order"], p["unit"]), width="stretch")
            st.caption("Each dot is one row. Position: right pushes the prediction up, left pushes it down. "
                       "Colour: that row's value of the feature (blue low, red high, grey categorical). "
                       "SHAP explains the model, not causation.")
        say("Explainer", body)

    elif event == "report":
        def body():
            st.markdown(f"#### {p['headline']}")
            st.write(p["why_this_model"])
            st.markdown(f"**Trade-off:** {p['trade_off']}")
            if p["caveats"]:
                st.markdown("**Caveats**\n" + "\n".join(f"- {c}" for c in p["caveats"]))
            if not p.get("agrees_with_rule", True):
                st.info("The Judge disagrees with the rule, see caveats.")
        say("Judge", body)


# ---------- transcript (for copy / download) ----------
def transcript(feed) -> str:
    """Plain-text version of everything the agents said."""
    out = []
    for event, p in feed:
        if isinstance(p, dict) and p.get("agent_error"):
            out.append(f"SYSTEM: agent fell back to offline mode. {p['agent_error']}")
        if event == "profile":
            lean = {k: v for k, v in p.items() if k != "columns"}
            out.append("## Profiler\n" + json.dumps(lean, indent=2, default=str))
        elif event == "shortlist":
            lines = ["## Strategist", p["data_summary"]]
            ap = p.get("applied", {})
            lines.append(f"Dropped columns: {ap.get('drop_columns') or 'none'}"
                         + (f" ({p['drop_reason']})" if p.get("drop_reason") else ""))
            lines.append(f"Target transform: {ap.get('target_transform', 'none')}"
                         + (f" ({p['transform_reason']})" if p.get("transform_reason") else ""))
            lines += [f"Note: {n}" for n in p.get("notes", [])]
            lines += [f"- {m['name']}: {m['reason']}" for m in p["models"]]
            out.append("\n".join(lines))
        elif event == "leaderboard":
            out.append(f"## Modeler\nCross-validated with {p.attrs.get('cv')}, "
                       f"target transform: {p.attrs.get('target_transform', 'none')}.")
        elif event == "critique":
            lines = ["## Critic", f"Verdict: {p.get('verdict')}"]
            lines += [f"- {c}" for c in p.get("concerns", [])]
            if p.get("tested_extra"):
                lines.append(f"Extra models tested: {', '.join(p['tested_extra'])}")
            out.append("\n".join(lines))
        elif event == "selection":
            sel, board = p
            cols = [c for c in board.columns if c not in ("score", "error", "fold_scores")]
            sig = ("Signal: yes" if sel.get("signal", True) else "Signal: NO DETECTABLE SIGNAL")
            if "signal_gap" in sel:
                sig += f" (chosen model beats baseline by {sel['signal_gap']:.4f} ± {sel['signal_gap_se']:.4f})"
            out.append("## Occam rule\n" + sig + "\n"
                       f"Best: {sel['best_model']}, chosen: {sel['chosen']}, eligible: {', '.join(sel['eligible'])}\n\n"
                       + board[cols].round(4).to_string(index=False))
        elif event == "explain":
            if "skipped" in p:
                out.append(f"## Explainer\n{p['skipped']}")
            else:
                lines = [f"## Explainer\nSHAP for {p['model']} on {p['n_rows']} rows ({p['unit']})."]
                if p.get("sample_note"):
                    lines.append(p["sample_note"])
                lines.append("Top features by mean |SHAP|:")
                lines += [f"- {s['feature']}: {s['mean_abs_shap']}" + (f", {s['direction']}" if s['direction'] else "")
                          for s in p["summary"]]
                out.append("\n".join(lines))
        elif event == "report":
            lines = ["## Judge", p["headline"], p["why_this_model"], f"Trade-off: {p['trade_off']}"]
            lines += [f"- {c}" for c in p.get("caveats", [])]
            out.append("\n".join(lines))
    return "\n\n".join(out)


def copy_button(text: str):
    """Button that copies text to the clipboard (with a fallback for browsers that block the API)."""
    payload = json.dumps(text).replace("</", "<\\/")
    components.html(f"""
<div style="font-family:'Source Sans Pro',sans-serif;display:flex;align-items:center;gap:10px">
  <button id="b" style="background:#fff;border:1px solid #d0d3d9;border-radius:8px;padding:6px 14px;
    font-size:14px;cursor:pointer;color:#191919">📋 Copy agent transcript</button>
  <span id="m" style="font-size:13px;color:#666"></span>
</div>
<script>
const t = {payload};
document.getElementById("b").onclick = async () => {{
  let ok = false;
  try {{ await navigator.clipboard.writeText(t); ok = true; }} catch (e) {{}}
  if (!ok) {{
    const a = document.createElement("textarea"); a.value = t; document.body.appendChild(a);
    a.select(); try {{ ok = document.execCommand("copy"); }} catch (e) {{}} a.remove();
  }}
  document.getElementById("m").textContent = ok ? "Copied" : "Copy blocked, use Download";
}};
</script>""", height=48)


def export_buttons():
    text = transcript(ss.feed)
    st.divider()
    copy_button(text)
    st.download_button("Download transcript (.md)", text, file_name="occam_transcript.md", mime="text/markdown")


# ---------- run ----------
MAX_ROWS = 60_000
if run_clicked and df is not None:
    if len(df) > MAX_ROWS:
        from sklearn.model_selection import train_test_split
        strat = df[target] if df[target].nunique() <= 15 else None
        df, _ = train_test_split(df, train_size=MAX_ROWS, stratify=strat, random_state=0)
        st.info(f"Using a stratified sample of {MAX_ROWS:,} rows for speed.")
    ss.feed = []
    with st.spinner("Agents are working..."):
        for event, payload in run(df, target, use_llm=use_llm, use_cache=use_cache, drop_duplicates=drop_dupes,
                                  explain_model=do_shap):
            ss.feed.append((event, payload))
            render(event, payload)
    export_buttons()
else:
    for event, payload in ss.feed:
        render(event, payload)
    if ss.feed:
        export_buttons()
