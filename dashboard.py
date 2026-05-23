"""
dashboard.py — Code Smell Time Machine
Paste a GitHub URL → run the full pipeline → see predictions.
Run: streamlit run dashboard.py
"""

import json, pickle, subprocess, sys, threading
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch

st.set_page_config(
    page_title="Code Smell Time Machine",
    page_icon="🕰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;}
h1,h2,h3{font-family:'Space Mono',monospace;}
.stApp{background:#080c14;color:#c9d1e0;}
section[data-testid="stSidebar"]{background:#0d1117;border-right:1px solid #1e2d40;}
section[data-testid="stSidebar"] *{color:#8b97a8!important;}
.hero{background:linear-gradient(135deg,#0d1f35,#091624,#0a1a2e);border:1px solid #1e3a5f;border-radius:16px;padding:36px 40px;margin-bottom:28px;}
.hero-title{font-family:'Space Mono',monospace;font-size:2rem;font-weight:700;color:#e2eaf4;margin:0 0 8px 0;}
.hero-sub{color:#5b8db8;font-size:0.95rem;margin:0;}
.hero-badge{display:inline-block;background:#112240;border:1px solid #1e3a5f;border-radius:20px;padding:4px 12px;font-size:0.75rem;color:#4a9eda;margin-right:8px;margin-top:14px;font-family:'Space Mono',monospace;}
.metric-card{background:#0d1824;border:1px solid #1a2d42;border-radius:12px;padding:20px 24px;margin-bottom:8px;}
.metric-num{font-family:'Space Mono',monospace;font-size:2.2rem;font-weight:700;color:#e2eaf4;line-height:1;margin-bottom:6px;}
.metric-lbl{font-size:0.78rem;color:#4a6278;text-transform:uppercase;letter-spacing:0.08em;}
.risk-row{display:flex;align-items:center;background:#0d1824;border:1px solid #1a2d42;border-radius:8px;padding:12px 16px;margin:5px 0;gap:12px;}
.risk-file{font-family:'Space Mono',monospace;font-size:0.78rem;color:#8ba8c4;flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.risk-bar-wrap{width:120px;background:#111e2d;border-radius:4px;height:6px;}
.risk-bar{height:6px;border-radius:4px;}
.risk-pct{font-family:'Space Mono',monospace;font-size:0.75rem;color:#4a6278;width:36px;text-align:right;}
.badge-high{background:#2a1215;color:#f87171;border:1px solid #4a1515;border-radius:6px;padding:3px 10px;font-size:0.72rem;font-family:'Space Mono',monospace;}
.badge-medium{background:#251d0a;color:#fbbf24;border:1px solid #4a3510;border-radius:6px;padding:3px 10px;font-size:0.72rem;font-family:'Space Mono',monospace;}
.badge-low{background:#0a2018;color:#34d399;border:1px solid #10403a;border-radius:6px;padding:3px 10px;font-size:0.72rem;font-family:'Space Mono',monospace;}
.section-hdr{font-family:'Space Mono',monospace;font-size:0.7rem;text-transform:uppercase;letter-spacing:0.15em;color:#2d7dd2;margin:28px 0 14px 0;padding-bottom:8px;border-bottom:1px solid #1a2d42;}
.info-box{background:#0d1824;border-left:3px solid #2d7dd2;border-radius:0 8px 8px 0;padding:14px 18px;margin:12px 0;font-size:0.88rem;color:#8ba8c4;line-height:1.6;}
.run-box{background:#0d1f35;border:1px solid #1e3a5f;border-radius:12px;padding:24px 28px;margin-bottom:24px;}
.step-ok{color:#34d399;font-family:'Space Mono',monospace;font-size:0.85rem;}
.step-run{color:#fbbf24;font-family:'Space Mono',monospace;font-size:0.85rem;}
.step-wait{color:#4a6278;font-family:'Space Mono',monospace;font-size:0.85rem;}
.stProgress>div>div{background:#2d7dd2!important;}
</style>
""", unsafe_allow_html=True)


# ── Loaders ───────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_commits(p):
    with open(p) as f: return json.load(f)

@st.cache_data(show_spinner=False)
def load_features(p): return pd.read_csv(p)

@st.cache_resource(show_spinner=False)
def load_nx_graph(p):
    with open(p,"rb") as f: return pickle.load(f)

@st.cache_data(show_spinner=False)
def load_preds(p): return pd.read_csv(p)


# ── Paths ─────────────────────────────────────────────────────────────────────
P = {
    "commits":  Path("data/raw/commits.json"),
    "features": Path("data/processed/file_features.csv"),
    "graph":    Path("data/graphs/cochange_graph.gpickle"),
    "model":    Path("outputs/best_model.pt"),
    "preds":    Path("outputs/predictions.csv"),
    "history":  Path("outputs/training_history.json"),
}

def get_has():
    return {k: v.exists() for k,v in P.items()}

has = get_has()


# ── Run a pipeline step ───────────────────────────────────────────────────────
def run_step(cmd: list[str], status_placeholder, label: str) -> bool:
    status_placeholder.markdown(f'<p class="step-run">⏳ {label}...</p>', unsafe_allow_html=True)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        status_placeholder.markdown(f'<p class="step-ok">✅ {label}</p>', unsafe_allow_html=True)
        return True
    else:
        status_placeholder.markdown(f'<p style="color:#f87171;font-family:Space Mono,monospace;font-size:0.85rem">❌ {label} failed</p>', unsafe_allow_html=True)
        st.error(f"Error in {label}:\n{result.stderr[-800:]}")
        return False


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🕰️ Code Smell\nTime Machine")
    st.markdown("---")
    st.markdown("**Pipeline status**")
    for label, key in [("Git mining","commits"),("Features","features"),
                        ("Graph","graph"),("Model","model"),("Predictions","preds")]:
        icon = "🟢" if has[key] else "⚪"
        st.markdown(f"{icon} {label}")
    st.markdown("---")
    page = st.radio("Navigate", [
        "🚀 Run Pipeline",
        "🏠 Overview",
        "🔴 Bug Risk Rankings",
        "🕸️ Co-change Graph",
        "📈 File Inspector",
        "🧠 Model & Training",
        "ℹ️ How It Works",
    ])

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <p class="hero-title">🕰️ Code Smell Time Machine</p>
  <p class="hero-sub">Paste any public GitHub URL → predict which files will become buggy using Graph Neural Networks</p>
  <span class="hero-badge">PyDriller</span>
  <span class="hero-badge">GraphSAGE</span>
  <span class="hero-badge">PyTorch Geometric</span>
  <span class="hero-badge">NetworkX</span>
  <span class="hero-badge">Streamlit</span>
</div>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
#  RUN PIPELINE  ← NEW
# ════════════════════════════════════════════════════════════════
if page == "🚀 Run Pipeline":
    st.markdown('<div class="section-hdr">Analyse a GitHub repository</div>', unsafe_allow_html=True)

    st.markdown('<div class="run-box">', unsafe_allow_html=True)
    repo_url = st.text_input(
        "GitHub repository URL",
        value="https://github.com/pallets/flask",
        placeholder="https://github.com/owner/repo",
        help="Must be a public repository with at least 50+ commits for good results",
    )
    top_n = st.slider("Number of files to predict", 10, 100, 50)

    col_btn, col_warn = st.columns([1, 3])
    with col_btn:
        run_clicked = st.button("▶ Run Full Pipeline", type="primary", use_container_width=True)
    with col_warn:
        st.markdown('<div style="color:#4a6278;font-size:0.82rem;padding-top:10px">⏱ Mining takes 3–10 min depending on repo size</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if run_clicked:
        if not repo_url.startswith("https://github.com/"):
            st.error("Please enter a valid GitHub URL starting with https://github.com/")
            st.stop()

        st.markdown('<div class="section-hdr">Running pipeline</div>', unsafe_allow_html=True)

        s1 = st.empty()
        s2 = st.empty()
        s3 = st.empty()
        s4 = st.empty()
        s5 = st.empty()

        s1.markdown('<p class="step-wait">⚪ Step 1 — Mine git history</p>', unsafe_allow_html=True)
        s2.markdown('<p class="step-wait">⚪ Step 2 — Build file features</p>', unsafe_allow_html=True)
        s3.markdown('<p class="step-wait">⚪ Step 3 — Build co-change graph</p>', unsafe_allow_html=True)
        s4.markdown('<p class="step-wait">⚪ Step 4 — Train GNN model</p>', unsafe_allow_html=True)
        s5.markdown('<p class="step-wait">⚪ Step 5 — Generate predictions</p>', unsafe_allow_html=True)

        py = sys.executable

        ok = run_step([py,"-m","src.extraction.mine_repo",
                       "--repo", repo_url,
                       "--output","data/raw/commits.json"],
                      s1, "Step 1 — Mine git history")
        if not ok: st.stop()

        ok = run_step([py,"-m","src.features.file_features",
                       "--input","data/raw/commits.json",
                       "--output","data/processed/"],
                      s2, "Step 2 — Build file features")
        if not ok: st.stop()

        ok = run_step([py,"-m","src.features.graph_builder",
                       "--commits","data/raw/commits.json",
                       "--features","data/processed/file_features.csv",
                       "--output","data/graphs/"],
                      s3, "Step 3 — Build co-change graph")
        if not ok: st.stop()

        ok = run_step([py,"-m","src.training.trainer",
                       "--config","configs/default.yaml"],
                      s4, "Step 4 — Train GNN model")
        if not ok: st.stop()

        ok = run_step([py,"scripts/predict.py",
                       "--repo", repo_url,
                       "--top", str(top_n),
                       "--output","outputs/predictions.csv"],
                      s5, "Step 5 — Generate predictions")
        if not ok: st.stop()

        # Clear cache so new data loads
        st.cache_data.clear()

        st.success("✅ Pipeline complete! Navigate to **🔴 Bug Risk Rankings** to see results.")
        st.balloons()

    # Show current repo info if data exists
    has = get_has()
    if has["commits"]:
        st.markdown('<div class="section-hdr">Current data</div>', unsafe_allow_html=True)
        commits = load_commits(P["commits"])
        col1,col2,col3 = st.columns(3)
        col1.metric("Commits mined", f"{len(commits):,}")
        col2.metric("Bug-fix commits", sum(1 for c in commits if c.get("is_bug_fix")))
        col3.metric("Contributors", len(set(c["author"] for c in commits)))
        if has["preds"]:
            preds = load_preds(P["preds"])
            st.info(f"Latest predictions: **{len(preds)} files** analysed. Go to 🔴 Bug Risk Rankings to explore.")


# ════════════════════════════════════════════════════════════════
#  OVERVIEW
# ════════════════════════════════════════════════════════════════
elif page == "🏠 Overview":
    has = get_has()
    if not has["commits"]:
        st.warning("No data yet — go to **🚀 Run Pipeline** and paste a GitHub URL!")
        st.stop()

    commits  = load_commits(P["commits"])
    features = load_features(P["features"]) if has["features"] else None
    bug_commits = sum(1 for c in commits if c.get("is_bug_fix"))
    authors  = len(set(c["author"] for c in commits))
    n_files  = len(features) if features is not None else 0

    c1,c2,c3,c4 = st.columns(4)
    with c1: st.markdown(f'<div class="metric-card"><div class="metric-num">{len(commits):,}</div><div class="metric-lbl">Total Commits</div></div>', unsafe_allow_html=True)
    with c2: st.markdown(f'<div class="metric-card"><div class="metric-num">{bug_commits:,}</div><div class="metric-lbl">Bug-fix Commits</div></div>', unsafe_allow_html=True)
    with c3: st.markdown(f'<div class="metric-card"><div class="metric-num">{n_files}</div><div class="metric-lbl">Unique Files</div></div>', unsafe_allow_html=True)
    with c4: st.markdown(f'<div class="metric-card"><div class="metric-num">{authors}</div><div class="metric-lbl">Contributors</div></div>', unsafe_allow_html=True)

    col1,col2 = st.columns([3,2])
    with col1:
        st.markdown('<div class="section-hdr">Commit activity over time</div>', unsafe_allow_html=True)
        df_t = pd.DataFrame([{"date":c["date"][:7],"bug":c["is_bug_fix"]} for c in commits])
        monthly = df_t.groupby(["date","bug"]).size().unstack(fill_value=0)
        monthly.columns = ["Feature commits","Bug-fix commits"]
        st.bar_chart(monthly, color=["#2d7dd2","#f87171"], height=260)
    with col2:
        st.markdown('<div class="section-hdr">Bug-fix ratio</div>', unsafe_allow_html=True)
        ratio = bug_commits / max(len(commits),1)
        st.markdown(f'<div style="text-align:center;padding:20px 0"><div style="font-family:Space Mono,monospace;font-size:3rem;font-weight:700;color:#f87171">{ratio:.0%}</div><div style="color:#4a6278;font-size:0.85rem;margin-top:8px">of commits are bug fixes</div></div>', unsafe_allow_html=True)
        st.progress(ratio)

    if features is not None:
        st.markdown('<div class="section-hdr">Top churned files</div>', unsafe_allow_html=True)
        top = features.nlargest(8,"churn")[["file_path","churn","commit_count","unique_authors","is_buggy"]].copy()
        top["Status"] = top["is_buggy"].map({1:"🔴 Buggy",0:"🟢 Clean"})
        top = top.drop("is_buggy",axis=1)
        top.columns = ["File","Churn","Commits","Authors","Status"]
        st.dataframe(top, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════
#  BUG RISK RANKINGS
# ════════════════════════════════════════════════════════════════
elif page == "🔴 Bug Risk Rankings":
    has = get_has()
    if not has["preds"]:
        st.warning("No predictions yet — go to **🚀 Run Pipeline** first!"); st.stop()

    preds = load_preds(P["preds"])
    p75 = preds["bug_probability"].quantile(0.75)
    p25 = preds["bug_probability"].quantile(0.25)
    preds["risk"] = preds["bug_probability"].apply(
        lambda p: "HIGH" if p>=p75 else ("LOW" if p<=p25 else "MEDIUM"))

    c1,c2,c3 = st.columns([3,1,1])
    with c1: search = st.text_input("🔍 Search files", placeholder="auth, test, views...")
    with c2: risks  = st.multiselect("Risk", ["HIGH","MEDIUM","LOW"], default=["HIGH","MEDIUM","LOW"])
    with c3: sort   = st.selectbox("Sort", ["Highest risk","Lowest risk","Alphabetical"])

    filtered = preds[preds["risk"].isin(risks)]
    if search: filtered = filtered[filtered["file_path"].str.contains(search,case=False,na=False)]
    if sort=="Lowest risk":    filtered = filtered.sort_values("bug_probability")
    elif sort=="Alphabetical": filtered = filtered.sort_values("file_path")
    else:                      filtered = filtered.sort_values("bug_probability",ascending=False)

    h = (preds["risk"]=="HIGH").sum()
    m = (preds["risk"]=="MEDIUM").sum()
    l = (preds["risk"]=="LOW").sum()
    st.markdown(f'<div style="display:flex;gap:10px;margin-bottom:16px"><span class="badge-high">🔴 {h} HIGH</span><span class="badge-medium">🟡 {m} MEDIUM</span><span class="badge-low">🟢 {l} LOW</span><span style="color:#4a6278;font-size:0.85rem;margin-left:8px;line-height:2">{len(filtered)} shown</span></div>', unsafe_allow_html=True)

    for _, row in filtered.iterrows():
        prob = float(row["bug_probability"])
        risk = row["risk"]
        pct  = int(prob*100)
        bc   = "#f87171" if risk=="HIGH" else ("#fbbf24" if risk=="MEDIUM" else "#34d399")
        badge = f'<span class="badge-{risk.lower()}">{risk}</span>'
        st.markdown(f'<div class="risk-row"><div class="risk-file" title="{row["file_path"]}">{row["file_path"]}</div><div class="risk-bar-wrap"><div class="risk-bar" style="width:{pct}%;background:{bc}"></div></div><div class="risk-pct">{pct}%</div>{badge}</div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
#  CO-CHANGE GRAPH
# ════════════════════════════════════════════════════════════════
elif page == "🕸️ Co-change Graph":
    has = get_has()
    if not has["graph"]: st.warning("Run pipeline first."); st.stop()
    G        = load_nx_graph(P["graph"])
    features = load_features(P["features"]) if has["features"] else None

    c1,c2,c3 = st.columns(3)
    c1.metric("Nodes (files)",      G.number_of_nodes())
    c2.metric("Edges (co-changes)", G.number_of_edges())
    if G.number_of_nodes()>0:
        c3.metric("Avg connections", f"{sum(dict(G.degree()).values())/G.number_of_nodes():.1f}")

    if G.number_of_nodes() == 0:
        st.warning("Graph has 0 nodes — repo may be too small. Try a larger repo like Flask or Django.")
        st.stop()

    top_n = st.slider("Nodes to display", 15, min(120,G.number_of_nodes()), min(40,G.number_of_nodes()))
    degrees   = dict(G.degree())
    top_nodes = sorted(degrees,key=degrees.get,reverse=True)[:top_n]
    subG      = G.subgraph(top_nodes)
    buggy_set = set(features[features["is_buggy"]==1]["file_path"].tolist()) if features is not None else set()

    fig,ax = plt.subplots(figsize=(13,8),facecolor="#080c14")
    ax.set_facecolor("#080c14")
    pos = nx.spring_layout(subG,seed=42,k=1.8)
    nc  = ["#f87171" if n in buggy_set else "#2d7dd2" for n in subG.nodes()]
    ns  = [200+degrees.get(n,1)*25 for n in subG.nodes()]
    nx.draw_networkx_edges(subG,pos,ax=ax,alpha=0.15,edge_color="#2d4a6a",width=0.8)
    nx.draw_networkx_nodes(subG,pos,ax=ax,node_color=nc,node_size=ns,alpha=0.92,linewidths=0)
    top12 = sorted(degrees,key=degrees.get,reverse=True)[:12]
    labels = {n:Path(n).name for n in subG.nodes() if n in top12}
    nx.draw_networkx_labels(subG,pos,labels,ax=ax,font_size=6.5,font_color="#c9d1e0",font_family="monospace")
    legend = [mpatches.Patch(color="#f87171",label="Buggy"),mpatches.Patch(color="#2d7dd2",label="Clean")]
    ax.legend(handles=legend,facecolor="#0d1824",labelcolor="#8ba8c4",edgecolor="#1a2d42",fontsize=9,loc="upper left")
    ax.axis("off"); plt.tight_layout(pad=0)
    st.pyplot(fig,use_container_width=True)
    st.caption("Node size = connections. Red = historically buggy file.")

    st.markdown('<div class="section-hdr">Most connected files</div>', unsafe_allow_html=True)
    deg_df = pd.DataFrame(degrees.items(),columns=["File","Connections"]).sort_values("Connections",ascending=False).head(15)
    st.dataframe(deg_df,use_container_width=True,hide_index=True)


# ════════════════════════════════════════════════════════════════
#  FILE INSPECTOR
# ════════════════════════════════════════════════════════════════
elif page == "📈 File Inspector":
    has = get_has()
    if not has["features"]: st.warning("Run pipeline first."); st.stop()
    features = load_features(P["features"])
    preds    = load_preds(P["preds"]) if has["preds"] else None
    selected = st.selectbox("Select a file", options=sorted(features["file_path"].tolist()))
    row      = features[features["file_path"]==selected].iloc[0]

    pred_prob = None
    if preds is not None:
        pm = preds[preds["file_path"]==selected]
        if not pm.empty: pred_prob = float(pm.iloc[0]["bug_probability"])

    sc = "#f87171" if row["is_buggy"] else "#34d399"
    prob_html = f'<div style="font-family:Space Mono,monospace;font-size:2rem;font-weight:700;color:{sc}">{int(pred_prob*100)}%<div style="font-size:0.7rem;color:#4a6278;text-align:center">bug risk</div></div>' if pred_prob else ""
    st.markdown(f'<div style="background:#0d1824;border:1px solid #1a2d42;border-radius:12px;padding:20px 24px;margin-bottom:20px;display:flex;justify-content:space-between;align-items:center"><div><div style="font-family:Space Mono,monospace;font-size:0.85rem;color:#8ba8c4;margin-bottom:4px">{selected}</div><div style="font-size:1.4rem;font-weight:600;color:{sc}">{"Historically Buggy" if row["is_buggy"] else "Clean"}</div></div>{prob_html}</div>', unsafe_allow_html=True)

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Commits",        int(row["commit_count"]))
    c2.metric("Unique authors", int(row["unique_authors"]))
    c3.metric("Avg complexity", f"{row['avg_complexity']:.1f}")
    c4.metric("Bug-fix ratio",  f"{row['bug_fix_ratio']:.1%}")

    st.markdown('<div class="section-hdr">vs. repository average</div>', unsafe_allow_html=True)
    metrics = ["commit_count","unique_authors","churn","avg_complexity","bug_fix_ratio"]
    labels  = ["Commits","Authors","Churn","Complexity","Bug-fix ratio"]
    compare = pd.DataFrame({"Metric":labels,"This file":[float(row[m]) for m in metrics],"Repo avg":[float(features[m].mean()) for m in metrics]}).set_index("Metric")
    st.dataframe(compare.style.format("{:.2f}"),use_container_width=True)


# ════════════════════════════════════════════════════════════════
#  MODEL & TRAINING
# ════════════════════════════════════════════════════════════════
elif page == "🧠 Model & Training":
    has = get_has()
    if not has["model"]: st.warning("Run pipeline first."); st.stop()
    ckpt   = torch.load(P["model"],map_location="cpu",weights_only=False)
    config = ckpt["config"]["model"]
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Model",           config["type"])
    c2.metric("Hidden channels", config["hidden_channels"])
    c3.metric("GNN layers",      config["num_layers"])
    c4.metric("Best val F1",     f"{ckpt['val_f1']:.3f}")

    if has["history"]:
        with open(P["history"]) as f: hist = json.load(f)
        st.markdown('<div class="section-hdr">Training history</div>', unsafe_allow_html=True)
        df_h = pd.DataFrame({"Train Loss":hist["train_loss"],"Val F1":hist["val_f1"]})
        c1,c2 = st.columns(2)
        with c1:
            st.markdown("**Loss** (lower = better)")
            st.line_chart(df_h["Train Loss"],color="#f87171",height=200)
        with c2:
            st.markdown("**Validation F1** (higher = better)")
            st.line_chart(df_h["Val F1"],color="#34d399",height=200)

    st.markdown('<div class="section-hdr">Architecture</div>', unsafe_allow_html=True)
    st.markdown('<div class="info-box"><b>GraphSAGE</b> aggregates features from co-change neighbours across 3 layers. A final MLP classifies each file as buggy or clean.</div>', unsafe_allow_html=True)
    st.code("Input features → [SAGEConv + BatchNorm + ReLU + Dropout] × 3\n  → Linear(64→32) → ReLU → Linear(32→2) → LogSoftmax\n  → P(clean) | P(buggy)", language="text")


# ════════════════════════════════════════════════════════════════
#  HOW IT WORKS
# ════════════════════════════════════════════════════════════════
elif page == "ℹ️ How It Works":
    st.markdown('<div class="section-hdr">5-stage pipeline</div>', unsafe_allow_html=True)
    for num,title,desc,color in [
        ("1","Mine git history","PyDriller reads every commit — who changed what files, when, and whether the message mentions a bug fix.","#2d7dd2"),
        ("2","Feature engineering","Per-file metrics: code churn, cyclomatic complexity, unique authors, bug-fix ratio — these become GNN node features.","#2dd2a0"),
        ("3","Build co-change graph","Files changed together in the same commit get an edge. More co-changes = stronger connection.","#d2a02d"),
        ("4","Train GraphSAGE GNN","Each file node aggregates features from neighbours. Files coupled to buggy files become suspicious.","#f87171"),
        ("5","Predict & rank","Trained model scores every file 0→1 and ranks them HIGH / MEDIUM / LOW risk.","#a78bfa"),
    ]:
        st.markdown(f'<div style="display:flex;gap:16px;margin:12px 0;align-items:flex-start"><div style="background:{color}22;border:1px solid {color}55;border-radius:50%;width:36px;height:36px;display:flex;align-items:center;justify-content:center;font-family:Space Mono,monospace;font-weight:700;color:{color};flex-shrink:0">{num}</div><div><div style="font-weight:600;color:#e2eaf4;margin-bottom:4px">{title}</div><div style="color:#4a6278;font-size:0.88rem;line-height:1.5">{desc}</div></div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-hdr">Key concepts</div>', unsafe_allow_html=True)
    for term,defn in [("Code Churn","Total lines added + deleted. High churn = unstable file."),
                      ("Co-change","Two files changed in same commit. Frequent co-changes = coupling."),
                      ("Cyclomatic Complexity","Number of independent code paths. Higher = harder to test."),
                      ("GraphSAGE","GNN that learns by sampling and aggregating neighbour features."),
                      ("Bug-inducing commit","Commit detected via keywords to fix a bug — used as training label.")]:
        st.markdown(f'<div style="display:flex;gap:12px;padding:10px 0;border-bottom:1px solid #1a2d42"><div style="font-family:Space Mono,monospace;font-size:0.8rem;color:#2d7dd2;min-width:200px">{term}</div><div style="color:#8ba8c4;font-size:0.88rem">{defn}</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-hdr">Tech stack</div>', unsafe_allow_html=True)
    cols = st.columns(3)
    for i,(lib,desc) in enumerate([("PyDriller","Git history mining"),("PyTorch Geometric","GNN framework"),
                                    ("NetworkX","Graph construction"),("scikit-learn","Metrics & baselines"),
                                    ("Streamlit","This dashboard"),("pandas / numpy","Data wrangling")]):
        with cols[i%3]:
            st.markdown(f'<div style="background:#0d1824;border:1px solid #1a2d42;border-radius:8px;padding:12px 14px;margin:6px 0"><div style="font-family:Space Mono,monospace;color:#2d7dd2;font-size:0.85rem;font-weight:700">{lib}</div><div style="color:#4a6278;font-size:0.78rem;margin-top:4px">{desc}</div></div>', unsafe_allow_html=True)
