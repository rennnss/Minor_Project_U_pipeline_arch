from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from disaster_pipeline.inference import infer_before_after_pair, infer_before_after_pair_hybrid
from disaster_pipeline.modeling import load_model
from disaster_pipeline.reporting import generate_report


def page_style() -> None:
    st.set_page_config(
        page_title="Flood Impact Studio",
        page_icon="~",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=Source+Sans+3:wght@400;600&display=swap');
:root {
    --bg-soft: #f4f7fb;
    --ink: #102538;
    --ink-muted: #4a6176;
    --card: #ffffff;
    --accent: #0b5cd7;
    --accent-dark: #083f8f;
    --accent-2: #0f766e;
    --line: #d7e2ee;
    --surface: #edf2f8;
}

.stApp {
  background:
        radial-gradient(circle at 8% 10%, rgba(11, 92, 215, 0.13), transparent 40%),
        radial-gradient(circle at 92% 8%, rgba(15, 118, 110, 0.14), transparent 38%),
    var(--bg-soft);
  color: var(--ink);
}

h1, h2, h3, h4, h5 {
  font-family: "Space Grotesk", sans-serif !important;
  color: var(--ink);
    letter-spacing: 0.15px;
}

p, li, label, span, div {
  font-family: "Source Sans 3", sans-serif !important;
}

[data-testid="stAppViewBlockContainer"] {
    padding-top: 1.1rem;
    padding-bottom: 2.2rem;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1e32 0%, #102a44 100%);
    border-right: 1px solid #214166;
}

[data-testid="stSidebar"] * {
    color: #e9f1fb !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] [data-baseweb="input"] > div {
    background: #0a1526;
    border: 1px solid #31537e;
}

[data-testid="stSidebar"] .stSlider > div > div > div > div {
    background: #6bb6ff;
}

[data-testid="stSidebar"] .stSlider [data-testid="stTickBarMin"],
[data-testid="stSidebar"] .stSlider [data-testid="stTickBarMax"] {
    color: #c2d6ee !important;
}

[data-baseweb="tab-list"] button {
    font-family: "Space Grotesk", sans-serif !important;
}

[data-baseweb="radio"] label {
    background: #f3f7fc;
    border: 1px solid #d8e4f1;
    border-radius: 999px;
    padding: 0.32rem 0.72rem;
    margin-right: 0.42rem;
}

[data-baseweb="radio"] input:checked + div {
    color: var(--accent-dark) !important;
    font-weight: 700 !important;
}

[data-testid="stMetricValue"] {
    color: #0a2440;
    font-family: "Space Grotesk", sans-serif !important;
}

[data-testid="stMetricLabel"] {
    color: #4c6072;
}

[data-testid="stDataFrame"] {
    border-radius: 12px;
    border: 1px solid #d8e4f1;
    overflow: hidden;
}

[data-testid="stExpander"] {
    border: 1px solid #dbe6f1;
    border-radius: 14px;
}

button[kind="primary"] {
    background: linear-gradient(135deg, #0b5cd7, #0f76ae) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    box-shadow: 0 10px 24px rgba(11, 92, 215, 0.24);
}

button[kind="primary"]:hover {
    background: linear-gradient(135deg, #0a4db4, #0d6291) !important;
}

[data-testid="stButton"] button {
    min-height: 44px;
}

div.stStatus {
    border: 1px solid #d6e3f0;
    border-radius: 14px;
}

.hero {
    background: linear-gradient(120deg, rgba(11, 92, 215, 0.96), rgba(15, 118, 110, 0.93));
    border-radius: 20px;
    padding: 1.25rem 1.45rem;
    color: #f8fcff;
    border: 1px solid rgba(255, 255, 255, 0.2);
    box-shadow: 0 16px 34px rgba(16, 37, 56, 0.18);
    margin-bottom: 1.05rem;
}

.hero {
    animation: riseIn 0.45s ease-out;
}

.hero h1 {
    color: #f8fcff;
  margin: 0;
}

.hero p {
  margin: 0.35rem 0 0 0;
    color: #e6f4ff;
    font-size: 1.02rem;
}

.section-card {
  background: var(--card);
  border: 1px solid var(--line);
    border-radius: 16px;
    padding: 1rem 1.05rem;
    box-shadow: 0 12px 28px rgba(16, 37, 56, 0.08);
    animation: riseIn 0.42s ease-out;
}

.metric-card {
  background: #ffffff;
    border: 1px solid #d8e6f3;
  border-left: 6px solid var(--accent);
  border-radius: 12px;
    padding: 0.6rem 0.72rem;
}

.subtle {
    color: var(--ink-muted);
    margin-top: -0.35rem;
    margin-bottom: 0.8rem;
}

@keyframes riseIn {
    from {
        transform: translateY(8px);
        opacity: 0;
    }
    to {
        transform: translateY(0);
        opacity: 1;
    }
}
</style>
""",
        unsafe_allow_html=True,
    )


def find_tif_candidates() -> list[Path]:
    candidates: list[Path] = []
    roots = [ROOT / "input", ROOT]
    for base in roots:
        if not base.exists():
            continue
        for pattern in ("*.tif", "*.tiff", "**/*.tif", "**/*.tiff"):
            for p in base.glob(pattern):
                if p.is_file():
                    if any(x in p.parts for x in (".git", ".venv", "outputs", "outputs_pair", "outputs_csn_infer")):
                        continue
                    candidates.append(p.resolve())
    return sorted(set(candidates))


def find_checkpoint_candidates() -> list[Path]:
    candidates: list[Path] = []
    roots = [ROOT / "Models", ROOT]
    for base in roots:
        if not base.exists():
            continue
        for pattern in ("*.pt", "**/*.pt"):
            for p in base.glob(pattern):
                if p.is_file():
                    if any(x in p.parts for x in (".git", ".venv", "outputs", "outputs_pair", "outputs_csn_infer")):
                        continue
                    candidates.append(p.resolve())
    return sorted(set(candidates))


def _nice_path(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def suggest_default_tifs(tif_candidates: list[Path]) -> tuple[str | None, str | None]:
    if not tif_candidates:
        return None, None

    display = [_nice_path(p) for p in tif_candidates]
    lower = [d.lower() for d in display]

    before_idx = next((i for i, d in enumerate(lower) if "pre" in d or "before" in d), None)
    after_idx = next((i for i, d in enumerate(lower) if "post" in d or "after" in d), None)

    if before_idx is None:
        before_idx = 0
    if after_idx is None:
        after_idx = 1 if len(display) > 1 else 0
    if after_idx == before_idx and len(display) > 1:
        after_idx = 0 if before_idx != 0 else 1

    return display[before_idx], display[after_idx]


def suggest_default_checkpoints(ckpt_candidates: list[Path]) -> tuple[str | None, str | None]:
    if not ckpt_candidates:
        return None, None

    display = [_nice_path(p) for p in ckpt_candidates]
    lower = [d.lower() for d in display]

    csn_idx = next(
        (
            i
            for i, d in enumerate(lower)
            if "siamese" in d or "csn" in d
        ),
        None,
    )
    cnn_idx = next(
        (
            i
            for i, d in enumerate(lower)
            if ("flood_model" in d or "deeplab" in d or "cnn" in d) and ("siamese" not in d and "csn" not in d)
        ),
        None,
    )

    if cnn_idx is None:
        cnn_idx = 0
    if csn_idx is None:
        csn_idx = 0 if len(display) == 1 else (1 if cnn_idx == 0 else 0)

    return display[cnn_idx], display[csn_idx]


def file_source_selector(
    *,
    label: str,
    key: str,
    repo_candidates: list[Path],
    default_repo: str | None,
    allowed_types: list[str],
    help_text: str,
) -> dict:
    st.markdown(f"### {label}")
    source = st.radio(
        f"{label} source",
        options=["Repository file", "Upload file", "Custom path"],
        index=0,
        horizontal=True,
        key=f"{key}_source",
        label_visibility="collapsed",
    )

    selected_path = None
    uploaded_file = None
    custom_path = ""

    if source == "Repository file":
        if repo_candidates:
            display = [_nice_path(p) for p in repo_candidates]
            idx = display.index(default_repo) if default_repo in display else 0
            selected = st.selectbox("Select file", options=display, index=idx, key=f"{key}_repo")
            selected_path = str((ROOT / selected).resolve()) if not selected.startswith("/") else selected
        else:
            st.warning("No matching files found in repository. Use upload or custom path.")

    elif source == "Upload file":
        uploaded_file = st.file_uploader(
            "Upload file",
            type=allowed_types,
            key=f"{key}_upload",
            help=help_text,
        )

    else:
        custom_path = st.text_input("Absolute path", key=f"{key}_custom", placeholder="/absolute/path/to/file")

    return {
        "source": source,
        "selected_path": selected_path,
        "uploaded_file": uploaded_file,
        "custom_path": custom_path.strip(),
    }


def materialize_selected_file(selection: dict, uploads_dir: Path, fallback_name: str) -> Path:
    source = selection["source"]
    if source == "Repository file":
        path_str = selection.get("selected_path")
        if not path_str:
            raise ValueError("Repository file selection is empty.")
        path = Path(path_str)
        if not path.exists():
            raise FileNotFoundError(f"Selected file does not exist: {path}")
        return path.resolve()

    if source == "Custom path":
        path_str = selection.get("custom_path")
        if not path_str:
            raise ValueError("Custom path is empty.")
        path = Path(path_str)
        if not path.exists():
            raise FileNotFoundError(f"Custom path does not exist: {path}")
        return path.resolve()

    uploaded = selection.get("uploaded_file")
    if uploaded is None:
        raise ValueError("No file uploaded.")

    suffix = Path(uploaded.name).suffix or Path(fallback_name).suffix
    target = uploads_dir / f"{fallback_name}{suffix}"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(uploaded.getbuffer())
    return target.resolve()


def infer_and_report(
    *,
    mode: str,
    before_tif: Path,
    after_tif: Path,
    output_root: Path,
    project_name: str,
    threshold: float,
    change_threshold: float,
    device: str,
    cnn_checkpoint: Path | None,
    csn_checkpoint: Path | None,
    cnn_in_channels: int,
    cnn_weight: float,
    distance_scale: float,
) -> dict:
    inference_dir = output_root / "inference"
    report_dir = output_root / "report"

    if mode == "Hybrid (CNN + CSN)":
        if cnn_checkpoint is None or csn_checkpoint is None:
            raise ValueError("Hybrid mode requires both CNN and CSN checkpoints.")
        cnn_model = load_model(
            cnn_checkpoint,
            device=device,
            in_channels=cnn_in_channels,
            model_kind="deeplab",
        )
        csn_model = load_model(
            csn_checkpoint,
            device=device,
            in_channels=2,
            model_kind="siamese-csn",
        )
        inference_payload = infer_before_after_pair_hybrid(
            cnn_model=cnn_model,
            csn_model=csn_model,
            before_tif_path=before_tif,
            after_tif_path=after_tif,
            output_dir=inference_dir,
            threshold=threshold,
            change_threshold=change_threshold,
            device=device,
            cnn_weight=cnn_weight,
            distance_scale=distance_scale,
        )

    elif mode == "CNN only":
        if cnn_checkpoint is None:
            raise ValueError("CNN mode requires a CNN checkpoint.")
        model = load_model(
            cnn_checkpoint,
            device=device,
            in_channels=cnn_in_channels,
            model_kind="deeplab",
        )
        inference_payload = infer_before_after_pair(
            model=model,
            before_tif_path=before_tif,
            after_tif_path=after_tif,
            output_dir=inference_dir,
            threshold=threshold,
            change_threshold=change_threshold,
            device=device,
        )

    else:
        if csn_checkpoint is None:
            raise ValueError("CSN mode requires a CSN checkpoint.")
        model = load_model(
            csn_checkpoint,
            device=device,
            in_channels=2,
            model_kind="siamese-csn",
        )
        inference_payload = infer_before_after_pair(
            model=model,
            before_tif_path=before_tif,
            after_tif_path=after_tif,
            output_dir=inference_dir,
            threshold=threshold,
            change_threshold=change_threshold,
            device=device,
        )

    report_payload = generate_report(inference_payload, report_dir, project_name=project_name)

    return {
        "inference": inference_payload,
        "report": report_payload,
        "inference_dir": inference_dir,
        "report_dir": report_dir,
    }


def render_results(run_result: dict, run_root: Path) -> None:
    report_payload = run_result["report"]
    scene = report_payload["scenes"][0]
    agg = report_payload["aggregate"]

    st.markdown("## Processing Results")
    st.markdown("<p class='subtle'>Cleanly organized outputs from the latest run.</p>", unsafe_allow_html=True)

    t_overview, t_visuals, t_report, t_raw = st.tabs(["Overview", "Visuals", "Report", "Raw Data"])

    with t_overview:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Scenes", str(agg["num_scenes"]))
        c2.metric("Mean DII", f"{agg['mean_dii']:.2f}")
        c3.metric("Affected Area", f"{100.0 * agg['mean_affected_area_ratio']:.2f}%")
        c4.metric("Severity", str(scene["dii"]["severity"]))

        st.markdown("### Run Paths")
        st.write(str(run_root))
        st.write(str(run_root / "inference"))
        st.write(str(run_root / "report"))

        if "hybrid" in scene:
            st.markdown("### Hybrid Fusion")
            hybrid = scene["hybrid"]
            h1, h2, h3, h4 = st.columns(4)
            h1.metric("CSN Distance", f"{hybrid.get('csn_similarity_distance', 0.0):.4f}")
            h2.metric("Effective CNN Weight", f"{hybrid.get('effective_cnn_weight', 0.0):.3f}")
            h3.metric("Effective CSN Weight", f"{hybrid.get('effective_csn_weight', 0.0):.3f}")
            h4.metric("CSN Confidence", f"{hybrid.get('csn_confidence', 0.0):.3f}")

            table_rows = [
                {
                    "Model": "CNN",
                    "DII": hybrid.get("cnn_dii", {}).get("dii"),
                    "Severity": hybrid.get("cnn_dii", {}).get("severity"),
                },
                {
                    "Model": "CSN",
                    "DII": hybrid.get("csn_dii", {}).get("dii"),
                    "Severity": hybrid.get("csn_dii", {}).get("severity"),
                },
                {
                    "Model": "Fused",
                    "DII": scene.get("dii", {}).get("dii"),
                    "Severity": scene.get("dii", {}).get("severity"),
                },
            ]
            st.dataframe(table_rows, use_container_width=True, hide_index=True)

    artifacts = scene.get("artifact_paths", {})
    before_img = artifacts.get("before_rgb")
    after_img = artifacts.get("after_rgb")
    overlay_img = artifacts.get("overlay")

    with t_visuals:
        i1, i2, i3 = st.columns(3)
        if before_img and Path(before_img).exists():
            i1.image(str(before_img), caption="Before (VV/VH RGB-like)", use_container_width=True)
        if after_img and Path(after_img).exists():
            i2.image(str(after_img), caption="After (VV/VH RGB-like)", use_container_width=True)
        if overlay_img and Path(overlay_img).exists():
            i3.image(str(overlay_img), caption="Predicted Flood-change Overlay", use_container_width=True)

    report_md = run_root / "report" / "final_report.md"
    report_json = run_root / "report" / "final_report.json"

    with t_report:
        if report_md.exists():
            md_text = report_md.read_text(encoding="utf-8")
            with st.expander("Preview Markdown Report", expanded=True):
                st.markdown(md_text)
            st.download_button(
                "Download final_report.md",
                data=md_text,
                file_name="final_report.md",
                mime="text/markdown",
                use_container_width=True,
            )

        if report_json.exists():
            json_text = report_json.read_text(encoding="utf-8")
            st.download_button(
                "Download final_report.json",
                data=json_text,
                file_name="final_report.json",
                mime="application/json",
                use_container_width=True,
            )

    with t_raw:
        if report_json.exists():
            json_text = report_json.read_text(encoding="utf-8")
            st.json(json.loads(json_text))

        scene_json_path = run_root / "inference" / scene["scene_id"] / "scene_result.json"
        if scene_json_path.exists():
            with st.expander("Scene Metadata", expanded=False):
                st.json(json.loads(scene_json_path.read_text(encoding="utf-8")))


def main() -> None:
    page_style()

    st.markdown(
        """
<div class="hero">
  <h1>Flood Impact Studio</h1>
  <p>Upload/select before and after Sentinel-1 images, choose your checkpoints, run CNN/CSN/Hybrid inference, and generate a clean DII report.</p>
</div>
""",
        unsafe_allow_html=True,
    )

    tif_candidates = find_tif_candidates()
    ckpt_candidates = find_checkpoint_candidates()
    default_before, default_after = suggest_default_tifs(tif_candidates)
    default_cnn_ckpt, default_csn_ckpt = suggest_default_checkpoints(ckpt_candidates)

    with st.sidebar:
        st.header("Run Configuration")
        mode = st.selectbox(
            "Inference mode",
            options=["Hybrid (CNN + CSN)", "CNN only", "CSN only"],
            index=0,
        )

        project_name = st.text_input("Project name", value="Disaster Impact Intelligence")
        output_root_text = st.text_input("Output root folder", value=str(ROOT / "outputs_ui"))
        device = st.selectbox("Device", options=["cpu", "cuda"], index=0)

        st.markdown("---")
        st.subheader("Thresholds")
        threshold = st.slider("Flood threshold", min_value=0.05, max_value=0.95, value=0.50, step=0.01)
        change_threshold = st.slider("Change threshold", min_value=0.01, max_value=0.95, value=0.15, step=0.01)

        st.markdown("---")
        st.subheader("Model parameters")
        cnn_in_channels = st.selectbox("CNN in-channels", options=[2, 4], index=0)

        cnn_weight = 0.6
        distance_scale = 0.3
        if mode == "Hybrid (CNN + CSN)":
            cnn_weight = st.slider("Hybrid CNN weight", min_value=0.0, max_value=1.0, value=0.6, step=0.05)
            distance_scale = st.slider("CSN distance scale", min_value=0.05, max_value=2.0, value=0.3, step=0.05)

    st.markdown("## Setup")
    st.markdown(
        "<p class='subtle'>Choose inputs, checkpoints, and tuning parameters. Then run processing and review outputs in structured tabs.</p>",
        unsafe_allow_html=True,
    )

    h1, h2, h3 = st.columns(3)
    h1.metric("GeoTIFF Files Found", str(len(tif_candidates)))
    h2.metric("Checkpoints Found", str(len(ckpt_candidates)))
    h3.metric("Mode", mode)

    input_col, model_col = st.columns([1, 1], gap="large")

    with input_col:
        with st.container(border=True):
            st.markdown("### Input Images")
            before_sel = file_source_selector(
                label="Before Image (GeoTIFF)",
                key="before",
                repo_candidates=tif_candidates,
                default_repo=default_before,
                allowed_types=["tif", "tiff"],
                help_text="Upload a model-ready VV/VH GeoTIFF.",
            )
            st.markdown("---")
            after_sel = file_source_selector(
                label="After Image (GeoTIFF)",
                key="after",
                repo_candidates=tif_candidates,
                default_repo=default_after,
                allowed_types=["tif", "tiff"],
                help_text="Upload a model-ready VV/VH GeoTIFF.",
            )

    with model_col:
        with st.container(border=True):
            st.markdown("### Model Checkpoints")
            cnn_sel = None
            csn_sel = None
            if mode in {"Hybrid (CNN + CSN)", "CNN only"}:
                cnn_sel = file_source_selector(
                    label="CNN Checkpoint (.pt)",
                    key="cnn_ckpt",
                    repo_candidates=ckpt_candidates,
                    default_repo=default_cnn_ckpt,
                    allowed_types=["pt"],
                    help_text="Upload your DeepLab checkpoint (.pt).",
                )
                st.markdown("---")

            if mode in {"Hybrid (CNN + CSN)", "CSN only"}:
                csn_sel = file_source_selector(
                    label="CSN Checkpoint (.pt)",
                    key="csn_ckpt",
                    repo_candidates=ckpt_candidates,
                    default_repo=default_csn_ckpt,
                    allowed_types=["pt"],
                    help_text="Upload your SiameseCSN checkpoint (.pt).",
                )

    run_clicked = st.button("Run Processing and Build Report", use_container_width=True, type="primary")

    if run_clicked:
        run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_root = Path(output_root_text).resolve() / f"ui_run_{run_stamp}"
        uploads_dir = run_root / "uploads"

        try:
            progress = st.progress(0, text="Preparing inputs...")
            with st.status("Pipeline execution", expanded=True) as status:
                status.write("Resolving image and checkpoint files")
                before_tif = materialize_selected_file(before_sel, uploads_dir, "before")
                after_tif = materialize_selected_file(after_sel, uploads_dir, "after")

                if before_tif.resolve() == after_tif.resolve():
                    raise ValueError("Before and after files are identical. Choose two different images.")

                cnn_checkpoint = None
                csn_checkpoint = None
                if cnn_sel is not None:
                    cnn_checkpoint = materialize_selected_file(cnn_sel, uploads_dir, "cnn_model")
                if csn_sel is not None:
                    csn_checkpoint = materialize_selected_file(csn_sel, uploads_dir, "csn_model")

                progress.progress(20, text="Inputs ready. Loading models...")
                status.write("Running inference")

                run_result = infer_and_report(
                    mode=mode,
                    before_tif=before_tif,
                    after_tif=after_tif,
                    output_root=run_root,
                    project_name=project_name,
                    threshold=float(threshold),
                    change_threshold=float(change_threshold),
                    device=device,
                    cnn_checkpoint=cnn_checkpoint,
                    csn_checkpoint=csn_checkpoint,
                    cnn_in_channels=int(cnn_in_channels),
                    cnn_weight=float(cnn_weight),
                    distance_scale=float(distance_scale),
                )

                progress.progress(85, text="Generating report files...")
                status.write("Saving report artifacts")

                progress.progress(100, text="Done")
                status.update(label="Processing complete", state="complete")

            st.success(f"Run complete. Results saved at: {run_root}")
            st.session_state["last_run_root"] = str(run_root)
            st.session_state["last_run_result"] = run_result

        except Exception as exc:
            st.error("Run failed. Please verify input/model compatibility and try again.")
            st.exception(exc)

    if "last_run_result" in st.session_state and "last_run_root" in st.session_state:
        render_results(st.session_state["last_run_result"], Path(st.session_state["last_run_root"]))


if __name__ == "__main__":
    main()
