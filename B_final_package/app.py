import sys
import json
import warnings
import uuid
import os
from pathlib import Path

warnings.filterwarnings("ignore")

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from scipy import ndimage

st.set_page_config(page_title="Wound Monitoring", page_icon="🩹", layout="wide")

ROOT = Path(__file__).resolve().parents[1]
B_ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from patient_portal import render_cloud_longitudinal, render_cloud_portal

LOCAL_STORAGE = os.environ.get("MIP_STORAGE_MODE", "").strip().lower() == "local"
if LOCAL_STORAGE:
    from patient_portal import (
        render_patient_longitudinal,
        render_patient_portal,
    )
    st.session_state["mip_local_storage"] = True

SEG = ROOT / "results" / "segmentation" / "STMF_v5" / "test"
DEMO_ROOT = ROOT / "results" / "demo_inference"
PATIENTS = sorted(p.name for p in DEMO_ROOT.iterdir()
                  if p.is_dir() and (p / "patient_memory.joblib").exists())
if not PATIENTS:
    PATIENTS = ["Patient_20"]
DEFAULT_PATIENT = "Patient_20" if "Patient_20" in PATIENTS else PATIENTS[0]
PATIENT = st.session_state.get("patient_id", DEFAULT_PATIENT)
if PATIENT not in PATIENTS:
    PATIENT = DEFAULT_PATIENT
DEMO = DEMO_ROOT / PATIENT
LUTSEG = ROOT / "data" / "LUTSeg"
MEMORY = DEMO / "patient_memory.joblib"
METHODS = ["A_baseline", "B_first_fixed", "C_first_adaptive",
           "D_recent_fixed", "E_selective_fixed", "F_STMF"]
A_METHOD = "D_recent_fixed"
B_METHOD = "STMF_Selective"
LIVE = {"A_baseline": "baseline", "D_recent_fixed": "recent_fixed", "F_STMF": "stmf"}
TISSUES = ["Epithelial", "Slough", "Granulation", "Necrotic", "Other"]
B_METHODS = ["Global_MTS", "First_Fixed", "First_Adaptive",
             "Latest_Memory", "STMF_Selective"]
TISSUE_COLORS = {
    "Epithelial": "#8ac49a",
    "Slough": "#e7cb64",
    "Granulation": "#d36b7a",
    "Necrotic": "#795447",
    "Other": "#9298a2",
}

# 헤더 오른쪽 정보 카드용 설명 (방법 이름에서 추정한 문구입니다. 필요하면 수정하세요)
METHOD_DESC = {
    "A_baseline": "이전 방문 정보를 사용하지 않는 기본 방법",
    "B_first_fixed": "최초 방문 정보를 고정 가중치로 활용",
    "C_first_adaptive": "최초 방문 정보를 적응형 가중치로 활용",
    "D_recent_fixed": "최근 방문 정보를 고정 가중치로 활용",
    "E_selective_fixed": "적합한 과거 방문을 선택하고 가중치는 고정",
    "F_STMF": "시계열 정보를 활용한 적응형 상처 분할 방법",
}

st.markdown("""<style>
/* ---------- page ---------- */
.stApp{background:#fbfbfc;}
.block-container{padding-top:3.75rem;max-width:1600px;}
.wm-brand{font-size:1.32rem;font-weight:720;letter-spacing:-.025em;color:#fff;margin:.35rem 0 .2rem;}
.wm-local-note{font-size:.76rem;color:#aeb9c5;line-height:1.5;margin-top:.6rem;}

/* ---------- white cards (st.container(key="card_...")) ---------- */
[class*="st-key-card_"]{
  background:#fff;border:1px solid #eceef7;border-radius:16px;
  box-shadow:0 2px 12px rgba(40,40,100,.06);padding:18px 22px;}
[class*="st-key-card_"] h3{font-size:1.15rem;margin:0 0 .6rem 0;padding:0;}

/* ---------- images: 고정 높이 + 크롭 ---------- */
.st-key-card_input [data-testid="stImage"] img,
.st-key-card_result [data-testid="stImage"] img{
  height:360px;object-fit:cover;object-position:center 50%;border-radius:12px;}
.st-key-card_long [data-testid="stImage"] img{
  height:130px;object-fit:cover;object-position:center 50%;border-radius:10px;}
[class*="st-key-visit_preview_"] [data-testid="stImage"] img{
  height:108px;object-fit:cover;object-position:center 50%;border-radius:8px;}

/* ---------- metric cards ---------- */
.card{padding:16px 20px;border-radius:14px;margin-bottom:10px}
.card .l{font-size:0.9rem;color:#444}
.card .v{font-size:1.8rem;font-weight:700;color:#1e1b3a}
.badge{display:inline-block;padding:3px 10px;border-radius:999px;font-size:0.8rem;font-weight:600}

/* ---------- header info card ---------- */
.infocard{background:#eef0fb;border:1px solid #e0e3f5;border-radius:14px;
  padding:14px 18px;font-size:.85rem;color:#333;line-height:1.5;}
.infocard b{display:block;font-size:.95rem;color:#1e1b3a;margin-bottom:2px;}

/* ---------- longitudinal ---------- */
.tcap{text-align:center;font-size:.85rem;color:#333;line-height:1.5;margin-top:2px;}
.tarrow{text-align:center;font-size:1.4rem;color:#555;margin-top:55px;}
.mcard{background:#fff;border:1px solid #e6e8f2;border-radius:14px;padding:16px 18px;}
.mcard .t{font-weight:700;margin-bottom:6px;}
.mcard .row{margin:12px 0;font-size:.88rem;color:#333;}
.mcard .row b{display:block;color:#5b2fd6;font-size:1.6rem;margin-top:2px;}

</style>""", unsafe_allow_html=True)


# ---------------- data helpers ----------------
@st.cache_data
def load_csv(name):
    return pd.read_csv(SEG / name, encoding="utf-8", encoding_errors="replace")


@st.cache_data
def load_lutseg_manifest():
    manifest_path = LUTSEG / "metadata.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"LUTSeg metadata not found: {manifest_path}")
    records = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    return {record["image_id"]: record for record in records}


def lutseg_record(visit):
    patient_number = PATIENT.rsplit("_", 1)[1]
    image_id = f"P{patient_number}T_{int(visit)}"
    record = load_lutseg_manifest().get(image_id)
    if record is None:
        raise FileNotFoundError(f"LUTSeg record is missing: {image_id}")
    return record


@st.cache_data
def load_lutseg_rgb(relative_path):
    path = LUTSEG / relative_path
    if not path.exists():
        raise FileNotFoundError(f"LUTSeg image is missing: {path}")
    return np.array(Image.open(path).convert("RGB"))


@st.cache_data
def load_lutseg_mask(relative_path):
    path = LUTSEG / relative_path
    if not path.exists():
        raise FileNotFoundError(f"LUTSeg mask is missing: {path}")
    return np.array(Image.open(path).convert("L"))


def save_tissue_result(result, result_dir, visit):
    result_dir.mkdir(parents=True, exist_ok=True)
    stem = result_dir / f"T{visit:02d}"
    mask_tmp = stem.with_suffix(".npz.tmp")
    with mask_tmp.open("wb") as stream:
        np.savez_compressed(stream, **{
            name: values["mask"] for name, values in result["methods"].items()
        })
    mask_tmp.replace(stem.with_suffix(".npz"))
    metadata = {
        "patient_id": result["patient_id"],
        "visit": result["visit"],
        "previous_visit": result["previous_visit"],
        "methods": {
            name: {key: value for key, value in values.items() if key != "mask"}
            for name, values in result["methods"].items()
        },
        "memory_updates": result["memory_updates"],
        "memory_selection": result["memory_selection"],
    }
    meta_tmp = stem.with_suffix(".json.tmp")
    meta_tmp.write_text(json.dumps(metadata, ensure_ascii=False, allow_nan=True), encoding="utf-8")
    meta_tmp.replace(stem.with_suffix(".json"))


def load_tissue_result(result_dir, visit):
    stem = result_dir / f"T{visit:02d}"
    mask_path, meta_path = stem.with_suffix(".npz"), stem.with_suffix(".json")
    if not mask_path.exists() or not meta_path.exists():
        return None
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    with np.load(mask_path, allow_pickle=False) as stored:
        methods = {
            name: {**values, "mask": stored[name].copy()}
            for name, values in metadata["methods"].items()
        }
    metadata["methods"] = methods
    return metadata


@st.cache_data
def load_visits(patient_id):
    patient_demo = DEMO_ROOT / patient_id
    return sorted(int(p.name[1:]) for p in patient_demo.glob("T0*") if p.is_dir())


@st.cache_data
def load_rgb(patient_id, v):
    return np.array(Image.open(DEMO_ROOT / patient_id / f"T{v:02d}" / "original.png").convert("RGB"))


@st.cache_data
def load_file_mask(patient_id, method, v):
    p = SEG / "masks" / method / patient_id / f"T{v:02d}.png"
    if not p.exists():
        return None
    return np.array(Image.open(p).convert("L"))


def get_mask(method, v):
    live = st.session_state.get("live")
    if (live and st.session_state.get("live_patient") == PATIENT
            and method in LIVE and v in live):
        return live[v][LIVE[method]]["mask"], True
    return load_file_mask(PATIENT, method, v), False


def fit_mask(mask, rgb):
    if mask.shape != rgb.shape[:2]:
        mask = np.array(Image.fromarray(mask).resize((rgb.shape[1], rgb.shape[0]), Image.NEAREST))
    return mask


def purple_overlay(rgb, mask, alpha=0.35):
    color = np.array([138, 43, 226], dtype=np.float32)
    m = mask > 0
    out = rgb.astype(np.float32)
    out[m] = (1 - alpha) * out[m] + alpha * color
    edge = m & ~ndimage.binary_erosion(m, iterations=3)
    out[edge] = color
    return out.astype(np.uint8)


def make_overlay(method, v):
    rgb = load_rgb(PATIENT, v)
    mask, _ = get_mask(method, v)
    if mask is None:
        return rgb
    return purple_overlay(rgb, fit_mask(mask, rgb))


def get_metrics(method, v):
    df = load_csv("image_metrics.csv")
    r = df[(df["patient_id"] == PATIENT) & (df["visit"] == v) & (df["method"] == method)]
    return None if r.empty else r.iloc[0]


def card(col, label, value, bg):
    col.markdown(
        f'<div class="card" style="background:{bg}"><div class="l">{label}</div>'
        f'<div class="v">{value}</div></div>', unsafe_allow_html=True)


def final_config():
    try:
        p = ROOT / "models" / "personalization_final" / "temporal_final_config.json"
        c = json.loads(p.read_text(encoding="utf-8"))
        return float(c.get("alpha", 0.5)), float(c.get("confidence_threshold", 0.9))
    except Exception:
        return 0.5, 0.9


# ---------------- model A (live) ----------------
@st.cache_resource(show_spinner="A 모델 로딩 중...")
def get_predictor():
    from src.wound_predictor import WoundPredictor
    return WoundPredictor(device="cpu")


def run_live(visits, progress):
    p = get_predictor()
    p.reset_patient(PATIENT)
    loaded_patient = p.load_patient(str(MEMORY))
    if loaded_patient != PATIENT:
        raise ValueError(f"A Memory 파일의 환자 ID가 일치하지 않습니다: {loaded_patient}")
    state = p.patients[PATIENT]
    if state["last_visit"] < 1 or not state["history"]["recent_fixed"]:
        raise ValueError("A T01 GT 환자 Memory가 초기화되지 않았습니다.")
    if state["history"]["recent_fixed"][0].get("source") != "GT":
        raise ValueError("A T01 환자 Memory가 GT에서 만들어진 상태가 아닙니다.")
    # start from the first visit (T1) only, then replay T02.. sequentially
    for name in state["memory"]:
        state["memory"][name] = [e for e in state["memory"][name] if e["visit"] == 1]
    for name in state["history"]:
        state["history"][name] = [r for r in state["history"][name] if r["visit"] == 1]
    state["last_visit"] = 1
    results = {}
    for i, v in enumerate(visits):
        out = p.predict_visit(PATIENT, str(DEMO / f"T{v:02d}" / "original.png"), v)
        results[v] = {
            key: {
                "mask": data["mask"],
                "ratio": data["wound_ratio"],
                "selected": data["memory_log"].get("selected_visit", -1),
                "alpha": data["memory_log"].get("alpha_mean", 0.0),
            }
            for key, data in out["results"].items()
        }
        progress.progress((i + 1) / len(visits), text=f"T{v:02d} 완료")
    return results


# ---------------- tissue (model B) ----------------
def get_b_state(method, is_live):
    states = st.session_state.setdefault("b_temporal_states", {})
    epoch = st.session_state.setdefault("memory_epoch", uuid.uuid4().hex[:12])
    state_key = (PATIENT, method, bool(is_live), epoch)
    active_source = st.session_state.get("b_active_source")
    if active_source is not None and active_source != state_key:
        states.clear()
        st.session_state.setdefault("tissue", {}).clear()
        st.session_state.pop("b_engine", None)
    st.session_state["b_active_source"] = state_key
    if state_key not in states:
        from tissue_inference import TissueInference
        first = lutseg_record(1)
        patient_key = f"{PATIENT}_{method}_{'live' if is_live else 'demo'}"
        state_dir = DEMO / "b_temporal_memory" / method / epoch
        state_path = state_dir / "patient_memory.json"
        result_dir = state_dir / "visits"
        engine = TissueInference(device="cpu", seed=42)
        last_visit = 1
        restored = False
        if state_path.exists():
            try:
                engine.load_state(state_path)
                history = engine.get_history(patient_key)
                last_visit = int(history["last_visit"])
                restored_results = {
                    step: load_tissue_result(result_dir, step)
                    for step in range(2, last_visit + 1)
                }
                if all(result is not None for result in restored_results.values()):
                    for step, result in restored_results.items():
                        cache_key = (PATIENT, method, step, bool(is_live))
                        st.session_state.setdefault("tissue", {})[cache_key] = result
                    restored = True
            except Exception:
                restored = False
        if not restored:
            engine = TissueInference(device="cpu", seed=42)
            engine.initialize_patient(
                patient_id=patient_key,
                rgb=load_lutseg_rgb(first["image_file_name"]),
                wound_mask=load_lutseg_mask(first["wound_mask_file_name"]),
                tissue_mask=load_lutseg_mask(first["mask_file_name"]),
            )
            last_visit = 1
        st.session_state["b_engine"] = engine
        states[state_key] = {
            "engine": engine,
            "patient_id": patient_key,
            "last_visit": last_visit,
            "state_path": state_path,
            "result_dir": result_dir,
        }
    return states[state_key]


def tissue_result(method, v):
    mask, is_live = get_mask(method, v)
    cache = st.session_state.setdefault("tissue", {})
    key = (PATIENT, method, v, is_live)
    if mask is None:
        raise FileNotFoundError(f"A wound mask is missing for {method}, T{v:02d}")
    if any("methods" not in value for value in cache.values()):
        cache.clear()
        st.session_state.pop("b_temporal_states", None)
        st.session_state.pop("b_engine", None)
        st.session_state.pop("b_active_source", None)
    if key not in cache:
        state = get_b_state(method, is_live)
        pending = [step for step in visits if state["last_visit"] < step <= v]
        with st.spinner("환자별 Temporal Memory를 적용해 이전 방문부터 조직을 순차 분석하고 있습니다..."):
            progress = st.progress(0.0, text="T01 GT Memory를 초기화하고 있습니다...")
            for index, step in enumerate(pending, 1):
                step_mask, step_live = get_mask(method, step)
                if step_mask is None:
                    progress.empty()
                    raise FileNotFoundError(f"A wound mask is missing for {method}, T{step:02d}")
                rgb = load_rgb(PATIENT, step).copy()
                wound = fit_mask(step_mask, rgb)
                wound = ((wound > 0) * 255).astype(np.uint8)
                cache[(PATIENT, method, step, step_live)] = state["engine"].predict(
                    patient_id=state["patient_id"],
                    visit=step,
                    rgb=rgb,
                    wound_mask=wound,
                )
                state["last_visit"] = step
                save_tissue_result(cache[(PATIENT, method, step, step_live)], state["result_dir"], step)
                state["engine"].save_state(state["state_path"])
                progress.progress(index / len(pending), text=f"T{step:02d} B Memory 업데이트 완료")
            progress.empty()
    return cache[key]


def aligned_preview(array, size=(512, 400)):
    image = Image.fromarray(np.asarray(array).astype(np.uint8))
    return np.asarray(ImageOps.pad(image, size, color=(236, 238, 242)))


def render_integrated_result(method, v, result):
    from tissue_inference import overlay_mask

    rgb = load_rgb(PATIENT, v)
    wound_mask, is_live = get_mask(method, v)
    b_result = result["methods"][B_METHOD]
    wound_mask = fit_mask(wound_mask, rgb)
    wound_overlay = purple_overlay(rgb, wound_mask)
    tissue_overlay = overlay_mask(rgb, b_result["mask"])

    st.caption(f"{PATIENT} · T{v:02d} · A: Recent Fixed · B: STMF Selective")
    image_cols = st.columns(3)
    images = [rgb, wound_overlay, tissue_overlay]
    captions = ["원본 영상", "상처 분할 · A Recent Fixed", "조직 분할 · B STMF Selective"]
    alts = ["선택한 방문의 원본 상처 영상",
            "Recent Fixed 모델이 예측한 상처 영역 오버레이",
            "STMF Selective 조직 분할 오버레이"]
    for col, image, caption, alt_text in zip(image_cols, images, captions, alts):
        col.image(aligned_preview(image), caption=caption, width="stretch", alt=alt_text)

    wound_ratio = float(np.count_nonzero(wound_mask) / wound_mask.size * 100.0)
    m1, m2 = st.columns(2)
    m1.metric("영상 대비 상처 영역 비율", f"{wound_ratio:.2f}%", border=True)
    m2.metric("조직 분할 방법", B_METHOD, border=True)

    ratios = b_result["ratios"]
    ratio_df = pd.DataFrame({
        "조직": TISSUES,
        "구성 비율 (%)": [round(float(ratios.get(name, 0.0)), 2) for name in TISSUES],
    })
    chart = alt.Chart(ratio_df).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("구성 비율 (%):Q", title="구성 비율 (%)"),
        y=alt.Y("조직:N", sort=TISSUES, title=None),
        color=alt.Color("조직:N", scale=alt.Scale(
            domain=TISSUES, range=[TISSUE_COLORS[name] for name in TISSUES]), legend=None),
        tooltip=["조직", alt.Tooltip("구성 비율 (%):Q", format=".2f")],
    ).properties(height=220)
    st.subheader("상처 및 조직 구성 비율")
    left, right = st.columns([1, 1.5])
    left.dataframe(ratio_df, hide_index=True, width="stretch",
                   alt="STMF Selective 조직별 구성 비율")
    right.altair_chart(chart, width="stretch",
                       theme="streamlit", key=f"integrated_ratio_{v}",
                       alt="선택한 방문에서 각 조직이 차지하는 구성 비율")
    st.caption("조직 비율은 예측된 조직 픽셀 안에서 계산한 구성 비율이며, 실제 면적이나 임상적 회복률을 뜻하지 않습니다.")
    if is_live:
        live = st.session_state["live"][v]["recent_fixed"]
        st.caption(f"A 환자 Memory 참조: T{int(live['selected']):02d} · α {live['alpha']:.2f}")
    selected = [item for item in result["memory_selection"]
                if item["model"] == B_METHOD and int(item["selected_visit"]) > 0]
    if selected:
        sources = sorted({int(item["selected_visit"]) for item in selected})
        st.caption("B 환자 Memory 참조: " + ", ".join(
            f"T{source:02d} → T{v:02d}" for source in sources))
    else:
        st.caption("B Memory 기준을 충족하는 과거 조직 특징이 없어 Global prototype을 사용했습니다.")
    render_visit_result_cards()


# ---------------- navigation and fixed model configuration ----------------
visits = load_visits(PATIENT)
method = A_METHOD


def reset_b_session():
    st.session_state["memory_epoch"] = uuid.uuid4().hex[:12]
    st.session_state["tissue"] = {}
    st.session_state.pop("b_temporal_states", None)
    st.session_state.pop("b_engine", None)
    st.session_state.pop("b_active_source", None)
    st.session_state.pop("live", None)
    st.session_state.pop("live_patient", None)


def run_all_visits(progress):
    reset_b_session()
    st.session_state["live"] = run_live(visits, progress)
    st.session_state["live_patient"] = PATIENT
    for index, current_visit in enumerate(visits, 1):
        tissue_result(A_METHOD, current_visit)
        progress.progress(index / len(visits), text=f"T{current_visit:02d} A/B 분석 완료")


def tissue_cache_key(current_visit):
    _, is_live = get_mask(A_METHOD, current_visit)
    return (PATIENT, A_METHOD, current_visit, is_live)


def render_visit_result_cards():
    from tissue_inference import overlay_mask

    st.subheader("방문별 분석 결과")
    st.caption("T01은 최초 방문 GT입니다. 각 후속 방문은 A 상처 예측을 보여주며, B 조직 결과는 실제 분석이 끝난 방문에 표시됩니다.")
    visit_ids = [1, *visits]
    columns = st.columns(len(visit_ids), gap="small")
    tissue_cache = st.session_state.get("tissue", {})
    for col, current_visit in zip(columns, visit_ids):
        with col.container(key=f"visit_preview_{current_visit}", border=True):
            if current_visit == 1:
                preview = np.asarray(Image.open(DEMO / "T01_GT.png").convert("RGB"))
                label = "T01 · GT"
            else:
                rgb = load_rgb(PATIENT, current_visit)
                wound_mask, is_live = get_mask(A_METHOD, current_visit)
                if wound_mask is None:
                    preview = rgb
                    label = f"T{current_visit:02d} · 분석 전"
                else:
                    preview = purple_overlay(rgb, fit_mask(wound_mask, rgb))
                    tissue = tissue_cache.get((PATIENT, A_METHOD, current_visit, is_live))
                    if tissue is not None:
                        preview = overlay_mask(rgb, tissue["methods"][B_METHOD]["mask"])
                        label = f"T{current_visit:02d} · A+B"
                    else:
                        label = f"T{current_visit:02d} · A 결과"
            col.image(aligned_preview(preview, (220, 150)), width="stretch",
                      alt=f"{PATIENT} T{current_visit:02d} 방문 분석 미리보기")
            col.caption(label)


def page_integrated():
    if LOCAL_STORAGE and render_patient_portal(ROOT):
        return
    if not LOCAL_STORAGE and render_cloud_portal(ROOT):
        return
    st.header("통합 상처 분석")
    st.caption("A Recent Fixed의 상처 예측을 B STMF Selective에 전달해 한 번에 분석합니다.")
    st.caption(f"{PATIENT} · T{visit:02d} · T01 GT Memory에서 방문 순서대로 분석")
    if st.session_state.pop("_run_integrated_requested", False):
        progress = st.progress(0.0, text="A T01 GT Memory를 불러오는 중입니다...")
        try:
            reset_b_session()
            st.session_state["live"] = run_live(visits, progress)
            st.session_state["live_patient"] = PATIENT
            result = tissue_result(A_METHOD, visit)
            progress.empty()
            st.session_state["integrated_analysis_ready"] = True
            st.success(f"A/B 통합 분석 완료 · T02부터 T{visit:02d}까지 순서대로 처리했습니다.")
            render_integrated_result(A_METHOD, visit, result)
            return
        except Exception as error:
            progress.empty()
            st.error(f"통합 분석을 완료하지 못했습니다: {error!r}", icon=":material/error:")
            return

    result = st.session_state.get("tissue", {}).get(tissue_cache_key(visit))
    if result is None:
        wound_mask, is_live = get_mask(A_METHOD, visit)
        if wound_mask is None:
            st.warning("이 방문의 A 결과가 아직 없습니다. 통합 분석 또는 장기 추적 분석을 실행해 주세요.")
            return
        st.caption("상처 영역은 사전 계산된 Recent Fixed 결과입니다. 통합 실행을 누르면 A와 B 모델을 T01 GT Memory에서 순서대로 실행합니다.")
        rgb = load_rgb(PATIENT, visit)
        preview_cols = st.columns(3)
        preview_cols[0].image(aligned_preview(rgb), caption="원본 영상",
                              width="stretch", alt="선택한 방문의 원본 상처 영상")
        preview_cols[1].image(aligned_preview(purple_overlay(
            rgb, fit_mask(wound_mask, rgb))), caption="상처 영역 분할",
            width="stretch", alt="Recent Fixed 사전 계산 상처 영역 오버레이")
        placeholder = np.full((400, 512, 3), 236, dtype=np.uint8)
        preview_cols[2].image(placeholder, caption="조직 분할 · 실행 후 표시",
                              width="stretch", alt="조직 분할을 실행하면 결과가 표시될 자리")
        st.caption("조직 분할은 아직 실행하지 않았습니다. ‘통합 분석 실행’을 눌러 세 가지 결과를 확인하세요.")
        render_visit_result_cards()
        return
    render_integrated_result(A_METHOD, visit, result)


def first_tissue_ratios():
    first = lutseg_record(1)
    first_mask = load_lutseg_mask(first["mask_file_name"])
    pixels = first_mask[(first_mask >= 1) & (first_mask <= 5)]
    total = int(pixels.size)
    return {name: (100.0 * int((pixels == index).sum()) / total if total else 0.0)
            for index, name in enumerate(TISSUES, 1)}


def tissue_history_rows():
    rows = [{"방문": "T01 GT", **first_tissue_ratios()}]
    cache = st.session_state.get("tissue", {})
    for current_visit in visits:
        key = tissue_cache_key(current_visit)
        result = cache.get(key)
        if result is not None:
            ratios = result["methods"][B_METHOD]["ratios"]
            rows.append({"방문": f"T{current_visit:02d}", **{
                name: float(ratios.get(name, 0.0)) for name in TISSUES}})
    return rows


def page_longitudinal():
    if LOCAL_STORAGE and render_patient_longitudinal(ROOT):
        return
    if not LOCAL_STORAGE and render_cloud_longitudinal(ROOT):
        return
    st.header("장기 추적 분석")
    st.caption("방문별 사진과 상처·조직 변화를 시간 순서대로 확인합니다.")
    if st.button("전체 방문 순차 분석", icon=":material/timeline:"):
        progress = st.progress(0.0, text="A와 B의 T01 GT Memory를 초기화합니다...")
        try:
            run_all_visits(progress)
            progress.empty()
            st.success("T02부터 T07까지 A/B 순차 분석을 완료했습니다.")
        except Exception as error:
            progress.empty()
            st.error(f"전체 방문 분석에 실패했습니다: {error!r}", icon=":material/error:")

    changes = load_csv("longitudinal_changes.csv")
    wound = changes[(changes["patient_id"] == PATIENT) &
                    (changes["method"] == A_METHOD)].sort_values("visit")
    history_path = DEMO / "longitudinal_history.csv"
    first_gt = None
    if history_path.exists():
        history = pd.read_csv(history_path)
        first = history[(history["patient_id"] == PATIENT) &
                        (history["visit"] == 1) & (history["source"] == "GT")]
        if not first.empty:
            first_gt = float(first.iloc[0]["ratio"])
    chart = wound[["visit", "gt_ratio", "predicted_ratio"]].copy()
    if first_gt is not None:
        chart = pd.concat([pd.DataFrame([{"visit": 1, "gt_ratio": first_gt,
                                          "predicted_ratio": np.nan}]), chart],
                          ignore_index=True)
    st.subheader("상처 영역 변화 · A Recent Fixed")
    st.line_chart(chart.set_index("visit").rename(
        columns={"gt_ratio": "GT 기준", "predicted_ratio": "Recent Fixed 예측"}),
        y_label="영상 대비 상처 비율 (%)",
        alt="T01 GT 기준점과 후속 방문의 상처 비율 예측 및 정답 변화")
    if not wound.empty:
        st.dataframe(wound[["visit", "gt_ratio", "predicted_ratio", "gt_change",
                            "predicted_change", "change_absolute_error"]],
                     hide_index=True, width="stretch", alt="방문별 상처 비율과 변화량 비교")

    st.subheader("방문별 분할 결과")
    thumbnail_visits = [1, *visits]
    thumbnail_cols = st.columns(len(thumbnail_visits), gap="small")
    for col, current_visit in zip(thumbnail_cols, thumbnail_visits):
        if current_visit == 1:
            first_gt_preview = np.asarray(Image.open(DEMO / "T01_GT.png").convert("RGB"))
            col.image(aligned_preview(first_gt_preview, (256, 200)),
                      caption="T01 · GT", width="stretch",
                      alt="T01 최초 방문의 GT 상처 마스크")
        else:
            col.image(aligned_preview(make_overlay(A_METHOD, current_visit), (256, 200)),
                      caption=f"T{current_visit:02d}", width="stretch",
                      alt=f"{PATIENT} T{current_visit:02d} Recent Fixed 상처 분할 결과")

    st.subheader("조직 구성 변화 · B STMF Selective")
    rows = tissue_history_rows()
    if len(rows) < 2:
        st.info("조직 구성 변화는 통합 분석 또는 전체 방문 순차 분석을 실행하면 표시됩니다.")
        return
    trend = pd.DataFrame(rows)
    stacked = trend.melt(id_vars="방문", var_name="조직", value_name="비율 (%)")
    stack_chart = alt.Chart(stacked).mark_bar().encode(
        x=alt.X("방문:N", sort=None, title="방문"),
        y=alt.Y("비율 (%):Q", stack="normalize", axis=alt.Axis(format="%"), title="구성 비율"),
        color=alt.Color("조직:N", scale=alt.Scale(
            domain=TISSUES, range=[TISSUE_COLORS[name] for name in TISSUES]), title="조직"),
        tooltip=["방문", "조직", alt.Tooltip("비율 (%):Q", format=".2f")],
    ).properties(height=320)
    st.altair_chart(stack_chart, width="stretch", key="longitudinal_tissue_stack",
                    alt="T01 GT와 후속 방문의 조직별 100퍼센트 누적 구성 변화")
    st.line_chart(trend.set_index("방문"), y_label="조직 구성 비율 (%)",
                  alt="최초 방문 GT를 포함한 조직별 구성 비율 변화")
    st.caption("T01은 LUTSeg GT 조직 비율입니다. 후속 방문은 B가 예측한 상처 영역 내부의 구성 비율입니다.")


def memory_flow_mermaid():
    cache = st.session_state.get("tissue", {})
    lines = ["flowchart LR", '  T01["T01 · GT Memory"]']
    for current_visit in visits:
        lines.append(f'  T{current_visit:02d}["T{current_visit:02d}"]')
    arrows = {}
    rows = []
    for current_visit in visits:
        result = cache.get(tissue_cache_key(current_visit))
        if result is None:
            continue
        chosen = [item for item in result["memory_selection"]
                  if item["model"] == B_METHOD]
        grouped = {}
        for item in chosen:
            source = int(item["selected_visit"])
            tissue_name = str(item["class_name"])
            rows.append({"현재 방문": f"T{current_visit:02d}", "조직": tissue_name,
                         "참조 방문": f"T{source:02d}" if source > 0 else "Global",
                         "출처": item["selected_source"], "가중치 α": round(float(item["alpha"]), 3)})
            if source > 0:
                grouped.setdefault(source, []).append(tissue_name)
        for source, tissues in grouped.items():
            arrows[(source, current_visit)] = sorted(set(tissues))
    for (source, target), tissues in sorted(arrows.items()):
        label = ", ".join(tissues).replace("&", "and")
        lines.append(f'  T{source:02d} -->|"{label}"| T{target:02d}')
    return "\n".join(lines), rows


def page_memory():
    st.header("Temporal Memory")
    st.caption("상처·조직 모델이 각 방문에서 실제로 선택한 과거 방문을 확인합니다.")
    live = st.session_state.get("live")
    cache = st.session_state.get("tissue", {})
    if not live or st.session_state.get("live_patient") != PATIENT or not cache:
        st.info("먼저 통합 상처 분석 또는 장기 추적 분석에서 분석을 실행해 주세요.")
        return

    st.subheader("A Recent Fixed · 방문 참조")
    a_rows = []
    for current_visit in visits:
        info = live[current_visit]["recent_fixed"]
        source = int(info["selected"])
        a_rows.append({"현재 방문": f"T{current_visit:02d}",
                       "참조 흐름": f"T{source:02d} → T{current_visit:02d}" if source > 0 else "기준 특징 사용 안 함",
                       "α": round(float(info["alpha"]), 3)})
    st.dataframe(pd.DataFrame(a_rows), hide_index=True, width="stretch",
                 alt="Recent Fixed 상처 분할에서 사용한 과거 방문 Memory 참조")

    st.subheader("B STMF Selective · 조직별 참조 흐름")
    diagram, rows = memory_flow_mermaid()
    if any("-->" in line for line in diagram.splitlines()):
        st.mermaid_chart(diagram, alt="조직 종류별로 선택된 과거 방문에서 현재 방문으로 이어지는 Memory 흐름")
    else:
        st.info("선택 기준을 충족한 과거 조직 Memory가 없습니다. 이 경우 Global prototype이 사용됩니다.")
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     alt="방문과 조직별 선택된 Temporal Memory의 출처 및 가중치")


def page_research():
    st.header("연구 결과")
    st.caption("Validation에서 고정한 최종 모델과 전체 비교 모델의 사전 계산 평가 결과입니다.")
    summary = load_csv("summary_metrics.csv").rename(columns={
        "method": "방법", "dice": "Dice ↑", "iou": "IoU ↑",
        "precision": "Precision ↑", "recall": "Recall ↑",
        "ratio_absolute_error": "상처 비율 오차 ↓"})
    st.subheader("상처 분할 모델 비교 · 전체 test 평균")
    st.dataframe(summary, hide_index=True, width="stretch",
                 alt="전체 test 환자에서 비교한 상처 분할 모델 평가 지표")
    chart_df = summary.rename(columns={"Dice ↑": "Dice"}).copy()
    chart_df["최종 모델"] = chart_df["방법"].eq(A_METHOD)
    chart = alt.Chart(chart_df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("방법:N", sort=None, title="A 모델"),
        y=alt.Y("Dice:Q", title="Dice", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("최종 모델:N", scale=alt.Scale(
            domain=[True, False], range=["#7653b8", "#c9c2d9"]), legend=None),
        tooltip=["방법", alt.Tooltip("Dice:Q", format=".4f")],
    ).properties(height=300)
    st.altair_chart(chart, width="stretch", key="research_method_comparison",
                    alt="전체 test 환자에서 최종 Recent Fixed와 비교 모델의 Dice 점수")
    st.caption("실사용 화면에서는 A Recent Fixed + B STMF Selective로 고정합니다. 비교 모델은 연구 결과 메뉴에서만 확인할 수 있습니다.")

    st.subheader("장기 추적 모델 비교 · 전체 test 평균")
    longitudinal = load_csv("longitudinal_summary.csv").rename(columns={
        "method": "방법", "change_absolute_error": "변화량 오차 ↓",
        "direction_correct": "변화 방향 일치율 ↑"})
    st.dataframe(longitudinal, hide_index=True, width="stretch",
                 alt="모델별 방문 간 상처 변화 예측 오차와 방향 일치율")
    tissue_report = B_ROOT / "evaluation" / "test" / "final_temporal_summary.csv"
    if tissue_report.exists():
        st.subheader("조직 분할 연구 평가")
        st.dataframe(pd.read_csv(tissue_report), hide_index=True, width="stretch",
                     alt="B STMF Selective 조직 분할 Validation 및 Test 요약 지표")
    st.caption("사전 계산 평가는 연구 결과이며, 현재 환자 영상에 대한 임상 진단이나 치료 판단을 뜻하지 않습니다.")


integrated_page = st.Page(page_integrated, title="통합 상처 분석",
                          icon=":material/center_focus_strong:")
longitudinal_page = st.Page(page_longitudinal, title="장기 추적 분석",
                            icon=":material/timeline:")
memory_page = st.Page(page_memory, title="Temporal Memory",
                      icon=":material/storage:")
research_page = st.Page(page_research, title="연구 결과",
                        icon=":material/analytics:")
pages = [integrated_page, longitudinal_page]
current_page = st.navigation(pages, position="hidden")

st.sidebar.markdown("<div class='wm-brand'>Wound Monitoring</div>", unsafe_allow_html=True)
st.sidebar.caption("상처 사진과 방문별 변화 기록")
st.sidebar.divider()
for page in pages:
    st.sidebar.page_link(page, label=page.title, icon=page.icon, width="stretch")
st.sidebar.divider()
if LOCAL_STORAGE:
    st.sidebar.markdown(
        "<div class='wm-local-note'>로컬 저장 · 기록은 이 컴퓨터에만 저장됩니다.<br>개인 컴퓨터에서 사용해 주세요.</div>",
        unsafe_allow_html=True,
    )
else:
    st.sidebar.markdown(
        "<div class='wm-local-note'>웹 시연 모드 · 업로드와 기록은 현재 브라우저 세션에서만 유지됩니다.</div>",
        unsafe_allow_html=True,
    )
current_page.run()
