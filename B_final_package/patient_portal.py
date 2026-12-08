"""Local patient upload, sequential A/B inference, and persistent visit history."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import threading
from datetime import datetime
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps


TISSUES = ["Epithelial", "Slough", "Granulation", "Necrotic", "Other"]
TISSUE_NAMES = {
    "Epithelial": "상피 조직 · Epithelial",
    "Slough": "부육 조직 · Slough",
    "Granulation": "육아 조직 · Granulation",
    "Necrotic": "괴사 조직 · Necrotic",
    "Other": "기타 · Other",
}
TISSUE_IDS = {name: index for index, name in enumerate(TISSUES, start=1)}
TISSUE_COLORS = {
    "Epithelial": "#8ac49a",
    "Slough": "#e7cb64",
    "Granulation": "#d36b7a",
    "Necrotic": "#795447",
    "Other": "#9298a2",
}


def _store_root(root: Path) -> Path:
    return root / "patient_records"


def _registry_path(root: Path) -> Path:
    return _store_root(root) / "registry.json"


def _read_registry(root: Path) -> dict:
    path = _registry_path(root)
    if not path.exists():
        return {"version": 1, "patients": {}}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("version") != 1 or not isinstance(payload.get("patients"), dict):
        raise ValueError("저장된 사용자 기록 형식이 올바르지 않습니다.")
    return payload


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def _valid_user_id(value: str) -> str:
    user_id = value.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{1,39}", user_id):
        raise ValueError("ID는 영문자 또는 숫자로 시작하고, 영문·숫자·밑줄·하이픈 2~40자로 입력해 주세요.")
    return user_id


def _patient_key(user_id: str) -> str:
    return "local_" + hashlib.sha256(user_id.casefold().encode("utf-8")).hexdigest()[:24]


def _patient_dir(root: Path, user_id: str) -> Path:
    digest = hashlib.sha256(user_id.casefold().encode("utf-8")).hexdigest()
    return _store_root(root) / "patients" / digest


@st.cache_resource(show_spinner=False)
def _get_engines(root_string: str):
    """Share model weights locally while serializing mutable patient inference."""
    from src.wound_predictor import WoundPredictor
    from tissue_inference import TissueInference

    return (
        WoundPredictor(device="cpu"),
        TissueInference(device="cpu", seed=42),
        threading.RLock(),
    )


def _read_image(uploaded) -> np.ndarray:
    if uploaded is None:
        raise ValueError("상처 사진을 업로드해 주세요.")
    if len(uploaded.getvalue()) > 25 * 1024 * 1024:
        raise ValueError("이미지 파일은 25MB 이하로 업로드해 주세요.")
    with Image.open(uploaded) as source:
        return np.asarray(ImageOps.exif_transpose(source).convert("RGB"), dtype=np.uint8)


def _read_mask(uploaded, shape, label: str, allowed: set[int], binary: bool = False) -> np.ndarray:
    if uploaded is None:
        raise ValueError(f"{label} 파일을 업로드해 주세요.")
    with Image.open(uploaded) as source:
        arr = np.asarray(source)
    if arr.ndim == 3:
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.shape[2] == 3 and np.array_equal(arr[:, :, 0], arr[:, :, 1]) and np.array_equal(arr[:, :, 0], arr[:, :, 2]):
            arr = arr[:, :, 0]
        else:
            raise ValueError(f"{label}은 RGB 시각화 이미지가 아니라 픽셀 값이 라벨인 단일 채널 PNG여야 합니다.")
    if arr.ndim != 2:
        raise ValueError(f"{label}은 2차원 PNG 마스크여야 합니다.")
    if arr.shape != shape:
        raise ValueError(f"{label} 크기가 원본 사진과 다릅니다. 마스크와 사진의 가로·세로 픽셀 크기를 맞춰 주세요.")
    values = set(np.unique(arr).astype(int).tolist())
    if not values.issubset(allowed):
        expected = "0/1/255" if binary else "0~5 또는 255"
        raise ValueError(f"{label} 픽셀 라벨이 올바르지 않습니다. 허용값: {expected}.")
    if binary:
        result = (arr > 0).astype(np.uint8) * 255
        if not np.any(result):
            raise ValueError(f"{label}에 상처 픽셀이 없습니다.")
        if np.all(result > 0):
            raise ValueError(f"{label}에 배경 픽셀이 없습니다.")
        return result
    return arr.astype(np.uint8)


def _ratios(mask: np.ndarray) -> dict[str, float]:
    valid = np.isin(mask, [1, 2, 3, 4, 5])
    total = int(valid.sum())
    if not total:
        raise ValueError("조직 라벨이 포함된 픽셀이 없습니다.")
    return {
        name: float(np.count_nonzero(mask == class_id) * 100.0 / total)
        for name, class_id in TISSUE_IDS.items()
    }


def _fit_preview(image: np.ndarray, size=(520, 400)) -> np.ndarray:
    source = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
    source.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (236, 238, 242))
    canvas.paste(source, ((size[0] - source.width) // 2, (size[1] - source.height) // 2))
    return np.asarray(canvas)


def _wound_overlay(rgb: np.ndarray, mask: np.ndarray, alpha=0.38) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    active = mask > 0
    color = np.array([138, 43, 226], dtype=np.float32)
    out[active] = out[active] * (1 - alpha) + color * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def _patient_visit_dir(root: Path, user_id: str, visit_number: int) -> Path:
    return _patient_dir(root, user_id) / "visits" / f"V{visit_number:04d}"


def _load_saved_visit(root: Path, user_id: str, visit_number: int) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    folder = _patient_visit_dir(root, user_id, visit_number)
    metadata = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    rgb = np.asarray(Image.open(folder / "original.png").convert("RGB"))
    wound = np.asarray(Image.open(folder / "wound_mask.png").convert("L"))
    tissue = np.asarray(Image.open(folder / "tissue_mask.png").convert("L"))
    return metadata, rgb, wound, tissue


def _save_visit(root: Path, user_id: str, visit_number: int, rgb: np.ndarray,
                wound: np.ndarray, tissue: np.ndarray, metadata: dict) -> None:
    folder = _patient_visit_dir(root, user_id, visit_number)
    folder.mkdir(parents=True, exist_ok=True)
    for name, array in (("original.png", rgb), ("wound_mask.png", wound), ("tissue_mask.png", tissue)):
        Image.fromarray(np.asarray(array, dtype=np.uint8)).save(folder / name)
    _write_json(folder / "summary.json", metadata)


def _run_analysis(root: Path, user_id: str, mode: str, image_upload,
                  gt_wound_upload=None, gt_tissue_upload=None) -> dict:
    registry = _read_registry(root)
    existing = registry["patients"].get(user_id)
    if existing and existing["mode"] != mode:
        raise ValueError("이 ID에는 이미 다른 분석 방식으로 기록이 있습니다. 기존 방식을 유지해 주세요.")
    visit_number = len(existing["visits"]) + 1 if existing else 1

    rgb = _read_image(image_upload)
    gt_wound = gt_tissue = None
    if mode == "personalized" and visit_number == 1:
        gt_wound = _read_mask(gt_wound_upload, rgb.shape[:2], "GT 상처 마스크", {0, 1, 255}, binary=True)
        gt_tissue = _read_mask(gt_tissue_upload, rgb.shape[:2], "GT 조직 마스크", {0, 1, 2, 3, 4, 5, 255})
        if np.count_nonzero((gt_wound > 0) & np.isin(gt_tissue, [1, 2, 3, 4, 5])) == 0:
            raise ValueError("GT 상처 영역 안에 유효한 조직 라벨(1~5)이 없습니다.")

    patient_key = _patient_key(user_id)
    patient_folder = _patient_dir(root, user_id)
    patient_folder.mkdir(parents=True, exist_ok=True)
    a_memory_path = patient_folder / "A_memory.joblib"
    b_memory_path = _store_root(root) / "B_patient_memory.json"
    a_predictor, b_engine, inference_lock = _get_engines(str(root.resolve()))

    with tempfile.TemporaryDirectory(prefix="wound_visit_") as temp_dir:
        image_path = Path(temp_dir) / "input.png"
        Image.fromarray(rgb).save(image_path)
        gt_wound_path = Path(temp_dir) / "gt_wound.png"

        with inference_lock:
            if mode == "personalized":
                if b_memory_path.exists():
                    b_engine.load_state(b_memory_path)
                a_predictor.reset_patient(patient_key)
                if visit_number == 1:
                    Image.fromarray(gt_wound).save(gt_wound_path)
                    a_result = a_predictor.initialize_patient(
                        patient_id=patient_key,
                        image_path=image_path,
                        mask_path=gt_wound_path,
                    )
                    b_result = b_engine.initialize_patient(
                        patient_id=patient_key,
                        rgb=rgb,
                        wound_mask=gt_wound,
                        tissue_mask=gt_tissue,
                    )
                    wound_mask = gt_wound
                    tissue_mask = np.where(gt_wound > 0, gt_tissue, 0).astype(np.uint8)
                    a_reference = {"selected_visit": 1, "alpha": 0.0, "source": "GT 초기 Memory"}
                    b_selection = []
                    tissue_ratios = b_result["ratios"]
                    wound_source = "GT"
                    tissue_source = "GT"
                else:
                    if not a_memory_path.exists():
                        raise FileNotFoundError("환자 A Memory 파일이 없습니다. T01 GT 등록으로 Memory를 초기화해야 합니다.")
                    a_predictor.load_patient(a_memory_path)
                    if patient_key not in b_engine.history:
                        raise FileNotFoundError("환자 B Memory가 없습니다. T01 GT 등록으로 Memory를 초기화해야 합니다.")
                    a_result = a_predictor.predict_visit(patient_key, image_path, visit_number)
                    a_prediction = a_result["results"]["recent_fixed"]
                    wound_mask = a_prediction["mask"]
                    b_result = b_engine.predict(
                        patient_id=patient_key,
                        visit=visit_number,
                        rgb=rgb,
                        wound_mask=wound_mask,
                    )
                    tissue_output = b_result["methods"]["STMF_Selective"]
                    tissue_mask = tissue_output["mask"]
                    tissue_ratios = tissue_output["ratios"]
                    a_reference = {
                        "selected_visit": int(a_prediction["memory_log"].get("selected_visit", -1)),
                        "alpha": float(a_prediction["memory_log"].get("alpha_mean", 0.0)),
                        "source": str(a_prediction["memory_log"].get("memory_source", "NONE")),
                    }
                    b_selection = [row for row in b_result["memory_selection"] if row["model"] == "STMF_Selective"]
                    wound_source = "A Recent Fixed"
                    tissue_source = "B STMF Selective"
                a_predictor.save_patient(patient_key, a_memory_path)
                b_engine.save_state(b_memory_path)
            else:
                from src.inference import predict_image

                prediction = predict_image(
                    a_predictor.model,
                    image_path,
                    a_predictor.device,
                    image_size=a_predictor.config["image_size"],
                    threshold=a_predictor.config["threshold"],
                )
                wound_mask = (prediction["original_mask"] > 0).astype(np.uint8) * 255
                b_result = b_engine.predict_global(rgb=rgb, wound_mask=wound_mask)
                tissue_mask = b_result["mask"]
                tissue_ratios = b_result["ratios"]
                a_reference = {"selected_visit": -1, "alpha": 0.0, "source": "Global baseline"}
                b_selection = []
                wound_source = "A baseline · Global"
                tissue_source = "B Global_MTS"

    wound_ratio = float(np.count_nonzero(wound_mask) / wound_mask.size * 100.0)
    previous = existing["visits"][-1] if existing and existing["visits"] else None
    first = existing["visits"][0] if existing and existing["visits"] else None
    created_at = datetime.now().astimezone().isoformat(timespec="seconds")
    metadata = {
        "visit": visit_number,
        "created_at": created_at,
        "mode": mode,
        "wound_source": wound_source,
        "tissue_source": tissue_source,
        "wound_ratio": wound_ratio,
        "first_wound_delta": wound_ratio - float(first["wound_ratio"]) if first else 0.0,
        "previous_wound_delta": wound_ratio - float(previous["wound_ratio"]) if previous else 0.0,
        "tissue_ratios": {name: float(tissue_ratios.get(name, 0.0)) for name in TISSUES},
        "tissue_delta_previous": {
            name: float(tissue_ratios.get(name, 0.0)) - float(previous["tissue_ratios"].get(name, 0.0))
            if previous else 0.0 for name in TISSUES
        },
        "a_memory_reference": a_reference,
        "b_memory_selection": b_selection,
        "personalized": mode == "personalized",
    }
    _save_visit(root, user_id, visit_number, rgb, wound_mask, tissue_mask, metadata)

    if existing is None:
        existing = {"mode": mode, "created_at": created_at, "visits": []}
    existing["updated_at"] = created_at
    existing["visits"].append(metadata)
    registry["patients"][user_id] = existing
    _write_json(_registry_path(root), registry)
    return metadata


def _render_result(user_id: str, record: dict, rgb: np.ndarray,
                   wound_mask: np.ndarray, tissue_mask: np.ndarray,
                   previous_rgb: np.ndarray | None = None) -> None:
    visit_number = int(record["visit"])
    from tissue_inference import overlay_mask

    if record["personalized"] and visit_number > 1:
        tissue_overlay = overlay_mask(rgb, tissue_mask)
    else:
        tissue_overlay = overlay_mask(rgb, tissue_mask)
    image_cols = st.columns(3)
    image_cols[0].image(_fit_preview(rgb), caption="업로드한 원본 상처 사진", width="stretch",
                        alt=f"{user_id} {visit_number}번째 방문 원본 사진")
    image_cols[1].image(_fit_preview(_wound_overlay(rgb, wound_mask)),
                        caption="상처 영역 분석 결과", width="stretch",
                        alt="상처 영역 마스크를 원본 사진에 겹쳐 표시")
    image_cols[2].image(_fit_preview(tissue_overlay),
                        caption="상처 조직 분석 결과", width="stretch",
                        alt="상처 안의 조직별 분할 결과")

    st.caption(f"{user_id} · {visit_number}번째 방문 · {record['created_at']}")
    if record["personalized"]:
        st.caption("이전 방문 기록을 반영한 분석입니다.")
    else:
        st.caption("업로드한 사진을 기준으로 분석했습니다.")

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("영상 대비 상처 영역 비율", f"{record['wound_ratio']:.2f}%",
                   help="현재 사진에서 상처로 분류된 픽셀의 비율입니다.")
    metric2.metric("첫 등록 대비", "비교할 기록 없음" if visit_number == 1 else f"{record['first_wound_delta']:+.2f}%p")
    metric3.metric("직전 방문 대비", "비교할 기록 없음" if visit_number == 1 else f"{record['previous_wound_delta']:+.2f}%p")

    ratio_frame = pd.DataFrame({"조직 / Tissue": [TISSUE_NAMES[name] for name in TISSUES],
        "구성 비율 (%)": [record["tissue_ratios"][name] for name in TISSUES],
        "직전 방문 대비 (%p)": [record["tissue_delta_previous"][name] for name in TISSUES],
    })
    ratio_col, chart_col = st.columns([1, 1.4])
    ratio_col.dataframe(ratio_frame, hide_index=True, width="stretch",
                        alt="조직별 구성 비율과 직전 방문 대비 변화")
    ratio_chart = alt.Chart(ratio_frame).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("구성 비율 (%):Q", title="상처 내부 구성 비율 (%)"),
        y=alt.Y("조직 / Tissue:N", sort=[TISSUE_NAMES[name] for name in TISSUES], title=None),
        color=alt.Color("조직 / Tissue:N", scale=alt.Scale(domain=[TISSUE_NAMES[name] for name in TISSUES],
            range=[TISSUE_COLORS[name] for name in TISSUES]), legend=None),
        tooltip=["조직 / Tissue", alt.Tooltip("구성 비율 (%):Q", format=".2f")],
    ).properties(height=220)
    chart_col.altair_chart(ratio_chart, width="stretch", alt="상처 내부 조직별 구성 비율")
    st.caption("비율은 영상 속 픽셀에서 계산한 값이며, 실제 물리적 상처 면적이나 임상적 회복률이 아닙니다.")

    if visit_number > 1 and previous_rgb is not None:
        st.markdown("#### 이전 방문과 현재 사진 비교")
        before, after = st.columns(2)
        before.image(_fit_preview(previous_rgb), caption=f"{visit_number - 1}번째 방문",
                     width="stretch", alt="직전 방문에 업로드한 원본 상처 사진")
        after.image(_fit_preview(rgb), caption=f"{visit_number}번째 방문",
                    width="stretch", alt="현재 방문에 업로드한 원본 상처 사진")
    elif visit_number == 1:
        st.info("첫 번째 등록입니다. 비교할 이전 방문 기록이 없습니다.")


def _show_result(root: Path, user_id: str, record: dict) -> None:
    visit_number = int(record["visit"])
    _, rgb, wound_mask, tissue_mask = _load_saved_visit(root, user_id, visit_number)
    previous_rgb = None
    if visit_number > 1:
        _, previous_rgb, _, _ = _load_saved_visit(root, user_id, visit_number - 1)
    _render_result(user_id, record, rgb, wound_mask, tissue_mask, previous_rgb)


def _show_history(root: Path, user_id: str, profile: dict) -> None:
    visits = profile.get("visits", [])
    if not visits:
        st.info("아직 분석 기록이 없습니다.")
        return
    st.markdown("#### 방문별 분석 기록")
    table = pd.DataFrame([{
        "방문": f"{row['visit']}차",
        "등록 시각": row["created_at"],
        "상처 비율 (%)": round(row["wound_ratio"], 2),
        "분석 방식": "이전 기록 반영" if row["personalized"] else "사진 기준 분석",
    } for row in reversed(visits)])
    st.dataframe(table, hide_index=True, width="stretch", alt="이 ID로 저장된 방문별 상처 분석 기록")

    wound_df = pd.DataFrame([{
        "방문": f"{row['visit']}차",
        "등록 시각": row["created_at"],
        "상처 영역 비율 (%)": row["wound_ratio"],
    } for row in visits])
    st.markdown("#### 방문별 상처 영역 변화")
    st.line_chart(wound_df, x="등록 시각", y="상처 영역 비율 (%)",
                  y_label="영상 대비 상처 비율 (%)",
                  alt="등록 시각에 따른 영상 기반 상처 영역 비율 변화")

    tissue_df = pd.DataFrame([{"방문": f"{row['visit']}차", **{
        TISSUE_NAMES[name]: row["tissue_ratios"][name] for name in TISSUES
    }} for row in visits])
    if len(tissue_df) > 0:
        long = tissue_df.melt(id_vars="방문", var_name="조직", value_name="구성 비율 (%)")
        stack = alt.Chart(long).mark_bar().encode(
            x=alt.X("방문:N", sort=None, title="방문 순서"),
            y=alt.Y("구성 비율 (%):Q", stack="normalize", axis=alt.Axis(format="%"), title="구성 비율"),
            color=alt.Color("조직:N", scale=alt.Scale(domain=[TISSUE_NAMES[name] for name in TISSUES],
                range=[TISSUE_COLORS[name] for name in TISSUES]), title="조직"),
            tooltip=["방문", "조직", alt.Tooltip("구성 비율 (%):Q", format=".2f")],
        ).properties(height=300)
        st.altair_chart(stack, width="stretch", alt="방문별 조직 구성의 100퍼센트 누적 변화")

    selected = st.selectbox("기록을 열 방문으로 선택", [int(row["visit"]) for row in reversed(visits)],
                            format_func=lambda value: f"{value}차 방문", key="portal_history_visit")
    record = next(row for row in visits if int(row["visit"]) == selected)
    _show_result(root, user_id, record)


def render_patient_portal(root: Path) -> bool:
    """Render the upload-first local workflow. Return True when it owns the page."""
    if not st.session_state.get("mip_local_storage", False):
        st.info("개인 상처 사진과 장기 기록은 로컬 앱에서 사용할 수 있습니다. patient_records는 이 컴퓨터에만 저장됩니다.")
        return False

    st.markdown("""<style>
.block-container{padding-top:2.35rem;max-width:1360px;}
div[data-testid="stHeadingWithActionElements"] h1{font-size:1.85rem!important;line-height:1.25!important;margin:.2rem 0 .35rem!important;}
div[data-testid="stHeadingWithActionElements"] h3{font-size:1.12rem!important;line-height:1.35!important;margin:.9rem 0 .45rem!important;}
div[data-testid="stMarkdownContainer"] h3{font-size:1.12rem!important;line-height:1.35!important;margin:.9rem 0 .45rem!important;}
div[data-testid="stMarkdownContainer"] h4{font-size:1rem!important;line-height:1.35!important;margin:.75rem 0 .35rem!important;}
.portal-profile{display:flex;align-items:center;gap:.65rem;background:#f5f6f7;border:1px solid #e3e6e8;border-radius:12px;padding:.72rem .9rem;margin:.55rem 0 .7rem;}
.portal-profile strong{font-size:1rem;color:#263746;}
.portal-badge{font-size:.75rem;font-weight:650;color:#665225;background:#f4e7b7;border-radius:999px;padding:.2rem .58rem;}
.portal-note{font-size:.78rem;color:#74808a;line-height:1.45;margin:.25rem 0 .7rem;}
.wm-brand{font-size:1.35rem;font-weight:700;letter-spacing:-.02em;color:#fff;margin:.35rem 0 .2rem;}
.wm-local-note{font-size:.76rem;color:#aeb9c5;line-height:1.5;margin-top:.6rem;}
</style>""", unsafe_allow_html=True)
    st.title("나의 상처 관리")
    st.caption("상처 사진을 등록하고 방문별 변화를 확인하세요.")
    with st.form("portal_user_form", border=False):
        user_text = st.text_input("사용자 ID", key="portal_user_id_input", max_chars=40)
        lookup_col, register_col = st.columns(2)
        lookup = lookup_col.form_submit_button("기존 사용자 조회", icon=":material/person_search:", width="stretch")
        register = register_col.form_submit_button("신규 ID 등록", type="primary", icon=":material/person_add:", width="stretch")
    if lookup or register:
        try:
            user_id = _valid_user_id(user_text)
            saved_users = _read_registry(root)["patients"]
            existing_id = next(
                (saved_id for saved_id in saved_users if saved_id.casefold() == user_id.casefold()),
                None,
            )
            st.session_state.pop("portal_active_user", None)
            st.session_state.pop("portal_last_result", None)
            if lookup and not existing_id:
                st.error("저장된 ID가 없습니다. 처음 이용하시는 경우 ‘신규 ID 등록’을 눌러 주세요.")
                return True
            if register and existing_id:
                st.error("이미 등록된 ID입니다. 기존 사용자 조회를 선택해 주세요.")
                return True
            st.session_state["portal_active_user"] = existing_id or user_id
        except ValueError as error:
            st.error(str(error))
            return True

    user_id = st.session_state.get("portal_active_user")
    if not user_id:
        st.caption("ID를 입력하면 기존 기록을 불러오거나 신규 사용자의 첫 방문을 등록할 수 있습니다.")
        return True

    try:
        user_id = _valid_user_id(user_id)
        registry = _read_registry(root)
    except (ValueError, OSError, json.JSONDecodeError) as error:
        st.error(f"저장 기록을 읽을 수 없습니다: {error}")
        return True

    profile = registry["patients"].get(user_id)
    status = "기존 사용자" if profile else "신규 사용자"
    st.markdown(
        f"<div class='portal-profile'><span class='portal-badge'>{status}</span><strong>{user_id}</strong></div>",
        unsafe_allow_html=True,
    )
    st.markdown("<div class='portal-note'>ID만으로 기록을 조회합니다. 이 컴퓨터를 함께 쓰는 사람도 기록을 볼 수 있으니 개인 컴퓨터에서 사용하세요.</div>", unsafe_allow_html=True)

    if profile:
        mode = profile["mode"]
        st.caption(f"저장된 방문 {len(profile.get('visits', []))}회 · 다음 사진은 {len(profile.get('visits', [])) + 1}번째 방문으로 추가됩니다.")
    else:
        mode = "global"

    # Show saved visit images and trends as soon as an existing ID is opened,
    # before offering the next upload form.
    if profile and profile.get("visits"):
        st.divider()
        st.markdown("#### 이전 방문 기록")
        _show_history(root, user_id, profile)
        st.divider()

    visit_number = len(profile["visits"]) + 1 if profile else 1
    st.markdown("#### 새 방문 사진 등록")
    st.caption("가능하면 촬영 거리, 각도, 조명을 이전과 비슷하게 맞춰 주세요.")
    with st.form(f"portal_upload_form_{hashlib.sha256(user_id.encode()).hexdigest()[:10]}_{visit_number}", border=True):
        image_upload = st.file_uploader(
            "상처 사진 업로드 (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"],
            key=f"portal_image_{hashlib.sha256(user_id.encode()).hexdigest()[:10]}_{visit_number}",
        )
        submit = st.form_submit_button("상처 분석 시작", type="primary", icon=":material/play_arrow:", width="stretch")

    if submit:
        st.session_state.pop("portal_last_result", None)
        try:
            with st.spinner("상처 영역과 내부 조직을 분석하고 있습니다..."):
                record = _run_analysis(root, user_id, mode, image_upload)
            st.session_state["portal_last_result"] = record
            st.success(f"{visit_number}번째 방문의 분석 결과를 저장했습니다.")
        except Exception as error:
            st.error(f"분석 또는 저장에 실패했습니다: {error}")

    if submit and st.session_state.get("portal_last_result"):
        st.divider()
        st.markdown("#### 이번 방문의 분석 결과")
        _show_result(root, user_id, st.session_state["portal_last_result"])
    return True


def _predict_uploaded_global(rgb: np.ndarray, root: Path) -> dict:
    from src.inference import predict_image

    a_predictor, b_engine, inference_lock = _get_engines(str(root.resolve()))
    with tempfile.TemporaryDirectory(prefix="wound_cloud_session_") as temp_dir:
        image_path = Path(temp_dir) / "input.png"
        Image.fromarray(rgb).save(image_path)
        with inference_lock:
            prediction = predict_image(
                a_predictor.model,
                image_path,
                a_predictor.device,
                image_size=a_predictor.config["image_size"],
                threshold=a_predictor.config["threshold"],
            )
            wound_mask = (prediction["original_mask"] > 0).astype(np.uint8) * 255
            tissue_result = b_engine.predict_global(rgb=rgb, wound_mask=wound_mask)
    return {
        "wound_mask": wound_mask,
        "tissue_mask": tissue_result["mask"],
        "tissue_ratios": tissue_result["ratios"],
    }


def _show_cloud_history(user_id: str, visits: list[dict]) -> None:
    if not visits:
        st.caption("아직 등록한 사진이 없습니다. 아래에서 첫 사진을 추가해 주세요.")
        return
    st.markdown("#### 방문별 분석 기록")
    table = pd.DataFrame([{
        "방문": f"{row['visit']}번째",
        "등록 시각": row["created_at"],
        "상처 비율 (%)": round(row["wound_ratio"], 2),
    } for row in reversed(visits)])
    st.dataframe(table, hide_index=True, width="stretch", alt="현재 세션의 방문별 분석 기록")

    wound_df = pd.DataFrame([{
        "등록 시각": row["created_at"],
        "상처 영역 비율 (%)": row["wound_ratio"],
    } for row in visits])
    st.markdown("#### 방문별 상처 영역 변화")
    st.line_chart(wound_df, x="등록 시각", y="상처 영역 비율 (%)",
                  y_label="영상 대비 상처 비율 (%)",
                  alt="방문별 상처 영역 비율 변화")

    tissue_df = pd.DataFrame([{"방문": f"{row['visit']}번째", **{
        TISSUE_NAMES[name]: row["tissue_ratios"][name] for name in TISSUES
    }} for row in visits])
    long = tissue_df.melt(id_vars="방문", var_name="조직 / Tissue", value_name="구성 비율 (%)")
    chart = alt.Chart(long).mark_bar().encode(
        x=alt.X("방문:N", sort=None, title="방문 순서"),
        y=alt.Y("구성 비율 (%):Q", stack="normalize", axis=alt.Axis(format="%"), title="구성 비율"),
        color=alt.Color("조직 / Tissue:N", scale=alt.Scale(
            domain=[TISSUE_NAMES[name] for name in TISSUES],
            range=[TISSUE_COLORS[name] for name in TISSUES]), title="조직 / Tissue"),
        tooltip=["방문", "조직 / Tissue", alt.Tooltip("구성 비율 (%):Q", format=".2f")],
    ).properties(height=280)
    st.altair_chart(chart, width="stretch", alt="방문별 조직 구성 변화")

    selected = st.selectbox(
        "이전 결과 보기",
        [int(row["visit"]) for row in reversed(visits)],
        format_func=lambda value: f"{value}번째 방문",
        key="cloud_history_visit",
    )
    record = next(row for row in visits if int(row["visit"]) == selected)
    previous_rgb = visits[selected - 2]["rgb"] if selected > 1 else None
    _render_result(user_id, record, record["rgb"], record["wound_mask"],
                   record["tissue_mask"], previous_rgb)


def render_cloud_portal(root: Path) -> bool:
    """Upload-first web demo; records live only in the current browser session."""
    st.markdown("""<style>
.block-container{padding-top:2.35rem;max-width:1360px;}
div[data-testid="stHeadingWithActionElements"] h1{font-size:1.85rem!important;line-height:1.25!important;}
div[data-testid="stHeadingWithActionElements"] h3,div[data-testid="stMarkdownContainer"] h3{font-size:1.12rem!important;line-height:1.35!important;}
div[data-testid="stMarkdownContainer"] h4{font-size:1rem!important;line-height:1.35!important;}
.portal-profile{display:flex;align-items:center;gap:.65rem;background:#f5f6f7;border:1px solid #e3e6e8;border-radius:12px;padding:.72rem .9rem;margin:.55rem 0 .7rem;}
.portal-profile strong{font-size:1rem;color:#263746;}
.portal-badge{font-size:.75rem;font-weight:650;color:#665225;background:#f4e7b7;border-radius:999px;padding:.2rem .58rem;}
.portal-note{font-size:.78rem;color:#74808a;line-height:1.45;margin:.25rem 0 .7rem;}
</style>""", unsafe_allow_html=True)
    st.title("나의 상처 관리")
    st.caption("상처 사진을 등록하고 방문별 변화를 확인하세요.")
    st.info("웹 시연용 모드입니다. 이미지와 기록은 현재 브라우저 세션에만 보관되며, 앱을 닫거나 재시작하면 사라질 수 있습니다.", icon=":material/info:")

    users = st.session_state.setdefault("cloud_patient_visits", {})
    with st.form("cloud_user_form", border=False):
        user_text = st.text_input("사용자 ID", key="cloud_user_id_input", max_chars=40)
        lookup_col, register_col = st.columns(2)
        lookup = lookup_col.form_submit_button("기존 사용자 조회", icon=":material/person_search:", width="stretch")
        register = register_col.form_submit_button("신규 ID 등록", type="primary", icon=":material/person_add:", width="stretch")
    if lookup or register:
        try:
            user_id = _valid_user_id(user_text)
            saved_id = next((item for item in users if item.casefold() == user_id.casefold()), None)
            st.session_state.pop("cloud_active_user", None)
            if lookup and not saved_id:
                st.error("이 브라우저 세션에 해당 ID의 기록이 없습니다. 새 ID라면 신규 등록을 눌러 주세요.")
                return True
            if register and saved_id:
                st.error("이미 사용 중인 ID입니다. 기존 사용자 조회를 선택해 주세요.")
                return True
            user_id = saved_id or user_id
            users.setdefault(user_id, [])
            st.session_state["cloud_active_user"] = user_id
        except ValueError as error:
            st.error(str(error))
            return True

    user_id = st.session_state.get("cloud_active_user")
    if not user_id:
        st.caption("기존 ID를 조회하거나 새 ID를 등록해 시연을 시작하세요.")
        return True
    visits = users.setdefault(user_id, [])
    st.markdown(
        f"<div class='portal-profile'><span class='portal-badge'>{'기존 사용자' if visits else '신규 사용자'}</span><strong>{user_id}</strong></div>",
        unsafe_allow_html=True,
    )
    st.markdown("#### 이전 방문 기록")
    _show_cloud_history(user_id, visits)

    visit_number = len(visits) + 1
    st.divider()
    st.markdown("#### 새 방문 사진 등록")
    st.caption("가능하면 촬영 거리, 각도, 조명을 이전과 비슷하게 맞춰 주세요.")
    with st.form(f"cloud_upload_form_{hashlib.sha256(user_id.encode()).hexdigest()[:10]}_{visit_number}", border=True):
        image_upload = st.file_uploader(
            "상처 사진 업로드 (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"],
            key=f"cloud_image_{hashlib.sha256(user_id.encode()).hexdigest()[:10]}_{visit_number}",
        )
        submit = st.form_submit_button("상처 분석 시작", type="primary", icon=":material/play_arrow:", width="stretch")

    if submit:
        try:
            with st.spinner("상처 영역과 내부 조직을 분석하고 있습니다..."):
                rgb = _read_image(image_upload)
                output = _predict_uploaded_global(rgb, root)
            previous = visits[-1] if visits else None
            ratios = {name: float(output["tissue_ratios"].get(name, 0.0)) for name in TISSUES}
            wound_ratio = float(np.count_nonzero(output["wound_mask"]) / output["wound_mask"].size * 100.0)
            record = {
                "visit": visit_number,
                "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "wound_ratio": wound_ratio,
                "first_wound_delta": wound_ratio - float(visits[0]["wound_ratio"]) if visits else 0.0,
                "previous_wound_delta": wound_ratio - float(previous["wound_ratio"]) if previous else 0.0,
                "tissue_ratios": ratios,
                "tissue_delta_previous": {
                    name: ratios[name] - float(previous["tissue_ratios"][name]) if previous else 0.0
                    for name in TISSUES
                },
                "personalized": False,
                "rgb": rgb,
                "wound_mask": output["wound_mask"],
                "tissue_mask": output["tissue_mask"],
            }
            visits.append(record)
            st.success(f"{visit_number}번째 방문의 분석 결과를 준비했습니다.")
            st.markdown("#### 이번 방문의 분석 결과")
            previous_rgb = previous["rgb"] if previous else None
            _render_result(user_id, record, rgb, record["wound_mask"], record["tissue_mask"], previous_rgb)
        except Exception as error:
            st.error(f"분석을 완료하지 못했습니다: {error}")
    return True


def render_cloud_longitudinal(root: Path) -> bool:
    user_id = st.session_state.get("cloud_active_user")
    if not user_id:
        st.info("먼저 ‘통합 상처 분석’ 메뉴에서 ID를 조회하거나 등록해 주세요.")
        return True
    visits = st.session_state.get("cloud_patient_visits", {}).get(user_id, [])
    st.header("나의 상처 변화 추적")
    st.caption(f"{user_id} · 이 브라우저 세션에서 {len(visits)}회 등록")
    _show_cloud_history(user_id, visits)
    return True


def render_patient_longitudinal(root: Path) -> bool:
    user_id = st.session_state.get("portal_active_user")
    if not st.session_state.get("mip_local_storage"):
        return False
    if not user_id:
        st.info("이 메뉴를 이용하려면 먼저 ‘통합 상처 분석’에서 ID를 입력해 주세요.")
        return True
    profile = _read_registry(root)["patients"].get(user_id)
    if not profile:
        st.info("이 ID에는 저장된 방문 기록이 없습니다. ‘통합 상처 분석’에서 첫 사진을 등록해 주세요.")
        return True
    st.header("나의 상처 변화 추적")
    st.caption(f"{user_id} · {len(profile['visits'])}회 방문")
    _show_history(root, user_id, profile)
    return True


def render_patient_memory(root: Path) -> bool:
    user_id = st.session_state.get("portal_active_user")
    if not st.session_state.get("mip_local_storage"):
        return False
    if not user_id:
        st.info("이 메뉴를 이용하려면 먼저 ‘통합 상처 분석’에서 ID를 입력해 주세요.")
        return True
    profile = _read_registry(root)["patients"].get(user_id)
    if not profile:
        st.info("이 ID에는 저장된 분석 정보가 없습니다. ‘통합 상처 분석’에서 사용자를 등록해 주세요.")
        return True
    st.header("환자별 Temporal Memory")
    if profile["mode"] != "personalized":
        st.info("이 ID는 GT 없이 Global 분석으로 등록되어 환자별 Memory를 사용하지 않습니다.")
        return True
    visits = profile.get("visits", [])
    rows = []
    for record in visits:
        if int(record["visit"]) == 1:
            continue
        a_ref = record["a_memory_reference"]
        selected = int(a_ref.get("selected_visit", -1))
        rows.append({
            "현재 방문": f"{record['visit']}차",
            "A Recent Fixed 참조": f"{selected}차 방문" if selected > 0 else "선택 기준 미충족",
            "A α": round(float(a_ref.get("alpha", 0.0)), 3),
            "B STMF 선택 조직 수": len(record.get("b_memory_selection", [])),
        })
    if not rows:
        st.info("T01 GT Memory가 초기화되었습니다. 다음 방문을 등록하면 실제 참조 흐름이 표시됩니다.")
    else:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     alt="방문별 A/B 환자 Memory 참조 요약")
        flow = ["flowchart LR", '  T01["T01 · GT Memory"]']
        for record in visits[1:]:
            visit = int(record["visit"])
            flow.append(f'  T{visit:02d}["{visit}차 방문"]')
            a_ref = int(record["a_memory_reference"].get("selected_visit", -1))
            if a_ref > 0:
                flow.append(f'  T{a_ref:02d} -->|"A Recent Fixed"| T{visit:02d}')
            sources = sorted({int(item.get("selected_visit", -1)) for item in record.get("b_memory_selection", []) if int(item.get("selected_visit", -1)) > 0})
            for source in sources:
                flow.append(f'  T{source:02d} -->|"B STMF Selective"| T{visit:02d}')
        st.mermaid_chart("\n".join(flow), alt="T01 GT-ээс одоогийн айлчлал хүртэлх A/B Memory урсгал")
    return True
