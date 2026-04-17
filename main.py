"""
Python 3.12 가상환경 예시:
  python -m venv .venv
  .venv\Scripts\activate

필수 패키지 설치:
  pip install fastapi uvicorn python-multipart opencv-python numpy ultralytics torch transformers pillow

서버 실행:
  uvicorn main:app --reload
"""

from __future__ import annotations

from typing import List, Dict, Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from PIL import Image
from transformers import pipeline
from ultralytics import YOLO

app = FastAPI(
    title="ChikChik Bopok AI Backend",
    description="실시간 카메라 프레임 기반 객체 탐지/거리 추정 API",
    version="0.1.0",
)


# 서비스 시작 시 1회 로드하여 추론 지연을 줄입니다.
yolo_model = YOLO("yolov8n.pt")
try:
    # 최초 1회 모델 다운로드가 필요할 수 있습니다.
    depth_estimator = pipeline("depth-estimation", model="LiheYoung/depth-anything-small-hf")
except Exception:
    depth_estimator = None


# --- 카메라별 깊이 보정 파라미터 ---
# 역수 모델: D(m) = A / d_rel + B
# 아래 두 점은 실측값으로 교체해 캘리브레이션하세요.
CALIB_P1_REL = 0.32
CALIB_P1_M = 1.0
CALIB_P2_REL = 0.12
CALIB_P2_M = 3.0


def derive_inverse_calibration(
    p1_rel: float,
    p1_m: float,
    p2_rel: float,
    p2_m: float,
) -> tuple[float, float]:
    """
    두 실측점으로 역수 모델 D = A / d_rel + B의 A,B를 계산합니다.
    """
    eps = 1e-6
    x1 = 1.0 / max(p1_rel, eps)
    x2 = 1.0 / max(p2_rel, eps)
    denom = (x1 - x2)
    if abs(denom) < eps:
        # 분모가 0에 가까우면 안전한 기본값 사용
        return 1.0, 0.0
    a = (p1_m - p2_m) / denom
    b = p1_m - a * x1
    return float(a), float(b)


CALIB_A, CALIB_B = derive_inverse_calibration(
    CALIB_P1_REL,
    CALIB_P1_M,
    CALIB_P2_REL,
    CALIB_P2_M,
)


class CalibrationRequest(BaseModel):
    p1_rel: float = Field(..., gt=0.0, description="실측 포인트1의 상대 깊이")
    p1_m: float = Field(..., gt=0.0, description="실측 포인트1의 실제 거리(m)")
    p2_rel: float = Field(..., gt=0.0, description="실측 포인트2의 상대 깊이")
    p2_m: float = Field(..., gt=0.0, description="실측 포인트2의 실제 거리(m)")


def decode_image_bytes_to_bgr(image_bytes: bytes) -> np.ndarray:
    """이미지 바이트를 메모리에서 바로 OpenCV BGR 배열로 디코딩합니다."""
    np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr_image = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    if bgr_image is None:
        raise ValueError("유효한 이미지로 디코딩할 수 없습니다.")
    return bgr_image


def estimate_distance_from_lite_mono_like_mapping(
    bbox_xyxy: List[float],
    image_shape: tuple[int, int, int],
) -> float:
    """
    Lite-Mono로 얻은 깊이맵을 사용해 거리로 맵핑한다고 가정한 스켈레톤 함수입니다.
    실제 프로젝트에서는 depth map 픽셀값/캘리브레이션 파라미터 기반으로 교체하세요.
    """
    x1, y1, x2, y2 = bbox_xyxy
    box_height = max(y2 - y1, 1.0)
    img_h = image_shape[0]

    # 임시 휴리스틱: 화면에서 크게 보일수록 더 가깝다고 가정
    normalized_height = box_height / max(img_h, 1)
    pseudo_distance = 8.0 - (normalized_height * 6.0)
    return round(float(max(0.5, min(8.0, pseudo_distance))), 2)


def build_depth_map_with_depth_anything(image_bgr: np.ndarray) -> np.ndarray | None:
    """Depth Anything으로 depth map(가까울수록 큰 값)을 생성합니다."""
    if depth_estimator is None:
        return None

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)
    depth_output = depth_estimator(pil_image)
    depth_pil = depth_output["depth"]
    depth_np = np.array(depth_pil, dtype=np.float32)
    if depth_np.size == 0:
        return None

    if depth_np.shape[:2] != image_bgr.shape[:2]:
        depth_np = cv2.resize(
            depth_np,
            (image_bgr.shape[1], image_bgr.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    # 깊이값이 클수록 "가깝다"는 방향으로 사용하기 위해 역정규화
    depth_norm = cv2.normalize(depth_np, None, 0, 1, cv2.NORM_MINMAX)
    closeness = 1.0 - depth_norm
    return closeness


def estimate_distance_from_depth_map(
    bbox_xyxy: List[float],
    depth_map: np.ndarray,
) -> float:
    """bbox 내부(하단 중심 영역)의 depth를 사용해 거리(m)를 추정합니다."""
    h, w = depth_map.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    x1_i = max(0, min(w - 1, int(x1)))
    x2_i = max(0, min(w, int(x2)))
    y1_i = max(0, min(h - 1, int(y1)))
    y2_i = max(0, min(h, int(y2)))

    if x2_i <= x1_i or y2_i <= y1_i:
        return 8.0

    box_h = y2_i - y1_i
    y_start = y1_i + int(box_h * 0.6)
    y_start = max(y1_i, min(y2_i - 1, y_start))
    roi = depth_map[y_start:y2_i, x1_i:x2_i]
    if roi.size == 0:
        roi = depth_map[y1_i:y2_i, x1_i:x2_i]
    if roi.size == 0:
        return 8.0

    median_closeness = float(np.median(roi))
    # closeness(0~1, 가까울수록 큼)를 d_rel로 사용해 역수 보정식 적용
    eps = 1e-4
    d_rel = max(median_closeness, eps)
    distance = (CALIB_A / d_rel) + CALIB_B
    return round(float(max(0.5, min(8.0, distance))), 2)


def run_detection_and_distance_estimation(image_bgr: np.ndarray) -> List[Dict[str, Any]]:
    """YOLO 탐지 결과를 Flutter 친화적인 List[Dict]로 변환합니다."""
    depth_map = build_depth_map_with_depth_anything(image_bgr)
    yolo_results = yolo_model.predict(
        source=image_bgr,
        conf=0.25,
        iou=0.45,
        verbose=False,
    )

    detections: List[Dict[str, Any]] = []

    for result in yolo_results:
        names = result.names
        boxes = result.boxes
        if boxes is None:
            continue

        for box in boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            xyxy = box.xyxy[0].tolist()

            class_name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
            if depth_map is not None:
                distance_m = estimate_distance_from_depth_map(xyxy, depth_map)
            else:
                distance_m = estimate_distance_from_lite_mono_like_mapping(xyxy, image_bgr.shape)

            detections.append(
                {
                    "class": class_name,
                    "distance_m": distance_m,
                    "confidence": round(conf, 4),
                    "bbox": {
                        "x1": round(float(xyxy[0]), 2),
                        "y1": round(float(xyxy[1]), 2),
                        "x2": round(float(xyxy[2]), 2),
                        "y2": round(float(xyxy[3]), 2),
                    },
                }
            )

    return detections


@app.get("/health")
async def health_check() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/calibration")
async def get_calibration() -> Dict[str, float]:
    """현재 적용 중인 캘리브레이션 상수를 조회합니다."""
    return {
        "A": round(float(CALIB_A), 6),
        "B": round(float(CALIB_B), 6),
        "p1_rel": float(CALIB_P1_REL),
        "p1_m": float(CALIB_P1_M),
        "p2_rel": float(CALIB_P2_REL),
        "p2_m": float(CALIB_P2_M),
    }


@app.post("/calibration")
async def update_calibration(payload: CalibrationRequest) -> Dict[str, Any]:
    """
    런타임에서 역수 모델 D = A / d_rel + B의 상수를 갱신합니다.
    """
    global CALIB_A, CALIB_B, CALIB_P1_REL, CALIB_P1_M, CALIB_P2_REL, CALIB_P2_M

    if abs(payload.p1_rel - payload.p2_rel) < 1e-6:
        raise HTTPException(status_code=400, detail="p1_rel과 p2_rel은 서로 달라야 합니다.")

    calib_a, calib_b = derive_inverse_calibration(
        payload.p1_rel,
        payload.p1_m,
        payload.p2_rel,
        payload.p2_m,
    )

    CALIB_A = calib_a
    CALIB_B = calib_b
    CALIB_P1_REL = payload.p1_rel
    CALIB_P1_M = payload.p1_m
    CALIB_P2_REL = payload.p2_rel
    CALIB_P2_M = payload.p2_m

    return {
        "status": "success",
        "message": "캘리브레이션 상수가 갱신되었습니다.",
        "A": round(float(CALIB_A), 6),
        "B": round(float(CALIB_B), 6),
        "points": {
            "p1": {"d_rel": payload.p1_rel, "distance_m": payload.p1_m},
            "p2": {"d_rel": payload.p2_rel, "distance_m": payload.p2_m},
        },
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> List[Dict[str, Any]]:
    """
    Flutter가 비동기로 전송한 실시간 카메라 프레임(이미지 파일)을 수신하여
    객체(class), 추정 거리(distance_m), bbox를 반환합니다.
    """
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="빈 파일입니다.")

    try:
        image_bgr = decode_image_bytes_to_bgr(image_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    detections = run_detection_and_distance_estimation(image_bgr)
    return detections
