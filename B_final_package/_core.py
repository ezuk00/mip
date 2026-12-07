from pathlib import Path
import random
import shutil
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet34, ResNet34_Weights
import ast
from scipy.special import softmax
from skimage.color import rgb2lab
from skimage.exposure import equalize_adapthist

from pathlib import Path
ROOT = Path(__file__).resolve().parent

SIZE = 512
NUM_CLASSES = 5
IGNORE = 255
ROI_MARGIN = 0.15

PATCH_MAX = 768
PATCH_FRACTION = 0.60
PATCH_STRIDE = 0.50


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)

STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

MAX_SAMPLES = 10000

CLASSES = {1: 'Epithelial', 2: 'Slough', 3: 'Granulation', 4: 'Necrotic', 5: 'Other'}

PRED_RELIABILITY_FACTOR = 0.5

FIXED_ALPHA = 0.5

MAX_ALPHA = 0.7

MIN_PIXELS = 100

QUERY_CONF = 0.65

UPDATE_CONF = 0.9

UPDATE_MAX_DISTANCE = 3.0


global_path = (
    ROOT / "models/multi_prototype"
    / "DirectLabCLAHE_K1.npz"
)

with np.load(
    global_path,
    allow_pickle=False
) as checkpoint:

    assert np.array_equal(
        checkpoint["class_ids"],
        np.arange(1, 6)
    )

    GLOBAL = checkpoint[
        "prototypes"
    ][:, 0, :].astype(np.float32)

    SCALER_MEAN = checkpoint[
        "scaler_mean"
    ].astype(np.float32)

    SCALER_SCALE = checkpoint[
        "scaler_scale"
    ].astype(np.float32)

assert GLOBAL.shape == (5, 3)
assert SCALER_MEAN.shape == (3,)
assert SCALER_SCALE.shape == (3,)

assert np.isfinite(GLOBAL).all()
assert np.isfinite(SCALER_MEAN).all()
assert np.isfinite(SCALER_SCALE).all()
assert np.all(SCALER_SCALE > 0)


class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True), nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.block(x)

class DecoderBlock(nn.Module):

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.conv = DoubleConv(in_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class ResNetUNet(nn.Module):

    def __init__(self, pretrained=True):
        super().__init__()
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        encoder = resnet34(weights=weights)
        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.pool = encoder.maxpool
        self.enc1 = encoder.layer1
        self.enc2 = encoder.layer2
        self.enc3 = encoder.layer3
        self.enc4 = encoder.layer4
        self.dec4 = DecoderBlock(512, 256, 256)
        self.dec3 = DecoderBlock(256, 128, 128)
        self.dec2 = DecoderBlock(128, 64, 64)
        self.dec1 = DecoderBlock(64, 64, 32)
        self.head = nn.Conv2d(32, NUM_CLASSES, kernel_size=1)

    def forward(self, x):
        input_size = x.shape[-2:]
        s0 = self.stem(x)
        s1 = self.enc1(self.pool(s0))
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)
        x = self.dec4(s4, s3)
        x = self.dec3(x, s2)
        x = self.dec2(x, s1)
        x = self.dec1(x, s0)
        logits = self.head(x)
        return F.interpolate(logits, size=input_size, mode='bilinear', align_corners=False)

def geometry(h, w):
    scale = SIZE / max(h, w)
    nh = max(1, round(h * scale))
    nw = max(1, round(w * scale))
    top = (SIZE - nh) // 2
    left = (SIZE - nw) // 2
    return (nh, nw, top, left)

def prepare_image(rgb):
    h, w = rgb.shape[:2]
    nh, nw, top, left = geometry(h, w)
    resized = np.array(Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR))
    canvas = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = resized
    return canvas

def image_tensor(rgb):
    x = rgb.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float()

def wound_bbox(wound):
    h, w = wound.shape
    yy, xx = np.where(wound)
    if len(yy) == 0:
        return (0, h, 0, w)
    y0 = int(yy.min())
    y1 = int(yy.max()) + 1
    x0 = int(xx.min())
    x1 = int(xx.max()) + 1
    bh = y1 - y0
    bw = x1 - x0
    margin_y = max(1, round(bh * ROI_MARGIN))
    margin_x = max(1, round(bw * ROI_MARGIN))
    y0 = max(0, y0 - margin_y)
    y1 = min(h, y1 + margin_y)
    x0 = max(0, x0 - margin_x)
    x1 = min(w, x1 + margin_x)
    return (y0, y1, x0, x1)

def crop_wound(rgb, wound, tissue=None):
    y0, y1, x0, x1 = wound_bbox(wound)
    cropped_rgb = rgb[y0:y1, x0:x1]
    cropped_wound = wound[y0:y1, x0:x1]
    if tissue is None:
        return (cropped_rgb, cropped_wound, (y0, y1, x0, x1))
    cropped_tissue = tissue[y0:y1, x0:x1]
    return (cropped_rgb, cropped_wound, cropped_tissue, (y0, y1, x0, x1))

@torch.inference_mode()
def get_logits(model, rgb):
    h, w = rgb.shape[:2]
    prepared = prepare_image(rgb)
    x = image_tensor(prepared).unsqueeze(0).to(DEVICE)
    logits = model(x)[0].cpu()
    nh, nw, top, left = geometry(h, w)
    logits = logits[:, top:top + nh, left:left + nw]
    restored = []
    for c in range(NUM_CLASSES):
        channel = F.interpolate(logits[c:c + 1].unsqueeze(0), size=(h, w), mode='bilinear', align_corners=False)
        restored.append(channel[0, 0].numpy())
    return np.stack(restored, axis=-1)

def get_original_prob(rgb, wound):
    logits = get_logits(original_model, rgb)
    prob = softmax(logits[wound], axis=1)
    return prob.astype(np.float32)

def get_roi_prob(rgb, wound):
    y0, y1, x0, x1 = wound_bbox(wound)
    crop_rgb = rgb[y0:y1, x0:x1]
    crop_mask = wound[y0:y1, x0:x1]
    logits = get_logits(roi_model, crop_rgb)
    assert crop_mask.sum() == wound.sum()
    prob = softmax(logits[crop_mask], axis=1)
    return prob.astype(np.float32)

def patch_size(h, w):
    return max(1, min(PATCH_MAX, round(max(h, w) * PATCH_FRACTION)))

def window_positions(length, patch):
    if length <= patch:
        return [0]
    stride = max(1, round(patch * PATCH_STRIDE))
    positions = list(range(0, length - patch + 1, stride))
    last = length - patch
    if positions[-1] != last:
        positions.append(last)
    return positions

@torch.inference_mode()
def predict_patch_probability(model, rgb):
    h, w = rgb.shape[:2]
    nh, nw, top, left = geometry(h, w)
    x = image_tensor(prepare_image(rgb)).unsqueeze(0).to(DEVICE)
    logits = model(x)
    logits = logits[:, :, top:top + nh, left:left + nw].cpu()
    logits = F.interpolate(logits, size=(h, w), mode='bilinear', align_corners=False)
    probability = torch.softmax(logits, dim=1)[0].numpy()
    return probability

@torch.inference_mode()
def predict_patch_scores(model, rgb, wound):
    crgb, cwound, box = crop_wound(rgb, wound)
    y0, y1, x0, x1 = box
    h, w = cwound.shape
    side = patch_size(h, w)
    ph = min(side, h)
    pw = min(side, w)
    ys = window_positions(h, ph)
    xs = window_positions(w, pw)
    wy = np.maximum(np.hanning(ph), 0.1).astype(np.float32)
    wx = np.maximum(np.hanning(pw), 0.1).astype(np.float32)
    blend = wy[:, None] * wx[None, :]
    n = int(cwound.sum())
    output = np.zeros(wound.shape, dtype=np.uint8)
    if n == 0:
        return output
    index_map = np.full((h, w), -1, dtype=np.int32)
    index_map[cwound] = np.arange(n, dtype=np.int32)
    scores = np.zeros((n, NUM_CLASSES), dtype=np.float32)
    coverage = np.zeros(n, dtype=np.float32)
    for py in ys:
        for px in xs:
            ey = py + ph
            ex = px + pw
            patch_wound = cwound[py:ey, px:ex]
            if not patch_wound.any():
                continue
            patch_rgb = crgb[py:ey, px:ex]
            probability = predict_patch_probability(model, patch_rgb)
            ids = index_map[py:ey, px:ex][patch_wound]
            weights = blend[patch_wound]
            scores[ids] += probability[:, patch_wound].T * weights[:, None]
            coverage[ids] += weights
    assert np.all(coverage > 0), 'Uncovered wound pixels'
    scores /= coverage[:, None]
    assert np.isfinite(scores).all()
    assert np.allclose(scores.sum(axis=1), 1.0, atol=0.0001)
    cropped_prediction = np.zeros((h, w), dtype=np.uint8)
    cropped_prediction[cwound] = scores.argmax(axis=1) + 1
    output[y0:y1, x0:x1] = cropped_prediction
    assert np.array_equal(output > 0, wound)
    return scores

def make_lab(rgb):
    lab = rgb2lab(rgb.astype(np.float32) / 255.0).astype(np.float32)
    lab[:, :, 0] = equalize_adapthist(np.clip(lab[:, :, 0] / 100.0, 0, 1), clip_limit=0.01) * 100.0
    return lab

def standardize(features):
    return ((features - SCALER_MEAN) / SCALER_SCALE).astype(np.float32)

def sample_center(features):
    if len(features) > MAX_SAMPLES:
        ids = rng.choice(len(features), MAX_SAMPLES, replace=False)
        features = features[ids]
    return features.mean(axis=0).astype(np.float32)

def prototype_prob(z, centers):
    distances = ((z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return softmax(-distances / 2.0, axis=1).astype(np.float32)

def fuse(global_prob, proto_prob, alpha):
    return (1.0 - alpha[None, :]) * global_prob + alpha[None, :] * proto_prob

def new_memory(pid, visit, cid, center, count, confidence, source_type):
    reliability = 1.0 if source_type == 'GT' else PRED_RELIABILITY_FACTOR * confidence
    item = {'visit': int(visit), 'class_id': int(cid), 'center': center.copy(), 'pixels': int(count), 'confidence': float(confidence), 'reliability': float(reliability), 'source': source_type}
    memory_log.append({'patient_id': pid, 'visit': int(visit), 'class_id': int(cid), 'class_name': CLASSES[cid], 'pixels': int(count), 'confidence': float(confidence), 'reliability': float(reliability), 'source': source_type, 'feature_L': float(center[0]), 'feature_a': float(center[1]), 'feature_b': float(center[2])})
    return item

def select_prototypes(pid, visit, z, prob, mode):
    centers = GLOBAL.copy()
    alpha = np.zeros(5, dtype=np.float32)
    predicted_class = prob.argmax(axis=1) + 1
    confidence = prob.max(axis=1)
    for cid in CLASSES:
        j = cid - 1
        candidates = [item for item in memory[pid][cid] if item['visit'] < visit]
        if mode in ['First_Fixed', 'First_Adaptive']:
            candidates = [item for item in candidates if item['source'] == 'GT' and item['visit'] == 1]
        confident = (predicted_class == cid) & (confidence >= QUERY_CONF)
        count = int(confident.sum())
        chosen = None
        d_global = np.nan
        d_memory = np.nan
        if candidates:
            if mode == 'First_Fixed':
                chosen = candidates[0]
                centers[j] = chosen['center']
                alpha[j] = FIXED_ALPHA
            elif count >= MIN_PIXELS:
                q = z[confident].mean(axis=0)
                d_global = float(np.linalg.norm(q - GLOBAL[j]))

                def suitability(item):
                    d = float(np.linalg.norm(q - item['center']))
                    improvement = max(0.0, (d_global - d) / max(d_global, 1e-06))
                    return improvement * item['reliability']
                if mode == 'Latest_Memory':
                    chosen = max(candidates, key=lambda x: x['visit'])
                else:
                    chosen = max(candidates, key=suitability)
                d_memory = float(np.linalg.norm(q - chosen['center']))
                improvement = max(0.0, (d_global - d_memory) / max(d_global, 1e-06))
                support_reliability = chosen['pixels'] / (chosen['pixels'] + 1000)
                query_reliability = float(confidence[confident].mean())
                alpha[j] = np.clip(MAX_ALPHA * improvement * support_reliability * query_reliability * chosen['reliability'], 0.0, MAX_ALPHA)
                if alpha[j] > 0:
                    centers[j] = chosen['center']
        selection_log.append({'model': mode, 'patient_id': pid, 'visit': visit, 'class_id': cid, 'class_name': CLASSES[cid], 'memory_candidates': len(candidates), 'query_pixels': count, 'selected_visit': chosen['visit'] if chosen else -1, 'selected_source': chosen['source'] if chosen else 'NONE', 'global_distance': d_global, 'memory_distance': d_memory, 'alpha': float(alpha[j])})
    return (centers, alpha)

def update_memory(pid, visit, z, p_original, p_roi, p_global, p_patch):
    label_original = p_original.argmax(axis=1) + 1
    label_roi = p_roi.argmax(axis=1) + 1
    label_global = p_global.argmax(axis=1) + 1
    confidence = p_global.max(axis=1)
    agreement = (label_original == label_roi) & (label_original == label_global) & (label_global == p_patch.argmax(axis=1) + 1)
    for cid in CLASSES:
        eligible = agreement & (label_global == cid) & (confidence >= UPDATE_CONF)
        count = int(eligible.sum())
        accepted = False
        distance = np.nan
        mean_confidence = np.nan
        reason = 'Insufficient pixels'
        if count >= MIN_PIXELS:
            center = sample_center(z[eligible])
            distance = float(np.linalg.norm(center - GLOBAL[cid - 1]))
            mean_confidence = float(confidence[eligible].mean())
            if distance <= UPDATE_MAX_DISTANCE:
                memory[pid][cid].append(new_memory(pid, visit, cid, center, count, mean_confidence, 'PRED'))
                accepted = True
                reason = 'Accepted'
            else:
                reason = 'Feature distance'
        update_log.append({'patient_id': pid, 'visit': visit, 'class_id': cid, 'class_name': CLASSES[cid], 'eligible_pixels': count, 'confidence': mean_confidence, 'distance': distance, 'accepted': accepted, 'reason': reason})

ORIGINAL_MODEL_VARIABLE = 'original_model'
ROI_MODEL_VARIABLE = 'roi_model'
