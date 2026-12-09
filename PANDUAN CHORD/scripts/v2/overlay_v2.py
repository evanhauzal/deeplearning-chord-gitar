#!/usr/bin/env python3
"""v2 geometry, feature-mapping, and tracking pipeline for GuitarVision."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import sys
from typing import Optional, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = ROOT / "scripts" / "benchmark_overlay"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import auto_chord_overlay as aco
import calibrated_overlay as co
import chord_overlay as ch
from perspective_tracker import PerspectiveTracker


FRET_COUNT = aco.FRET_COUNT
FRETS = aco.FRETS.copy()  # FRETS[0] = fret 1 (~0.2721), FRETS[3] = fret 4 (1.0)
STRINGS = aco.STRINGS.copy()
GRID = aco.GRID.copy()
UNIT_CORNERS = co.UNIT_CORNERS.copy()
FRET_DISTANCE = co.FRET_DISTANCE


@dataclass
class V2Config:
    name: str = "full_v2"
    relax_indexed_wires: bool = True
    nut_axis_and_endpoint_refine: bool = True
    taper_aware_homography: bool = True
    direct_taper_marks: bool = True
    tracker_v2: bool = True
    nutless_fallback: bool = True
    crop_refine: bool = True
    detect_every: int = 1
    refresh_every: int = 3
    use_outer_nut_gate: bool = False


def _unit_corners_taper(tau: float) -> np.ndarray:
    return np.float32([
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, -0.5 * tau],
        [1.0, 1.0 + 0.5 * tau],
    ])


def refine_fretline_endpoints(line: aco.FretLine, kp_scores: Optional[np.ndarray] = None) -> aco.FretLine:
    """Regularize 6-point string-axis endpoints against interior collinearity & step spacing."""
    pts = np.asarray(line.points, dtype=np.float32).copy()
    if pts.shape != (6, 2):
        return line
    diffs = pts[1:] - pts[:-1]
    step_norms = np.linalg.norm(diffs, axis=1)
    med_step = float(np.median(step_norms))
    if med_step < 1.5:
        return line

    # Fit robust line through interior points 1..4 (or confidence-weighted all points)
    interior = pts[1:5]
    center = interior.mean(axis=0)
    centered = interior - center
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    u = vh[0]
    if float(u @ (pts[4] - pts[1])) < 0:
        u = -u
    perp = np.array([-u[1], u[0]], dtype=np.float32)

    # Check if interior points themselves are clean; estimate robust step from interior steps
    int_steps = np.linalg.norm(pts[2:5] - pts[1:4], axis=1)
    robust_step = float(np.median(int_steps)) if len(int_steps) else med_step
    if robust_step < 1.5:
        robust_step = med_step

    # Check endpoints s6 (idx 0) and s1 (idx 5)
    for end_idx, anchor_idx, sign in ((0, 1, -1.0), (5, 4, 1.0)):
        vec = pts[end_idx] - pts[anchor_idx]
        step_err = abs(float(np.linalg.norm(vec)) - robust_step)
        lat_err = abs(float((pts[end_idx] - center) @ perp))
        low_kp = kp_scores is not None and float(kp_scores[end_idx]) < 0.35
        if lat_err > 0.22 * robust_step or step_err > 0.36 * robust_step or (low_kp and (lat_err > 0.14 * robust_step or step_err > 0.22 * robust_step)):
            pred = pts[anchor_idx] + sign * robust_step * u
            pts[end_idx] = 0.85 * pred + 0.15 * pts[end_idx]

    return aco.FretLine(pts, line.score)


def _consensus_across_and_width(nut: aco.FretLine, frets: Sequence[aco.FretLine]) -> tuple[np.ndarray, float, bool]:
    """Compute robust across-neck unit axis and effective reference width."""
    nut_vec = nut.across
    nut_w = float(nut.width)
    nut_u = nut_vec / max(nut_w, 1e-6)

    vecs = [nut_u * (1.5 * max(nut.score, 0.1) * min(nut_w, 120.0))]
    aligned_frets = []
    for f in frets:
        fw = float(f.width)
        if fw < 8.0:
            continue
        fu = f.across / fw
        dot = float(fu @ nut_u)
        if abs(dot) > 0.72:
            if dot < 0:
                fu = -fu
            vecs.append(fu * (max(f.score, 0.1) * min(fw, 120.0)))
            aligned_frets.append(f)

    axis_sum = np.sum(vecs, axis=0)
    norm = float(np.linalg.norm(axis_sum))
    across_u = (axis_sum / norm) if norm > 1e-6 else nut_u

    # Check if nut width is anomalously short / clipped (e.g. Major/B.jpg nw=25.1)
    nut_clipped = False
    eff_width = nut_w
    if aligned_frets:
        # Sort by distance to nut
        dists = [float(np.linalg.norm(f.center - nut.center)) for f in aligned_frets]
        nearest = [aligned_frets[i] for i in np.argsort(dists)[:3]]
        mw=max(f.width for f in nearest);ns=[f for f in nearest if f.width>=.65*mw];med_near_w = float(np.median([f.width for f in (ns if len(ns)>=2 else nearest)]))
        if nut_w < 0.78 * med_near_w and med_near_w >= 12.0:
            eff_width = med_near_w / 1.04
            nut_clipped = True
    return across_u.astype(np.float32), float(eff_width), nut_clipped


def indexed_wires_v2(
    distances: np.ndarray,
    width: float,
    last_f4: Optional[float] = None,
) -> Optional[tuple[np.ndarray, np.ndarray, float, float, float, float]]:
    """Relaxed 1D projective fret-wire indexing with IRLS refinement."""
    m = len(distances)
    if m < 4:
        return None

    observed = []
    labels = []
    max_i = min(4, m - 2)
    for i in range(max_i):
        for j in range(i + 1, min(i + 6, m)):
            for first in range(0, min(8, FRET_COUNT - 2)):
                max_second = min(first + (j - i) + 4, FRET_COUNT)
                for second in range(first + 1, max_second):
                    observed.append((distances[i], distances[j]))
                    labels.append((first, second))

    if not observed:
        return None

    obs_arr = np.asarray(observed, dtype=np.float64)
    lbl_arr = np.asarray(labels, dtype=np.int64)
    x0, x1 = FRETS[lbl_arr].T
    d0, d1 = obs_arr.T

    denom = (1.0 / x0 - 1.0 / x1)
    slope = (1.0 / d0 - 1.0 / d1) / denom
    intercept = 1.0 / d0 - slope / x0
    with np.errstate(divide="ignore", invalid="ignore"):
        curvature = intercept / slope
    valid = np.isfinite(slope) & np.isfinite(intercept) & (slope > 0) & (curvature >= -0.30) & (curvature < 0.70)
    if not valid.any():
        return None

    slope_v = slope[valid]
    inter_v = intercept[valid]
    curv_v = curvature[valid]

    with np.errstate(divide="ignore", invalid="ignore"):
        predicted = 1.0 / (slope_v[:, None] / FRETS[None, :] + inter_v[:, None])
    finite_pred = np.isfinite(predicted).all(axis=1) & (predicted > 0).all(axis=1)
    if not finite_pred.any():
        return None

    predicted = predicted[finite_pred]
    slope_v = slope_v[finite_pred]
    inter_v = inter_v[finite_pred]
    curv_v = curv_v[finite_pred]

    gaps = np.diff(np.column_stack((np.zeros(len(predicted)), predicted)), axis=1)
    physical = (
        (predicted[:, 0] >= width * 0.12)
        & (predicted[:, 3] >= width * 0.45)
        & (predicted[:, 3] <= width * 7.5)
    )
    if not physical.any():
        return None

    residuals = np.abs(distances[None, None, :] - predicted[:, :, None])
    nearest = residuals.argmin(axis=2)
    min_res = np.take_along_axis(residuals, nearest[:, :, None], axis=2)[..., 0]
    relative = min_res / np.maximum(gaps, 1e-6)
    matches = relative < 0.22
    matches[:, 1:] &= nearest[:, 1:] != nearest[:, :-1]

    match_counts = matches.sum(axis=1)
    good = physical & (match_counts >= 4) & (matches[:, :6].any(axis=1) | (match_counts >= 5))
    if not good.any():
        return None

    scores = (
        (matches * (1.0 - 1.3 * relative)).sum(axis=1)
        + 0.25 * matches[:, :4].sum(axis=1)
        - 0.15 * np.maximum(0.0, np.abs(curv_v) - 0.32)
    )
    if last_f4 is not None and last_f4 > 1e-3:
        f4_rel = np.abs(predicted[:, 3] - last_f4) / last_f4
        scores -= 0.4 * np.clip(f4_rel - 0.15, 0.0, 1.0)
    scores[~good] = -1e9

    # Refine top-8 unique hypotheses via weighted least squares on 1/d = slope*(1/x) + intercept
    top_order = np.argsort(scores)[::-1][:16]
    candidates = []
    seen_keys = set()
    for idx in top_order:
        if scores[idx] <= -1e8:
            break
        m_mask = matches[idx]
        lbl_idx = np.flatnonzero(m_mask)
        wire_idx = nearest[idx, lbl_idx]
        key = (tuple(lbl_idx.tolist()), tuple(wire_idx.tolist()))
        if key in seen_keys:
            continue
        seen_keys.add(key)

        xs = FRETS[lbl_idx]
        ds = distances[wire_idx]
        # Solve 1/d = slope*(1/x) + intercept weighted by x^2 (prevents fret 1 noise or outlier)
        inv_x = 1.0 / xs
        inv_d = 1.0 / ds
        A = np.column_stack((inv_x, np.ones_like(inv_x)))
        # Two iterations of Huber IRLS
        w = xs.copy()
        s_fit, i_fit = float(slope_v[idx]), float(inter_v[idx])
        for _ in range(2):
            W = np.sqrt(w)[:, None]
            sol, _, _, _ = np.linalg.lstsq(A * W, inv_d * np.sqrt(w), rcond=None)
            s_try, i_try = float(sol[0]), float(sol[1])
            if s_try <= 0 or not (-0.30 <= i_try / s_try < 0.70):
                break
            pred_sub = 1.0 / (s_try / xs + i_try)
            if np.any(pred_sub <= 0):
                break
            res_sub = np.abs(ds - pred_sub) / np.maximum(pred_sub * 0.15, 2.0)
            w = xs / np.maximum(1.0, res_sub)
            s_fit, i_fit = s_try, i_try

        c_fit = i_fit / max(s_fit, 1e-9)
        if s_fit <= 0 or not (-0.30 <= c_fit < 0.70):
            continue
        pred_all = 1.0 / (s_fit / FRETS + i_fit)
        if np.any(pred_all <= 0) or pred_all[0] < width * 0.12 or not (width * 0.45 <= pred_all[3] <= width * 7.5):
            continue

        gaps_all = np.diff(np.concatenate(([0.0], pred_all)))
        res_all = np.abs(distances[None, :] - pred_all[:, None])
        near_all = res_all.argmin(axis=1)
        rel_all = res_all[np.arange(FRET_COUNT), near_all] / np.maximum(gaps_all, 1e-6)
        m_all = rel_all < 0.21
        m_all[1:] &= near_all[1:] != near_all[:-1]
        if m_all.sum() < 4:
            continue

        matched_rel = rel_all[m_all]
        # Penalize extra interior wires strictly inside [matched_min_d, matched_max_d]
        w_matched = near_all[m_all]
        interior_total = int(w_matched[-1] - w_matched[0] + 1)
        extra_unmatched = max(0, interior_total - int(m_all.sum()))
        ref_score = (
            float((1.0 - 1.35 * matched_rel).sum())
            + 0.30 * float(m_all[:4].sum())
            - 0.20 * extra_unmatched
            - 0.15 * max(0.0, abs(c_fit) - 0.32)
        )
        if last_f4 is not None and last_f4 > 1e-3:
            ref_score -= 0.4 * float(np.clip(abs(pred_all[3] - last_f4) / last_f4 - 0.15, 0.0, 1.0))

        candidates.append((
            ref_score,
            np.flatnonzero(m_all),
            near_all[m_all],
            float(pred_all[0]),
            float(pred_all[3]),
            s_fit,
            i_fit,
            float(gaps_all[1] if len(gaps_all) > 1 else gaps_all[0]),
        ))
        if len(candidates) >= 8:
            break

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0], reverse=True)
    best = candidates[0]
    best_score, best_lbls, best_wires, best_p0, best_p3, best_s, best_i, best_gap1 = best

    # Reject only if a genuinely distinct early-fret hypothesis ties closely with same/more matched wires
    for alt in candidates[1:]:
        alt_score, alt_lbls, _, alt_p0, _, _, _, _ = alt
        if best_score - alt_score > 0.30:
            break
        if len(alt_lbls) >= len(best_lbls) and abs(alt_p0 - best_p0) > 0.43 * max(best_gap1, 1e-6):
            return None

    return best_lbls, best_wires, best_score, best_p0, best_s, best_i


def estimate_taper(
    frets: Sequence[aco.FretLine],
    cand_indices: Sequence[int],
    wire_indices: np.ndarray,
    lbl_indices: np.ndarray,
    eff_width: float,
    nut_clipped: bool,
    slope: float,
    intercept: float,
) -> float:
    """Estimate physical fretboard taper tau in w_phys(u) = w0 * (1 + tau * u)."""
    c = intercept / max(slope, 1e-9)
    us = FRETS[lbl_indices]
    ws = np.array([frets[cand_indices[int(wi)]].width for wi in wire_indices], dtype=np.float64)
    w_phys = ws * (1.0 + c * us)

    slopes = []
    if not nut_clipped and eff_width > 5.0:
        for u_k, wp in zip(us, w_phys):
            if u_k > 0.15:
                slopes.append((wp / eff_width - 1.0) / u_k)
    # Also use pairwise fret width ratios (nut-independent)
    for a in range(len(us)):
        for b in range(a + 1, len(us)):
            du = us[b] - us[a]
            if du > 0.35 and w_phys[a] > 5.0:
                # w(u) = w0*(1+tau*u) => w_b/w_a = (1+tau*u_b)/(1+tau*u_a)
                r = w_phys[b] / w_phys[a]
                denom = us[b] - r * us[a]
                if abs(denom) > 0.15:
                    t_ab = (r - 1.0) / denom
                    if -0.05 <= t_ab <= 0.30:
                        slopes.append(t_ab)

    if not slopes:
        return 0.0
    tau = float(np.median(slopes))
    return float(np.clip(tau, 0.0, 0.22))


def guitar_grid_v2(
    nuts: Sequence[aco.FretLine],
    frets: Sequence[aco.FretLine],
    shape: tuple[int, ...],
    cfg: V2Config,
    last_f4: Optional[float] = None,
) -> tuple[Optional[np.ndarray], float, str]:
    """V2 geometry solver returning (corners_4x2, tau, reason)."""
    if len(frets) < 4:
        return None, 0.0, "frets_lt_4"

    if cfg.nut_axis_and_endpoint_refine:
        nuts = [refine_fretline_endpoints(n) for n in nuts]
        frets = [refine_fretline_endpoints(f) for f in frets]

    if not nuts:
        if cfg.nutless_fallback:
            return _nutless_grid_v2(frets, shape, cfg, last_f4=last_f4)
        return None, 0.0, "no_raw_nut"

    centers = np.array([f.center for f in frets], dtype=np.float32)
    options = []
    fail_reasons = []
    for nut in sorted(nuts, key=lambda l: l.score, reverse=True):
        if cfg.nut_axis_and_endpoint_refine:
            across, eff_width, nut_clipped = _consensus_across_and_width(nut, frets)
        else:
            across = nut.across / max(nut.width, 1e-6)
            eff_width = float(nut.width)
            nut_clipped = False

        if eff_width < 8.0:
            fail_reasons.append("nut_too_narrow")
            continue

        normal = np.array([across[1], -across[0]], dtype=np.float32)
        offsets = centers - nut.center
        rough = offsets @ normal
        span = np.array([f.width for f in frets], dtype=np.float32) / eff_width
        aligned = np.array([float(f.across @ across) / max(f.width, 1e-6) for f in frets]) > 0.72
        valid = aligned & (span > 0.50) & (span < 2.65)

        for sign in (-1, 1):
            candidates = np.flatnonzero(valid & (sign * rough > eff_width * 0.12))
            if len(candidates) < 4:
                fail_reasons.append("cands_lt_4")
                continue

            direction = offsets[candidates] / np.maximum(np.linalg.norm(offsets[candidates], axis=1, keepdims=True), 1e-6)
            axis = np.median(direction, axis=0)
            axis_norm = float(np.linalg.norm(axis))
            if axis_norm < 1e-6:
                continue
            axis = axis / axis_norm
            along = offsets @ axis
            lateral = np.abs(offsets @ np.array([-axis[1], axis[0]], dtype=np.float32))
            corridor = lateral < (0.26 * eff_width + 0.07 * np.abs(along))
            behind = valid & corridor & (along < -0.30 * eff_width) & (along > -3.0 * eff_width)
            if np.count_nonzero(behind) >= 2:
                fail_reasons.append("behind_ge_2")
                continue

            ordered = [int(i) for i in candidates[np.argsort(along[candidates])] if corridor[i]]
            distinct = []
            for i in ordered:
                if not distinct or along[i] - along[distinct[-1]] > 0.08 * eff_width:
                    distinct.append(i)
                elif frets[i].score > frets[distinct[-1]].score:
                    distinct[-1] = i
            if len(distinct) < 4:
                fail_reasons.append("distinct_lt_4")
                continue

            distances = along[distinct]
            if cfg.relax_indexed_wires:
                fit = indexed_wires_v2(distances, eff_width, last_f4=last_f4)
                if fit is None:
                    fail_reasons.append("indexed_wires_none")
                    continue
                lbls, wire_idxs, score, _, slope, intercept = fit
            else:
                fit = aco.indexed_wires(distances, eff_width)
                if fit is None:
                    fail_reasons.append("indexed_wires_none")
                    continue
                lbls, wire_idxs, score, _ = fit
                # Recover approximate slope/intercept
                xs = FRETS[lbls]
                ds = distances[wire_idxs]
                sol, _, _, _ = np.linalg.lstsq(np.column_stack((1.0 / xs, np.ones_like(xs))), 1.0 / ds, rcond=None)
                slope, intercept = float(sol[0]), float(sol[1])

            tau = (
                estimate_taper(frets, distinct, wire_idxs, lbls, eff_width, nut_clipped, slope, intercept)
                if cfg.taper_aware_homography
                else 0.0
            )

            # Build source & target correspondences
            src_list = []
            tgt_list = []
            if not nut_clipped:
                src_list+=[np.column_stack((np.zeros(6),STRINGS))]*2
                tgt_list+=[nut.points]*2

            ps=[(int(l),int(w))for l,w in zip(lbls,wire_idxs)];np_=[x for x in ps if x[0]<12]
            for lbl, wi in(np_ if len(np_)>3 else ps):
                u_k = float(FRETS[int(lbl)])
                v_k = 0.5 + (STRINGS - 0.5) * (1.0 + tau * u_k)
                r=2 if int(lbl)<5 else 1;src_list+=[np.column_stack((np.full(6,u_k),v_k))]*r;tgt_list+=[frets[distinct[int(wi)]].points]*r

            source = np.vstack(src_list).astype(np.float32)
            target = np.vstack(tgt_list).astype(np.float32)
            reproj_thresh = max(1.4, 0.045 * eff_width)
            matrix, inliers = cv2.findHomography(source, target, cv2.RANSAC, ransacReprojThreshold=reproj_thresh)
            if matrix is None or inliers is None or float(inliers.mean()) < 0.58:
                fail_reasons.append("homography_inliers_low")
                continue

            if not nut_clipped:
                nut_src = np.column_stack((np.zeros(6), STRINGS)).astype(np.float32)
                nut_err = float(np.median(np.linalg.norm(co.project(nut_src, matrix) - nut.points, axis=1)))
                max_nut_err = (0.18 if cfg.taper_aware_homography else 0.12) * eff_width
                if nut_err > max_nut_err:
                    fail_reasons.append("nut_residual_high")
                    continue

            corners = co.project(_unit_corners_taper(tau), matrix)
            if not aco.valid_corners(corners, shape):
                fail_reasons.append("invalid_corners")
                continue

            options.append((float(score + 1.1 * nut.score), corners, tau))

    if not options:
        if cfg.nutless_fallback and len(frets) >= 5:
            nl_corners, nl_tau, nl_reason = _nutless_grid_v2(frets, shape, cfg, last_f4=last_f4)
            if nl_corners is not None:
                return nl_corners, nl_tau, "ok_nutless"
        return None, 0.0, (fail_reasons[0] if fail_reasons else "no_options")

    options.sort(key=lambda item: item[0], reverse=True)
    best_score, best_corners, best_tau = options[0]
    if not cfg.relax_indexed_wires:
        for alt_score, alt_corners, _ in options[1:]:
            if best_score - alt_score > 1.5:
                break
            if not aco.compatible(best_corners, alt_corners):
                return None, 0.0, "incompatible_hypotheses"
    return best_corners, best_tau, "ok"


def _nutless_grid_v2(
    frets: Sequence[aco.FretLine],
    shape: tuple[int, ...],
    cfg: V2Config,
    last_f4: Optional[float] = None,
) -> tuple[Optional[np.ndarray], float, str]:
    """Fallback grid estimation when nut is missed/occluded, using >=5 aligned frets."""
    if len(frets) < 5:
        return None, 0.0, "no_raw_nut"

    # Dominant fret orientation
    best_f = max(frets, key=lambda f: f.score * min(f.width, 120.0))
    u0 = best_f.across / max(best_f.width, 1e-6)
    aligned = []
    for f in frets:
        if f.width < 10.0:
            continue
        dot = float((f.across / max(f.width, 1e-6)) @ u0)
        if abs(dot) > 0.80:
            aligned.append(f)
    if len(aligned) < 5:
        return None, 0.0, "no_raw_nut"

    normal = np.array([u0[1], -u0[0]], dtype=np.float32)
    centers = np.array([f.center for f in aligned], dtype=np.float32)
    proj_n = centers @ normal
    order = np.argsort(proj_n)
    aligned = [aligned[int(i)] for i in order]
    centers = centers[order]
    proj_n = proj_n[order]

    # Deduplicate close detections
    dedup = [0]
    med_w = float(np.median([f.width for f in aligned]))
    for idx in range(1, len(aligned)):
        if proj_n[idx] - proj_n[dedup[-1]] > 0.08 * med_w:
            dedup.append(idx)
        elif aligned[idx].score > aligned[dedup[-1]].score:
            dedup[-1] = idx
    if len(dedup) < 5:
        return None, 0.0, "no_raw_nut"
    aligned = [aligned[i] for i in dedup]
    centers = centers[dedup]

    # Determine nut side: fret spacing decreases toward the body (higher fret index)
    diffs = np.diff(centers, axis=0)
    axis = np.median(diffs / np.maximum(np.linalg.norm(diffs, axis=1, keepdims=True), 1e-6), axis=0)
    axis /= max(float(np.linalg.norm(axis)), 1e-6)
    pos = (centers - centers[0]) @ axis
    gaps = np.diff(pos)
    if len(gaps) >= 3 and np.mean(gaps[:2]) < np.mean(gaps[-2:]):
        # Reverse so index 0 is closest to nut
        aligned = aligned[::-1]
        centers = centers[::-1]
        axis = -axis
        pos = (centers - centers[0]) @ axis
        gaps = np.diff(pos)

    if len(gaps) < 4 or np.any(gaps <= 0):
        return None, 0.0, "no_raw_nut"

    # Estimate virtual nut distance before aligned[0] using ratio of consecutive gaps
    best_fit = None
    g0 = float(gaps[0])
    for d0_mult in np.linspace(0.75, 2.35, 8):
        d0_virt = d0_mult * g0
        dists = pos + d0_virt
        est_w = float(aligned[0].width) / (1.0 + 0.05 * (d0_virt / max(g0 * 3.5, 1e-3)))
        fit = indexed_wires_v2(dists, est_w, last_f4=last_f4)
        if fit is None:
            continue
        lbls, wire_idxs, score, _, slope, intercept = fit
        if len(lbls) < 5:
            continue
        # Require tight consistency for nutless recovery
        pred = 1.0 / (slope / FRETS[lbls] + intercept)
        rel_err = float(np.mean(np.abs(dists[wire_idxs] - pred) / np.maximum(pred, 1.0)))
        if rel_err > 0.045:
            continue
        if best_fit is None or (score - 5.0 * rel_err) > best_fit[0]:
            best_fit = (score - 5.0 * rel_err, lbls, wire_idxs, slope, intercept, est_w, dists)

    if best_fit is None:
        return None, 0.0, "no_raw_nut"

    _, lbls, wire_idxs, slope, intercept, est_w, _ = best_fit
    tau = (
        estimate_taper(aligned, list(range(len(aligned))), wire_idxs, lbls, est_w, True, slope, intercept)
        if cfg.taper_aware_homography
        else 0.0
    )
    src_list = []
    tgt_list = []
    for lbl, wi in zip(lbls, wire_idxs):
        u_k = float(FRETS[int(lbl)])
        v_k = 0.5 + (STRINGS - 0.5) * (1.0 + tau * u_k)
        src_list.append(np.column_stack((np.full(6, u_k), v_k)))
        tgt_list.append(aligned[int(wi)].points)
    source = np.vstack(src_list).astype(np.float32)
    target = np.vstack(tgt_list).astype(np.float32)
    matrix, inliers = cv2.findHomography(source, target, cv2.RANSAC, ransacReprojThreshold=max(2.2, 0.045 * est_w))
    if matrix is None or inliers is None or float(inliers.mean()) < 0.72:
        return None, 0.0, "no_raw_nut"
    corners = co.project(_unit_corners_taper(tau), matrix)
    if not aco.valid_corners(corners, shape):
        return None, 0.0, "no_raw_nut"
    return corners, tau, "ok_nutless"


def marks_for_grid_v2(
    corners: Optional[np.ndarray],
    fingering: Sequence[tuple[int, int, int]],
    tau: float = 0.0,
    direct_taper: bool = True,
) -> Optional[np.ndarray]:
    if corners is None:
        return None
    corners = np.asarray(corners, dtype=np.float32)
    if not direct_taper or abs(tau) < 1e-4:
        return co.calibrated_marks(cv2.getPerspectiveTransform(UNIT_CORNERS, corners), fingering)

    tf = cv2.getPerspectiveTransform(_unit_corners_taper(tau), corners)
    pts = []
    for string, fret, _ in fingering:
        u = float(FRET_DISTANCE[fret - 1] + 0.76 * (FRET_DISTANCE[fret] - FRET_DISTANCE[fret - 1]))
        s = (6 - string) / 5.0
        v = 0.5 + (s - 0.5) * (1.0 + tau * u)
        pts.append((u, v))
    return co.project(pts, tf)


def _valid_tracked_update(ref_corners: np.ndarray, tracked: np.ndarray) -> bool:
    if not np.isfinite(tracked).all():
        return False
    ref_area = abs(cv2.contourArea(ref_corners[[0, 1, 3, 2]].astype(np.float32)))
    trk_area = abs(cv2.contourArea(tracked[[0, 1, 3, 2]].astype(np.float32)))
    if ref_area < 100.0 or trk_area < 100.0:
        return False
    if not (0.65 <= trk_area / ref_area <= 1.45):
        return False
    w0_r = float(np.linalg.norm(ref_corners[1] - ref_corners[0]))
    w4_r = float(np.linalg.norm(ref_corners[3] - ref_corners[2]))
    w0_t = float(np.linalg.norm(tracked[1] - tracked[0]))
    w4_t = float(np.linalg.norm(tracked[3] - tracked[2]))
    if w0_r < 8 or w0_t < 8 or w4_r < 8 or w4_t < 8:
        return False
    if abs((w4_t / w0_t) - (w4_r / w0_r)) > 0.22:
        return False
    return True


class OverlayV2:
    """Drop-in replacement for AutoOverlay with V2 geometry, taper compensation, and drift-guarded tracking."""

    def __init__(
        self,
        detector=None,
        cfg: Optional[V2Config] = None,
        chord_fingering: Sequence[tuple[int, int, int]] = ch.C_MAJOR,
    ):
        self.detector = detector
        self.cfg = cfg or V2Config()
        self.fingering = chord_fingering
        self.tracker: Optional[PerspectiveTracker] = None
        self.frame_index = 0
        self.tau = 0.0
        self.last_corners: Optional[np.ndarray] = None
        self.display_corners: Optional[np.ndarray] = None
        self.last_reason = "init"
        self.from_nutless = False
        self.misses = 0

    def _set_tracker(self, frame: np.ndarray, corners: np.ndarray) -> None:
        if self.tracker is None:
            try:
                self.tracker = PerspectiveTracker(frame, corners, single_anchor_grace=8)
            except ValueError:
                self.tracker = None
        else:
            try:
                self.tracker.recenter(frame, corners)
            except Exception:
                try:
                    self.tracker = PerspectiveTracker(frame, corners, single_anchor_grace=8)
                except ValueError:
                    self.tracker = None

    def _smooth_corners(self, fresh: np.ndarray) -> np.ndarray:
        if self.display_corners is None or not aco.compatible(self.display_corners, fresh):
            self.display_corners = fresh.copy()
            return self.display_corners
        disp = float(np.max(np.linalg.norm(fresh - self.display_corners, axis=1)))
        if disp > 3.0:
            self.display_corners = fresh.copy()
        else:
            alpha = 0.75 if self.cfg.tracker_v2 else 0.35
            self.display_corners = (alpha * fresh + (1.0 - alpha) * self.display_corners).astype(np.float32)
        return self.display_corners

    def update(
        self,
        frame: np.ndarray,
        cached_dets: Optional[tuple[list[aco.FretLine], list[aco.FretLine]]] = None,
        cached_crop_fn=None,
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        idx = self.frame_index
        self.frame_index += 1

        tracked = self.tracker.update(frame) if self.tracker is not None else None
        if self.cfg.tracker_v2 and tracked is not None and self.last_corners is not None:
            if not _valid_tracked_update(self.last_corners, tracked):
                tracked = None

        run_detect = (self.tracker is None) or (tracked is None) or (idx % max(1, self.cfg.detect_every) == 0)
        fresh = None
        fresh_tau = self.tau
        fresh_reason = 'skipped'

        if run_detect:
            if cached_dets is not None:
                nuts, frets = cached_dets
            elif self.detector is not None:
                nuts, frets = self.detector(frame)
            else:
                nuts, frets = [], []

            last_f4 = None
            ref_c = tracked if (tracked is not None and not self.from_nutless) else (self.last_corners if not self.from_nutless else None)
            if ref_c is not None:
                last_f4 = float(np.linalg.norm(ref_c[[2, 3]].mean(axis=0) - ref_c[[0, 1]].mean(axis=0)))

            c=self.cfg;gc=replace(c,nutless_fallback=c.nutless_fallback and(tracked is None or self.from_nutless))
            fresh, fresh_tau, fresh_reason = guitar_grid_v2(nuts, frets, frame.shape, gc, last_f4=last_f4)
            self.last_reason = fresh_reason

            nut = max(nuts, key=lambda l: l.score) if(self.cfg.crop_refine and nuts)else None
            if nut is not None and(fresh is None or fresh_reason!="ok" or nut.width<42.0) and (self.detector is not None or cached_crop_fn is not None):
                across = nut.across / max(nut.width, 1e-6)
                nearby = [
                    l.points for l in frets
                    if (float(l.across @ across) > 0.76 * l.width)
                    and abs(float((l.center - nut.center) @ across)) < 1.6 * nut.width
                    and float(np.linalg.norm(l.center - nut.center)) < 12.0 * nut.width
                ]
                if len(nearby) >= 4:
                    pts = np.vstack([nut.points, *nearby])
                    margin = max(15.0, 0.75 * nut.width)
                    left, top = np.maximum(0, np.floor(pts.min(axis=0) - margin)).astype(int)
                    right, bottom = np.minimum(frame.shape[1::-1], np.ceil(pts.max(axis=0) + margin)).astype(int)
                    if max(right - left, bottom - top) <= 0.82 * max(frame.shape[:2]) and right > left + 16 and bottom > top + 16:
                        crop = frame[top:bottom, left:right]
                        c_nuts, c_frets = (
                            cached_crop_fn(left, top, right, bottom)
                            if cached_crop_fn is not None
                            else self.detector(crop)
                        )
                        focused, foc_tau, foc_reason = guitar_grid_v2(c_nuts, c_frets, crop.shape, replace(self.cfg,nutless_fallback=False,crop_refine=False), last_f4=last_f4)
                        if focused is not None and foc_reason == 'ok':
                            focused = focused + np.float32([left, top])
                            if float(np.linalg.norm(focused[:2].mean(axis=0) - nut.center)) <= 0.33 * max(nut.width, 10.0):
                                if fresh is None or fresh_reason == 'ok_nutless':
                                    fresh, fresh_tau, fresh_reason = focused, foc_tau, foc_reason
                                elif aco.compatible(focused, fresh):
                                    fresh = (0.7 * focused + 0.3 * fresh).astype(np.float32)
                                    fresh_tau = 0.7 * foc_tau + 0.3 * fresh_tau

        if self.cfg.tracker_v2:
            if fresh is not None and fresh_reason == 'ok_nutless' and tracked is not None and not self.from_nutless:
                fresh = None
            if fresh is not None:
                is_nutless = (fresh_reason == 'ok_nutless')
                upgraded = (self.from_nutless and not is_nutless)
                self.tau = fresh_tau
                self.misses = 0
                self.from_nutless = is_nutless
                if upgraded:
                    self.tracker = None
                    self.display_corners = None
                if (self.tracker is None) or (tracked is None) or (idx % max(1, self.cfg.refresh_every) == 0) or (not aco.compatible(tracked, fresh)):
                    self._set_tracker(frame, fresh)
                self.last_corners = fresh.copy()
                out_corners = self._smooth_corners(fresh)
                positions = marks_for_grid_v2(out_corners, self.fingering, tau=self.tau, direct_taper=self.cfg.direct_taper_marks)
                return positions, out_corners
            if tracked is not None:
                self.misses = 0
                self.last_corners = tracked.copy()
                out_corners = self._smooth_corners(tracked)
                positions = marks_for_grid_v2(out_corners, self.fingering, tau=self.tau, direct_taper=self.cfg.direct_taper_marks)
                return positions, out_corners
            self.misses += 1
            if self.misses <= 3 and self.last_corners is not None:
                out_corners = self.display_corners if self.display_corners is not None else self.last_corners
                positions = marks_for_grid_v2(out_corners, self.fingering, tau=self.tau, direct_taper=self.cfg.direct_taper_marks)
                return positions, out_corners
            if self.misses > 3:
                self.tracker = None
                self.display_corners = None
                self.last_corners = None
                self.from_nutless = False
            return None, None
        else:
            if self.tracker is None:
                if fresh is not None:
                    self.tau = fresh_tau
                    self._set_tracker(frame, fresh)
                    c = self.tracker.display(fresh) if self.tracker is not None else fresh
                    return marks_for_grid_v2(c, self.fingering, tau=self.tau, direct_taper=self.cfg.direct_taper_marks), c
                return None, None

            if tracked is None:
                if fresh is not None:
                    self.tau = fresh_tau
                    self._set_tracker(frame, fresh)
                    c = self.tracker.display(fresh) if self.tracker is not None else fresh
                    return marks_for_grid_v2(c, self.fingering, tau=self.tau, direct_taper=self.cfg.direct_taper_marks), c
                self.tracker = None
                return None, None

            if fresh is not None and (idx % max(1, self.cfg.refresh_every) == 0) and aco.compatible(tracked, fresh):
                self.tau = fresh_tau
                self._set_tracker(frame, fresh)
                c = self.tracker.display(fresh) if self.tracker is not None else fresh
                return marks_for_grid_v2(c, self.fingering, tau=self.tau, direct_taper=self.cfg.direct_taper_marks), c

            c = self.tracker.display(tracked)
            return marks_for_grid_v2(c, self.fingering, tau=self.tau, direct_taper=self.cfg.direct_taper_marks), c
