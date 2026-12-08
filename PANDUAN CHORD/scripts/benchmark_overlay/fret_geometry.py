"""Measure target cells on the current neck instead of extrapolating chord dots."""
import cv2
import numpy as np

from calibrated_overlay import FRET_DISTANCE, UNIT_CORNERS, project


NUT_HINT = "Tampilkan nut dan fret pertama, atau tekan C untuk kalibrasi."
WIRE_HINT = "Arahkan kamera agar kawat fret chord terlihat sampai ujung."
STRING_HINT = "Dekatkan gitar atau tambah cahaya agar senar terpisah jelas."


class WireMotion:
    """Track measured intersections between detector frames, including the target frets."""

    def __init__(self, frame, grid, observation):
        self.gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.grid = np.float32(grid)
        wires, _ = observation
        self.indices = np.array(sorted(k for k in wires if k <= 8))
        transform = cv2.getPerspectiveTransform(UNIT_CORNERS, self.grid)
        self.xy = (project(np.concatenate([wires[k] for k in self.indices]), transform).reshape(-1,1,2)
                   if len(self.indices) else None)

    def follow(self, frame, predicted, last_fret):
        if self.xy is None or len(self.indices) < 3:
            return None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray.shape != self.gray.shape:
            return None
        initial = cv2.getPerspectiveTransform(self.grid, np.float32(predicted))
        guess = cv2.perspectiveTransform(self.xy, initial)
        options = dict(winSize=(15,15), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        forward, status, error = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.xy, guess, **options)
        backward, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, forward, self.xy.copy(), **options)
        ok = ((status[:,0] != 0) & (reverse[:,0] != 0) & (error[:,0] < 20)
              & (np.linalg.norm(backward-self.xy,axis=2)[:,0] < 1.25))
        if ok.sum() < 9:
            return None
        matrix, inliers = cv2.findHomography(self.xy[ok], forward[ok], cv2.RANSAC, 1.6)
        if matrix is None:
            return None
        ok[ok] = inliers.ravel().astype(bool)
        support = ok.reshape(-1,6)
        if (not np.any(support[self.indices <= 1].sum(axis=1) >= 2)
                or not np.any(support[self.indices >= last_fret].sum(axis=1) >= 2)
                or not support[:, :2].any() or not support[:, -2:].any()):
            return None
        grid = project(self.grid, matrix)
        spacing = np.linalg.norm(grid[1::2] - grid[::2], axis=1).min()/5
        difference = np.linalg.norm(grid - predicted, axis=1).max()
        return grid if np.isfinite(grid).all() and difference < max(2., .85 * spacing) else None


def measured_wires(corners, nuts, frets, anchor=None, manual=False, corroborated=False):
    """Index detected wires from the nut and retain all six measured intersections."""
    inverse = cv2.getPerspectiveTransform(np.float32(corners), UNIT_CORNERS)
    wires = {}
    best = {}
    unmatched = []
    for is_nut, lines in ((True, nuts), (False, frets)):
        for line in lines:
            threshold = .60 if is_nut and not corroborated else .32
            if line.score < threshold:
                continue
            uv = project(line.points, inverse)
            if not np.isfinite(uv).all() or np.max(abs(uv[:, 1] - np.linspace(0, 1, 6))) > .17:
                continue
            u = float(np.median(uv[:, 0]))
            i = 0 if is_nut else int(np.argmin(abs(FRET_DISTANCE[1:] - u))) + 1
            pitch = FRET_DISTANCE[max(1, i)] - FRET_DISTANCE[max(0, i - 1)]
            error = np.max(abs(uv[:, 0] - FRET_DISTANCE[i])) / pitch
            if error > (.34 if is_nut else .42):
                if not is_nut and line.score > .55:
                    unmatched.append(u)
                continue
            quality = line.score - .45 * error
            if quality > best.get(i, -1):
                best[i], wires[i] = quality, uv
    if anchor is not None:
        uv = project(anchor.points, inverse)
        if np.max(abs(uv[:, 0])) < .085 and np.max(abs(uv[:, 1] - np.linspace(0, 1, 6))) < .14:
            wires[0] = uv
    if (manual or corroborated) and 0 not in wires:
        wires[0] = np.float32([(0, v) for v in np.linspace(0, 1, 6)])
    if manual:
        # The player explicitly identified both outer strings on fret four.
        # Each reconstructed intermediate wire must still pass the pixel test.
        for i in range(1, 5):
            wires.setdefault(i, np.float32([(FRET_DISTANCE[i], v) for v in np.linspace(0, 1, 6)]))
    measured = set(wires)
    for i in range(1, 9):
        if i not in measured and {i-1, i+1} <= measured:
            fraction = (FRET_DISTANCE[i]-FRET_DISTANCE[i-1])/(FRET_DISTANCE[i+1]-FRET_DISTANCE[i-1])
            wires[i] = wires[i-1] + fraction * (wires[i+1]-wires[i-1])
    return wires, unmatched


def ridge(gray, points, steps, *, radius, wing, minimum):
    """Find a coherent fret wire across the width of the neck."""
    offsets = np.linspace(-radius, radius, 15, dtype=np.float32)
    samples = points[:, None, None, :] + steps[:, None, None, :] * (
        offsets[None, :, None, None] + np.float32([-wing, 0, wing])[None, None, :, None])
    h, w = gray.shape
    xy = np.float32(samples).reshape(len(points), -1, 2)
    values = cv2.remap(gray, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    values = values.astype(np.float32).reshape(len(points), -1, 3)
    left = values[:, :, 1] - values[:, :, 0]
    right = values[:, :, 1] - values[:, :, 2]
    middle = .5 * (left + right)
    # Median suppresses a dot inlay, short glare, or a crossing string.
    profile = abs(np.median(middle, axis=0))
    score = profile / (1 + .38 * abs(offsets) / radius)
    peak = int(np.argmax(score))
    if score[peak] < minimum or np.any(points < 0) or np.any(points >= (w, h)):
        return None
    return offsets[peak]


def string_offsets(gray, previous, following):
    """Fit six ordered string ridges together so wood grain cannot move one label freely."""
    sample = np.linspace(.18, .86, 17, dtype=np.float32)
    centers = previous[:,None,:] + sample[None,:,None] * (following-previous)[:,None,:]
    before = (previous[-1]-previous[0])/5
    after = (following[-1]-following[0])/5
    if min(np.linalg.norm(before), np.linalg.norm(after)) < 3.1:
        return None
    steps = before + sample[:,None] * (after-before)
    u = np.arange(-20,21,dtype=np.float32)/24
    xy = centers[:,:,None,:] + steps[None,:,None,:] * u[None,None,:,None]
    pixels = cv2.remap(gray, xy.reshape(6*len(sample),len(u),2), None, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
    values = pixels.astype(np.float32).reshape(6,len(sample),len(u))
    wing = 6
    left = values[:,:,wing:-wing] - values[:,:,:-2*wing]
    right = values[:,:,wing:-wing] - values[:,:,2*wing:]
    ridge_strength = .25*(left+right) + .5*np.where(left*right>0,np.sign(left)*np.minimum(abs(left),abs(right)),0)
    profiles = abs(np.median(ridge_strength,axis=1))
    axis = u[wing:-wing]
    unit = profiles / np.maximum(profiles.max(axis=1,keepdims=True), 3.)
    shifts, scales = np.meshgrid(np.arange(-.38,.39,.04),np.arange(-.055,.056,.0275))
    candidates = shifts.reshape(-1,1) + scales.reshape(-1,1)*(np.arange(6)-2.5)
    indices = np.clip(np.rint((candidates-axis[0])*24).astype(int),0,len(axis)-1)
    samples = np.sort(unit[np.arange(6),indices],axis=1)
    score = samples[:,1:5].mean(axis=1) - .15 * np.mean(abs(candidates),axis=1)
    common = candidates[score.argmax()]
    allowed = abs(axis[None,:]-common[:,None]) < .18
    peak = np.argmax(np.where(allowed,profiles,-1),axis=1)
    present = profiles[np.arange(6),peak] >= 1.8
    if present.sum() < 4:
        return None
    shifts = .55*axis[peak] + .45*common
    return np.where(present,shifts,np.nan)


def inspect_targets(frame, corners, observation, fingering):
    if corners is None or observation is None:
        return None, NUT_HINT
    uv, extras = observation
    if 0 not in uv:
        return None, NUT_HINT
    last = max(fret for _, fret, _ in fingering)
    if any(0.06 < x < FRET_DISTANCE[last] - .06 for x in extras):
        return None, WIRE_HINT
    if any(i not in uv for i in range(last + 1)):
        return None, WIRE_HINT
    matrix = cv2.getPerspectiveTransform(UNIT_CORNERS, np.float32(corners))
    lines = np.float32([project(uv[i], matrix) for i in range(last + 1)])
    if not np.isfinite(lines).all() or np.any(lines < 0) or np.any(lines >= frame.shape[1::-1]):
        return None, WIRE_HINT
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    along_wire = np.linspace(.05, .95, 21, dtype=np.float32)[:, None]
    # Validate the entire sequence, including the gaps between the nut and a high chord.
    for i, line in enumerate(lines.copy()):
        stride = lines[min(last, i + 1)] - line if i < last else line - lines[i - 1]
        centers = line[0] + along_wire * (line[-1] - line[0])
        steps = stride[0] + along_wire * (stride[-1] - stride[0])
        offset = ridge(gray, centers, steps, radius=.24, wing=.13 if i else .22, minimum=3.0)
        if offset is None:
            return None, WIRE_HINT
        lines[i] = line + offset * stride
    positions = []
    strings = {}
    for string, fret, _ in fingering:
        k = 6 - string
        previous, following = lines[fret-1], lines[fret]
        before, after = (previous[-1] - previous[0]) / 5, (following[-1] - following[0]) / 5
        if fret not in strings:
            strings[fret] = string_offsets(gray, previous, following)
        offsets = strings[fret]
        if offsets is None or not np.isfinite(offsets[k]):
            return None, STRING_HINT
        # Fuse the narrow ridge with independently predicted wire/string crossings.
        mark = previous[k] + .76 * (following[k] - previous[k]) + .72 * offsets[k] * (before + .76 * (after-before))
        positions.append(mark)
    return np.float32(positions), None
