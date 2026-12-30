"""Movements taken from people filmed doing them (MediaPipe, Apache 2.0; its models are downloaded beside it, never kept here).

    python toon_seen.py read VIDEO MODELS OUT.npz START END     every picture of a stretch: the body in metres, both hands in metres, and how sure it is

`Seen.load(OUT.npz)` gives the stretch filtered, in the axes our bodies stand in (x to their left, y up, z ahead), measured in arm lengths of the person.
Only numbers leave a video: neither a face nor a picture is kept."""
import json
import sys

import numpy as np

SHOULDER, ELBOW, WRIST, HIP = {"Left": 11, "Right": 12}, {"Left": 13, "Right": 14}, {"Left": 15, "Right": 16}, {"Left": 23, "Right": 24}
SIDES = ("Left", "Right")


def read(video, models, out, start, end):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions
    mode = vision.RunningMode.VIDEO; cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS); cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * start); rows = []
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=f"{models}/pose_landmarker_heavy.task"), running_mode=mode, num_poses=1, min_pose_detection_confidence=.5, min_tracking_confidence=.6))
    hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=f"{models}/hand_landmarker.task"), running_mode=mode, num_hands=2, min_hand_detection_confidence=.35, min_hand_presence_confidence=.35, min_tracking_confidence=.35))
    while True:
        ok, picture = cap.read(); t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if not ok or t > end:
            break
        if t < start or rows and t <= rows[-1]["t"]:
            continue
        h, w = picture.shape[:2]; image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)); ms = int(1000 * (t - start)) + 1; p = pose.detect_for_video(image, ms); g = hand.detect_for_video(image, ms)
        row = {"t": t, "world": np.full((33, 4), np.nan), "flat": np.full((33, 2), np.nan), "hands": np.full((2, 21, 3), np.nan), "hands_flat": np.full((2, 21, 2), np.nan)}
        if p.pose_world_landmarks:
            row["world"] = np.array([[q.x, q.y, q.z, q.visibility] for q in p.pose_world_landmarks[0]]); row["flat"] = np.array([[q.x * w, q.y * h] for q in p.pose_landmarks[0]])
            seen = [(np.array([[q.x * w, q.y * h] for q in f]), np.array([[q.x, q.y, q.z] for q in m])) for f, m in zip(g.hand_landmarks, g.hand_world_landmarks)]; wide = np.linalg.norm(row["flat"][11] - row["flat"][12])
            for f, m in seen:  # which hand it is, the wrists of the body tell, not the look of the hand
                far = [np.linalg.norm(f[0] - row["flat"][WRIST[s]]) for s in SIDES]; k = int(np.argmin(far))
                if far[k] < .45 * wide and (np.isnan(row["hands_flat"][k, 0, 0]) or far[k] < np.linalg.norm(row["hands_flat"][k, 0] - row["flat"][WRIST[SIDES[k]]])):
                    row["hands"][k], row["hands_flat"][k] = m, f
        rows.append(row)
    np.savez_compressed(out, fps=fps, **{k: np.array([r[k] for r in rows]) for k in rows[0]}); print(json.dumps({"video": video.split("/")[-1], "from": start, "to": end, "pictures": len(rows), "fps": round(fps, 2), "body_seen": round(float(np.mean([not np.isnan(r["world"][0, 0]) for r in rows])), 3), "hands_seen": [round(float(np.mean([not np.isnan(r["hands"][k, 0, 0]) for r in rows])), 3) for k in (0, 1)]}))


def cuts(flat, t):
    """The seconds at which a film was cut: head and shoulders jump together from one picture to the next. Nothing is ever taken across one."""
    wide = np.median(np.linalg.norm(flat[:, 11] - flat[:, 12], axis=1)); m = np.median(np.linalg.norm(np.diff(flat[:, [0, 7, 8, 11, 12]], axis=0), axis=2), axis=1) / wide
    return [float(t[i + 1]) for i in range(len(m)) if m[i] > .05 and m[i] > 4 * np.median(np.r_[m[max(0, i - 6):i], m[i + 1:i + 7]])]


class Seen:
    """A stretch of film as places over time at 30 pictures a second: x to the person's left, y up, z ahead, from the middle of the hips, one arm (shoulder to wrist) long = 1."""

    def __init__(self, t, joints, lean, tilt, yaw, head, wide, shift):
        self.t, self.joints, self.lean, self.tilt, self.yaw, self.head, self.wide, self.shift = t, joints, lean, tilt, yaw, head, wide, shift

    @classmethod
    def load(cls, path, start, end, soft=.05, ahead=True):
        """MediaPipe is good across the picture and poor along the line of sight, where its arms come out a third too short. So across is taken from the picture, and how far ahead a hand is from the length of the bones, which does not change; only the side (ahead or behind) comes from MediaPipe.
        `ahead`: work in front of the body (a counter, a till): the forearm never points back, whatever MediaPipe says; its flips there are a guess and would show as jerks of 4 arms a second."""
        from scipy.ndimage import gaussian_filter1d
        d = np.load(path); t, flat, world = d["t"], d["flat"], d["world"][:, :, :3] * [1, -1, -1]; bad = [c for c in cuts(flat, t) if start < c < end]
        if bad:
            raise ValueError(f"{path}: cut at {bad}")
        wide = np.percentile(np.linalg.norm(flat[:, 11] - flat[:, 12], axis=1), 90); at = np.arange(int(round((end - start) * 30)) + 1) / 30 + start; i = (t > start - .5) & (t < end + .5)
        for c in cuts(flat, t):  # what lies beyond a cut is another moment
            i &= (t >= c) if c <= start else (t < c)
        smooth = lambda x: np.stack([np.interp(at, t[i], c) for c in gaussian_filter1d(x[i].reshape(i.sum(), -1), soft * float(d["fps"]), axis=0, mode="nearest").T], 1).reshape(len(at), *x.shape[1:])
        F, W = smooth(flat) * [1, -1] / wide, smooth(world); mid = (F[:, 23] + F[:, 24]) / 2; seen = np.linalg.norm(flat[:, [11, 12]] - flat[:, [13, 14]], axis=2) / wide, np.linalg.norm(flat[:, [13, 14]] - flat[:, [15, 16]], axis=2) / wide
        up, fore = (max(low, float(np.percentile(x, 97))) for x, low in zip(seen, (.80, .70))); arm = up + fore; joints = {}  # of the breadth of the shoulders; people's arms are not shorter than this
        sh = W[:, 11] - W[:, 12]; yaw = np.arctan2(-sh[:, 2], sh[:, 0])
        for k, s in enumerate(SIDES):
            a, e, h = (F[:, x[s]] - mid[:1] for x in (SHOULDER, ELBOW, WRIST)); z0 = (1 if s == "Left" else -1) * -.5 * np.sin(yaw); out = [np.concatenate([a, z0[:, None]], 1)]
            for p, q, long, x, y in ((a, e, up, SHOULDER, ELBOW), (e, h, fore, ELBOW, WRIST)):
                far = np.linalg.norm(q - p, axis=1); deep = np.sqrt(np.maximum(long ** 2 - far ** 2, 0)); way = np.ones(len(at)) if ahead and x is ELBOW else gaussian_filter1d(np.tanh((W[:, y[s], 2] - W[:, x[s], 2]) / .04), 4); out.append(out[-1] + np.concatenate([q - p, gaussian_filter1d(deep * way, soft * 30)[:, None]], 1))
            joints[s] = np.stack(out, 1) / arm
        trunk = (W[:, 11] + W[:, 12] - W[:, 23] - W[:, 24]) / 2; lean, tilt = np.arctan2(trunk[:, 2], trunk[:, 1]), np.arctan2(trunk[:, 0], trunk[:, 1]); ears = W[:, 7] - W[:, 8]; nose = W[:, 0] - (W[:, 7] + W[:, 8]) / 2
        head = np.stack([np.arctan2(nose[:, 0], nose[:, 2]), np.arctan2(-nose[:, 1], np.hypot(nose[:, 0], nose[:, 2])), np.arctan2(ears[:, 1], np.hypot(ears[:, 0], ears[:, 2]))], 1); return cls(at - start, joints, lean, tilt, yaw, head, 1 / arm, (mid - mid[:1]) / arm)

    def speed(self, side):
        """Of the wrist, in arms a second."""
        return np.linalg.norm(np.gradient(self.joints[side][:, 2], axis=0), axis=1) * 30

    def flipped(self):
        """The same done with the other hand."""
        j = {s: self.joints[o] * [-1, 1, 1] for s, o in zip(SIDES, SIDES[::-1])}; return Seen(self.t, j, self.lean, -self.tilt, -self.yaw, self.head * [-1, 1, -1], self.wide, self.shift * [-1, 1])


if __name__ == "__main__":
    if sys.argv[1] == "read":
        read(*sys.argv[2:5], *map(float, sys.argv[5:7]))
