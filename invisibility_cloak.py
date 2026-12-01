#!/usr/bin/env python3
"""
Invisibility Cloak (OpenCV + NumPy)

Hold a cloth in front of your webcam and the cloth region is replaced with
the real background behind it, so the cloth looks invisible.

How it works
------------
1. Background capture : step out of frame, grab N frames, take the per-pixel
                        np.median -> a clean image of the empty room.
2. Cloth detection    : convert each frame to HSV and threshold the cloth
                        color with cv2.inRange (handles red's hue wrap-around).
3. Mask cleanup       : morphological open/close, drop tiny blobs, grow a bit
                        and Gaussian-blur the edges (the "feather").
4. Compositing        : out = (1 - alpha) * frame + alpha * background

Works with any room and any cloth color: the background is captured live, and
you click on your cloth to teach the program its color.

Keys
----
  b  recapture background      c  click-to-calibrate cloth color
  d  debug view                a  toggle adaptive background
  l  lock camera exposure/WB   s  save screenshot
  h  toggle help line          q / Esc  quit
"""
from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np

WINDOW = "Invisibility Cloak"
DEBUG_WINDOW = "Debug (raw mask | cleaned mask | background)"
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Trackbar names (kept in one place so they can't drift apart)
TB_HUE, TB_SAT, TB_VAL = "Hue tol", "Sat tol", "Val tol"
TB_CLEAN, TB_FEATHER = "Cleanup", "Feather"


# --------------------------------------------------------------------------- #
# Camera
# --------------------------------------------------------------------------- #
class CameraStream:
    """Reads frames on a background thread so the main loop always gets the
    freshest frame (no stale buffered frames -> lower latency).

    Also accepts a video file path as the source (read synchronously)."""

    def __init__(self, source: int | str, width: int, height: int) -> None:
        self.is_file = not isinstance(source, int)
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            what = f"video file '{source}'" if self.is_file else f"camera {source}"
            raise RuntimeError(
                f"Could not open {what}. Check that it exists, that no other app "
                "is using the camera, and that this app has camera permission. "
                "Try --source 1 for a second camera."
            )
        if not self.is_file:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        self.ended = False
        self._running = True
        self._cap_lock = threading.Lock()
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._thread: threading.Thread | None = None
        self._interval = 1.0 / (self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self._next_file_frame = time.time()

        if not self.is_file:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        while self._running:
            with self._cap_lock:
                ok, frame = self.cap.read()
            if not ok:
                with self._cond:
                    self.ended = True
                    self._cond.notify_all()
                return
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()

    def read(self, last_seq: int) -> tuple[int, np.ndarray] | None:
        """Return (seq, frame) for a frame newer than last_seq, or None on
        timeout / end of stream (check .ended)."""
        if self.is_file:
            # Pace video-file playback to its native FPS.
            time.sleep(max(0.0, self._next_file_frame - time.time()))
            self._next_file_frame = time.time() + self._interval
            with self._cap_lock:
                ok, frame = self.cap.read()
            if not ok:
                self.ended = True
                return None
            return last_seq + 1, frame

        with self._cond:
            self._cond.wait_for(lambda: self._seq != last_seq or self.ended, timeout=0.5)
            if self._seq != last_seq and self._frame is not None:
                return self._seq, self._frame.copy()
            return None

    def set_lock(self, lock: bool) -> bool:
        """Best-effort lock/unlock of auto exposure + white balance.
        Returns True if the driver accepted at least one setting."""
        if self.is_file:
            return False
        with self._cap_lock:
            if lock:
                a = self.cap.set(cv2.CAP_PROP_AUTO_WB, 0)
                b = self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # 0.25 = manual (V4L2)
            else:
                a = self.cap.set(cv2.CAP_PROP_AUTO_WB, 1)
                b = self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)  # 0.75 = auto (V4L2)
        return bool(a or b)

    def release(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        with self._cap_lock:
            self.cap.release()


# --------------------------------------------------------------------------- #
# Step 1: background capture (median of N frames)
# --------------------------------------------------------------------------- #
class BackgroundCapture:
    IDLE, COUNTDOWN, CAPTURING, DONE = "idle", "countdown", "capturing", "done"

    def __init__(self, samples: int = 30, countdown: float = 3.0) -> None:
        self.samples = max(3, samples)
        self.countdown = countdown
        self.state = self.IDLE
        self.background: np.ndarray | None = None
        self._frames: list[np.ndarray] = []
        self._deadline = 0.0

    def start(self) -> None:
        self.state = self.COUNTDOWN
        self._frames = []
        self._deadline = time.time() + self.countdown

    def seconds_left(self) -> int:
        return max(0, math.ceil(self._deadline - time.time()))

    @property
    def progress(self) -> float:
        return len(self._frames) / self.samples

    def update(self, frame: np.ndarray) -> bool:
        """Feed one frame. Returns True on the frame the background is finished."""
        if self.state == self.COUNTDOWN and time.time() >= self._deadline:
            self.state = self.CAPTURING
        if self.state != self.CAPTURING:
            return False

        if self._frames and frame.shape != self._frames[0].shape:
            self._frames = []  # resolution changed mid-capture: start over
        self._frames.append(frame.copy())

        if len(self._frames) >= self.samples:
            stack = np.stack(self._frames, axis=0)
            self.background = np.median(stack, axis=0).astype(np.uint8)
            self._frames = []
            self.state = self.DONE
            return True
        return False


class BackgroundModel:
    """Holds the background image and (optionally) lets it slowly follow
    gradual lighting changes.

    Safety: only pixels that are NOT cloth and that already look very similar
    to the stored background are updated, so a person standing in front of the
    camera is never "absorbed" into the background."""

    def __init__(self, image: np.ndarray, rate: float = 0.01, diff_thresh: int = 12) -> None:
        self.rate = rate
        self.diff_thresh = diff_thresh
        self.reset(image)

    def reset(self, image: np.ndarray) -> None:
        self._float = image.astype(np.float32)
        self.image = image.copy()

    def update(self, frame: np.ndarray, cloth_mask: np.ndarray) -> None:
        if frame.shape != self.image.shape:
            return
        diff = cv2.absdiff(frame, self.image).max(axis=2)
        keep_away = cv2.dilate(cloth_mask, np.ones((15, 15), np.uint8))
        ok = ((diff < self.diff_thresh) & (keep_away == 0)).astype(np.uint8) * 255
        cv2.accumulateWeighted(frame, self._float, self.rate, mask=ok)
        self.image = cv2.convertScaleAbs(self._float)


# --------------------------------------------------------------------------- #
# Step 2: cloth color (HSV) + mask
# --------------------------------------------------------------------------- #
@dataclass
class ClothColor:
    """Cloth color in OpenCV HSV (H 0-179, S/V 0-255). Defaults to red,
    like the original video, so it works out of the box."""
    h: float = 0.0
    s: float = 200.0
    v: float = 150.0
    centers: list[tuple[float, float, float]] = field(default_factory=list)

    @classmethod
    def from_patch(cls, bgr_patch: np.ndarray) -> "ClothColor":
        hsv = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
        # Hue is circular (red sits at both 0 and 179), so average it as an
        # angle. Weight by saturation so washed-out pixels don't skew it.
        ang = hsv[:, 0].astype(np.float64) * (math.pi / 90.0)
        w = hsv[:, 1].astype(np.float64) + 1.0
        mean = math.atan2((np.sin(ang) * w).sum(), (np.cos(ang) * w).sum())
        h = (mean % (2 * math.pi)) * (90.0 / math.pi)
        return cls(h=min(h, 179.0), s=float(np.median(hsv[:, 1])), v=float(np.median(hsv[:, 2])))

    def add_patch(self, bgr_patch: np.ndarray) -> None:
        sample = self.from_patch(bgr_patch)
        self.centers.append((sample.h, sample.s, sample.v))

    def ranges(self, h_tol: int, s_tol: int, v_tol: int) -> list[tuple[np.ndarray, np.ndarray]]:
        centers = self.centers or [(self.h, self.s, self.v)]
        result = []
        for h, s, v in centers:
            # For saturated/bright cloths, avoid accepting near-grey or near-black
            # pixels that commonly occur elsewhere in the scene.
            s_floor = 40 if s >= 80 else 0
            v_floor = 40 if v >= 80 else 0
            s_lo = int(max(s - s_tol, s_floor))
            s_hi = int(min(s + s_tol, 255))
            v_lo = int(max(v - v_tol, v_floor))
            v_hi = int(min(v + v_tol, 255))

            lo_h = int(round(h - h_tol))
            hi_h = int(round(h + h_tol))
            if lo_h < 0:
                spans = [(0, hi_h), (180 + lo_h, 179)]
            elif hi_h > 179:
                spans = [(lo_h, 179), (0, hi_h - 180)]
            else:
                spans = [(lo_h, hi_h)]
            result.extend(
                (np.array([a, s_lo, v_lo], np.uint8), np.array([b, s_hi, v_hi], np.uint8))
                for a, b in spans
            )
        return result


def cloth_mask(hsv: np.ndarray, color: ClothColor, h_tol: int, s_tol: int, v_tol: int) -> np.ndarray:
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in color.ranges(h_tol, s_tol, v_tol):
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lo, hi))
    return mask


def clean_mask(mask: np.ndarray, cleanup: int, min_area_frac: float = 0.002) -> np.ndarray:
    """Open (remove speckles), close (fill holes), drop tiny blobs."""
    if cleanup > 0:
        k = 2 * cleanup + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n > 1:
        keep = np.zeros(n, bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area_frac * mask.size
        mask = (keep[labels] * 255).astype(np.uint8)
    return mask


# --------------------------------------------------------------------------- #
# Steps 3 + 4: soft alpha and compositing
# --------------------------------------------------------------------------- #
def make_alpha(mask: np.ndarray, feather: int, grow: int = 3) -> np.ndarray:
    """Binary mask -> soft float alpha in [0, 1].
    `grow` expands the mask slightly so the cloth's blended edge pixels are
    covered; `feather` then blurs the edge so the seam is invisible."""
    if grow > 0 and mask.any():
        k = 2 * grow + 1
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    alpha = mask.astype(np.float32) / 255.0
    if feather > 0:
        k = 2 * feather + 1
        alpha = cv2.GaussianBlur(alpha, (k, k), 0)
    return alpha


def composite(frame: np.ndarray, background: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """out = (1 - alpha) * frame + alpha * background"""
    if background.shape != frame.shape:
        background = cv2.resize(background, (frame.shape[1], frame.shape[0]))
    a = alpha[..., None]
    out = frame.astype(np.float32) * (1.0 - a) + background.astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# UI helpers
# --------------------------------------------------------------------------- #
def put_text(img, text, org, scale=0.6, color=(255, 255, 255), thick=1) -> None:
    """Draw text on a translucent dark box so it stays readable on any background."""
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    x, y = org
    x0, y0 = max(0, x - 5), max(0, y - th - 5)
    x1, y1 = min(img.shape[1], x + tw + 5), min(img.shape[0], y + base + 4)
    if x1 > x0 and y1 > y0:
        roi = img[y0:y1, x0:x1]
        img[y0:y1, x0:x1] = cv2.addWeighted(roi, 0.45, np.zeros_like(roi), 0.55, 0)
    cv2.putText(img, text, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def put_centered(img, text, y, scale=1.0, color=(255, 255, 255), thick=2) -> None:
    (tw, _), _ = cv2.getTextSize(text, FONT, scale, thick)
    put_text(img, text, ((img.shape[1] - tw) // 2, y), scale, color, thick)


# --------------------------------------------------------------------------- #
# Application
# --------------------------------------------------------------------------- #
class CloakApp:
    def __init__(self, args: argparse.Namespace, stream: CameraStream) -> None:
        self.args = args
        self.stream = stream
        self.color = ClothColor()
        self.capture = BackgroundCapture(args.samples, args.countdown)
        self.bg: BackgroundModel | None = None

        self.adaptive = True
        self.debug = False
        self.calibrating = False
        self.cam_locked = False
        self.show_help = True
        self.flash: tuple[str, float] = ("", 0.0)

        self.mouse = (0, 0)
        self.last_frame: np.ndarray | None = None
        self.last_output: np.ndarray | None = None
        self.coverage = 0.0
        self._raw_mask: np.ndarray | None = None
        self._mask: np.ndarray | None = None

    # ---- small utilities --------------------------------------------------
    def say(self, text: str, seconds: float = 3.0) -> None:
        self.flash = (text, time.time() + seconds)
        print(text)

    def tolerances(self) -> tuple[int, int, int, int, int]:
        g = lambda n: cv2.getTrackbarPos(n, WINDOW)
        return g(TB_HUE), g(TB_SAT), g(TB_VAL), g(TB_CLEAN), g(TB_FEATHER)

    def start_capture(self) -> None:
        self.capture.start()
        self.calibrating = False

    # ---- mouse: click-to-calibrate ---------------------------------------
    def on_mouse(self, event, x, y, flags, param) -> None:
        self.mouse = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN and self.calibrating and self.last_frame is not None:
            r = self.args.patch
            h, w = self.last_frame.shape[:2]
            patch = self.last_frame[max(0, y - r):min(h, y + r + 1), max(0, x - r):min(w, x + r + 1)]
            if patch.size == 0:
                return
            self.color.add_patch(patch)
            self.say(f"Sampled cloth color {len(self.color.centers)}. Click other cloth shades, then press c.")

    # ---- per-frame processing --------------------------------------------
    def process(self, frame: np.ndarray) -> np.ndarray:
        """Returns the clean output image (no HUD)."""
        if self.capture.state in (BackgroundCapture.COUNTDOWN, BackgroundCapture.CAPTURING):
            if self.capture.update(frame) and self.capture.background is not None:
                if self.bg is None:
                    self.bg = BackgroundModel(self.capture.background)
                else:
                    self.bg.reset(self.capture.background)
                self.say("Background captured. Hold up your cloth!")
            return frame

        if self.bg is None or self.calibrating:
            return frame  # nothing to cloak with yet / showing raw view for calibration

        if self.bg.image.shape != frame.shape:  # camera resolution changed
            self.start_capture()
            return frame

        h_tol, s_tol, v_tol, cleanup, feather = self.tolerances()
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        raw = cloth_mask(hsv, self.color, h_tol, s_tol, v_tol)
        mask = clean_mask(raw, cleanup)
        alpha = make_alpha(mask, feather)
        out = composite(frame, self.bg.image, alpha)

        if self.adaptive:
            self.bg.update(frame, mask)

        self._raw_mask, self._mask = raw, mask
        self.coverage = float(np.count_nonzero(mask)) / mask.size
        return out

    # ---- drawing ----------------------------------------------------------
    def draw_hud(self, img: np.ndarray, fps: float) -> np.ndarray:
        hud = img.copy()
        h, w = hud.shape[:2]
        st = self.capture.state

        if st == BackgroundCapture.COUNTDOWN:
            put_centered(hud, "STEP OUT OF FRAME", h // 2 - 10, 1.1, (0, 215, 255), 3)
            put_centered(hud, f"capturing background in {self.capture.seconds_left()}...", h // 2 + 30, 0.7)
        elif st == BackgroundCapture.CAPTURING:
            put_centered(hud, "KEEP STILL - capturing background", h // 2 - 10, 0.9, (0, 215, 255), 2)
            bw = int(w * 0.6)
            x0, y0 = (w - bw) // 2, h // 2 + 20
            cv2.rectangle(hud, (x0, y0), (x0 + bw, y0 + 14), (255, 255, 255), 1)
            cv2.rectangle(hud, (x0, y0), (x0 + int(bw * self.capture.progress), y0 + 14), (0, 215, 255), -1)
        elif self.calibrating:
            put_centered(hud, "CLICK ON THE CLOTH TO SAMPLE ITS COLOR", 40, 0.7, (0, 215, 255), 2)
            cv2.circle(hud, self.mouse, self.args.patch, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.circle(hud, self.mouse, 2, (0, 255, 0), -1, cv2.LINE_AA)
        elif self.coverage > 0.6:
            put_centered(hud, f"Mask covers {self.coverage:.0%} - press c to recalibrate or lower tolerances",
                         40, 0.55, (0, 0, 255), 1)

        put_text(hud, f"{fps:4.1f} FPS", (10, 24), 0.6, (0, 255, 0))
        flags = f"adaptive:{'on' if self.adaptive else 'off'}  lock:{'on' if self.cam_locked else 'off'}"
        put_text(hud, flags, (10, 48), 0.45)
        if time.time() < self.flash[1]:
            put_text(hud, self.flash[0], (10, h - 40 if self.show_help else h - 12), 0.55, (0, 255, 255))
        if self.show_help:
            put_text(hud, "b:bg  c:color  d:debug  a:adapt  l:lock  s:save  h:help  q:quit",
                     (10, h - 12), 0.45)
        return hud

    def debug_view(self) -> np.ndarray | None:
        if self._raw_mask is None or self._mask is None or self.bg is None:
            return None
        h, w = self._mask.shape
        panels = [cv2.cvtColor(self._raw_mask, cv2.COLOR_GRAY2BGR),
                  cv2.cvtColor(self._mask, cv2.COLOR_GRAY2BGR),
                  self.bg.image]
        panels = [cv2.resize(p, (w // 2, h // 2)) for p in panels]
        return np.hstack(panels)

    # ---- keys -------------------------------------------------------------
    def handle_key(self, key: int) -> bool:
        """Returns True if the app should quit."""
        key &= 0xFF
        if key in (ord("q"), 27):
            return True
        if key == ord("b"):
            self.start_capture()
        elif key == ord("c"):
            if self.bg is None:
                self.say("Capture the background first.")
            else:
                if self.calibrating:
                    self.calibrating = False
                    if self.color.centers:
                        self.say(f"Calibrated {len(self.color.centers)} cloth colors.")
                    else:
                        self.say("Calibration canceled; using default red.")
                else:
                    self.color.centers.clear()
                    self.calibrating = True
                    self.say("Click each distinct cloth shade, then press c to finish.")
        elif key == ord("d"):
            self.debug = not self.debug
            if not self.debug:
                try:
                    cv2.destroyWindow(DEBUG_WINDOW)
                except cv2.error:
                    pass
        elif key == ord("a"):
            self.adaptive = not self.adaptive
            self.say(f"Adaptive background {'ON' if self.adaptive else 'OFF'}")
        elif key == ord("l"):
            want = not self.cam_locked
            if self.stream.set_lock(want):
                self.cam_locked = want
                self.say(f"Camera exposure/white balance {'LOCKED' if want else 'unlocked'}")
            else:
                self.say("This camera/driver doesn't support locking exposure.")
        elif key == ord("s"):
            if self.last_output is not None:
                name = datetime.now().strftime("cloak_%Y%m%d_%H%M%S.png")
                cv2.imwrite(name, self.last_output)
                self.say(f"Saved {name}")
        elif key == ord("h"):
            self.show_help = not self.show_help
        return False

    # ---- main loop --------------------------------------------------------
    def run(self) -> None:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        for name, init, maximum in [(TB_HUE, 10, 40), (TB_SAT, 90, 127), (TB_VAL, 100, 127),
                                    (TB_CLEAN, 2, 10), (TB_FEATHER, 4, 20)]:
            cv2.createTrackbar(name, WINDOW, init, maximum, lambda _v: None)
        cv2.setMouseCallback(WINDOW, self.on_mouse)

        if self.args.lock_camera:
            self.cam_locked = self.stream.set_lock(True)

        print(__doc__)
        self.start_capture()

        last_seq, fps, prev, shown_once = 0, 0.0, time.time(), False
        while True:
            item = self.stream.read(last_seq)
            if item is None:
                if self.stream.ended:
                    break
                if self.handle_key(cv2.waitKey(1)):
                    break
                continue

            last_seq, frame = item
            if self.args.mirror:
                frame = cv2.flip(frame, 1)
            self.last_frame = frame

            now = time.time()
            dt, prev = now - prev, now
            if dt > 0:
                fps = (0.9 * fps + 0.1 / dt) if fps else 1.0 / dt

            out = self.process(frame)
            self.last_output = out
            cv2.imshow(WINDOW, self.draw_hud(out, fps))
            shown_once = True

            if self.debug:
                dbg = self.debug_view()
                if dbg is not None:
                    cv2.imshow(DEBUG_WINDOW, dbg)

            if self.handle_key(cv2.waitKey(1)):
                break
            if shown_once and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break  # window closed with the X button

        self.stream.release()
        cv2.destroyAllWindows()


# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Invisibility cloak with OpenCV.")
    p.add_argument("--source", default="0", help="camera index (default 0) or path to a video file")
    p.add_argument("--width", type=int, default=640, help="requested capture width")
    p.add_argument("--height", type=int, default=480, help="requested capture height")
    p.add_argument("--samples", type=int, default=30, help="frames used for the median background")
    p.add_argument("--countdown", type=float, default=3.0, help="seconds to step out of frame")
    p.add_argument("--patch", type=int, default=10, help="radius (px) of the click-to-calibrate patch")
    p.add_argument("--no-mirror", dest="mirror", action="store_false", help="don't flip the image horizontally")
    p.add_argument("--lock-camera", action="store_true", help="try to lock exposure/white balance at start")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    source: int | str = int(args.source) if args.source.isdigit() else args.source
    try:
        stream = CameraStream(source, args.width, args.height)
    except RuntimeError as err:
        sys.exit(f"Error: {err}")
    CloakApp(args, stream).run()


if __name__ == "__main__":
    main()
