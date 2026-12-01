# Invisibility Cloak (OpenCV)

Hold a cloth in front of your webcam and it disappears: the cloth region is replaced with the real background behind it.
Works in any room and with any cloth color.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python invisibility_cloak.py
```

## Using it

1. **Step out of the frame** when you see the countdown. The app records ~30 frames and takes their median, which is a clean image of your empty room.
2. Step back in and hold up your cloth. A **red** cloth works immediately.
3. Using a different or patterned cloth? Press **`c`**, click on each distinct cloth shade (including shaded or folded areas), then press **`c`** again to finish. Sample the cloth itself, not its background.
4. Fine-tune with the sliders under the video (see below).

| Key | Action |
|-----|--------|
| `b` | Recapture the background (do this if you move the camera or the room changes a lot) |
| `c` | Start/finish multi-color cloth calibration |
| `d` | Debug view: raw mask, cleaned mask, background |
| `a` | Toggle adaptive background (follows slow lighting changes) |
| `l` | Try to lock the camera's auto exposure / white balance |
| `s` | Save a screenshot |
| `h` | Show/hide the help line |
| `q` / `Esc` | Quit |

| Slider | What it does |
|--------|--------------|
| Hue tol | How much the cloth's shade can vary (raise if parts of the cloth show through) |
| Sat tol / Val tol | Tolerance for color intensity / brightness (raise for shadows and folds) |
| Cleanup | Removes speckles and fills holes in the mask |
| Feather | Softens the edge so the seam is invisible |

## Command-line options

```
--source 0          camera index, or a path to a video file
--width / --height  requested resolution (default 640x480)
--samples 30        frames used for the median background
--countdown 3       seconds to step out of frame
--no-mirror         don't flip the image horizontally
--lock-camera       try to lock exposure/white balance at start
```

## Tips for the best result

- **Keep the camera still** after the background is captured. This is the one hard requirement.
- Pick a cloth that is **solid, saturated and matte** (red, green, blue) for the cleanest result. For a patterned cloth, sample each distinct shade with `c`; grey/white/black fabric can still blend into similar colors elsewhere in the scene.
- Avoid wearing or having the cloth's color in the room. Anything that color will vanish too.
- Good, even lighting helps. Press `l` to stop auto-exposure from fighting you (not every webcam supports this).
- If the mask covers most of the screen, the app warns you. Press `c` and recalibrate, or lower the tolerances.
- No webcam handy? `python invisibility_cloak.py --source my_video.mp4` works too.

## How it works

1. `BackgroundCapture`: median of N frames gives a clean background and removes you if you're moving.
2. `ClothColor` + `cloth_mask`: HSV threshold with `cv2.inRange`, with hue wrap-around handling so red (hue near 0 and 179) works.
3. `clean_mask`: morphological open/close, plus removal of tiny blobs.
4. `make_alpha` + `composite`: grow and blur the mask, then `out = (1 - alpha) * frame + alpha * background`.
5. `BackgroundModel`: slowly adapts the background to lighting drift, only in pixels that are not cloth and already look like the background, so a person standing still is never absorbed.
