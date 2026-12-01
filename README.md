# Project page: AVM-Twin (Dock, Lock, and Turn)

Static GitHub Pages site. It has no build step and no framework, and nothing loads from a CDN. It is one HTML page with one stylesheet and one small script, and all icons are inline SVG.

```
index.html              page content (all sections)
assets/css/style.css    styles, light/dark via prefers-color-scheme
assets/js/main.js       gripper widget, flip-test chart, copy buttons, lightbox
assets/img/             images (web-sized JPG, each <= 300 KB)
assets/video/           videos (H.264 MP4)
tools/check_links.py    structure + reference + size checker (stdlib only)
.nojekyll               serve files as-is (no Jekyll processing)
```

## Preview locally

```bash
python3 -m http.server 8000      # then open http://localhost:8000
python3 tools/check_links.py --serve
```

`check_links.py` checks tag balance, duplicate ids, `alt` text, in-page anchors and every local `src`/`href`/`poster`.
It also checks the 300 KB per-image and 30 MB repo budgets. Slots that have no file yet are listed as **placeholders** and do not fail the check.

## Media placeholders (drop files with exactly these names)

| Path | What goes there | Notes |
|---|---|---|
| `assets/video/teaser.mp4` | hero teaser, autoplays muted and loops | 16:9, H.264, no audio, ideally < 8 MB. Poster: `assets/img/teaser_poster.jpg` |
| `assets/img/results_landing_mc.png` | landing Monte Carlo figure | shown at 4:3, `object-fit: contain` |
| `assets/img/results_capture_envelope.png` | capture envelope figure | 4:3, contain |
| `assets/img/results_hover_vs_docked.png` | hover vs docked figure | 4:3, contain |
| `assets/img/sim_clamp_closeup.jpg` | Isaac Sim render, clamp close-up | 16:9 |
| `assets/img/sim_onboard_aruco.jpg` | onboard RTX camera frame with ArUco detections | 16:9 |

A missing image shows a striped box with its path. Once you add the file, the image appears and the box goes away, with no HTML changes. A missing teaser shows the poster plus a small "teaser video pending" badge.

To use a different file name or extension, edit the matching `src` in `index.html`. Remove the `data-placeholder` attribute if you want the checker to treat a missing file as an error.

### Converting media

```bash
# image -> web JPG, max 1600 px wide, <= 300 KB
python3 - <<'EOF'
from PIL import Image; import sys
src, dst = "in.png", "assets/img/sim_clamp_closeup.jpg"
im = Image.open(src).convert("RGB"); im.thumbnail((1600, 1600))
im.save(dst, quality=82, optimize=True, progressive=True)
EOF

# teaser: 1280 px, H.264, no audio, web-optimised (ffmpeg is in ../tools/ffmpeg)
ffmpeg -i teaser_master.mov -an -vf "scale=1280:-2" -c:v libx264 -preset slow -crf 26 \
       -pix_fmt yuv420p -movflags +faststart assets/video/teaser.mp4
ffmpeg -ss 2 -i assets/video/teaser.mp4 -frames:v 1 -q:v 3 assets/img/teaser_poster.jpg   # optional new poster
```

Charts in the results slots can be plain PNG figures exported from matplotlib at about 1600 px wide. Keep each under 300 KB, or use JPG for figures with photographic content.

## Other things to update

- **arXiv id**: replace `XXXX.XXXXX` in `index.html` in two places, the hero "Paper" button and the BibTeX block.
- **Code link**: replace `https://github.com/USERNAME/REPO` in `index.html` in two places, the hero "Code" button and the clone line in Reproduce.
- **Video button**: points to the paper's YouTube link (`https://youtu.be/Xq0U4Xig1S0`).
- **Social card**: `og:image` is relative. Once the Pages URL is known, make it absolute (e.g. `https://<user>.github.io/<repo>/assets/img/teaser_poster.jpg`).
- **Flip-test numbers**: edit the JSON block `<script type="application/json" id="flip-data">` in `index.html`.
  It is the single source for the bar chart, the table, the RMSE and the mean error.
- **Gripper widget geometry**: the constants object `G` at the top of `assets/js/main.js` mirrors `src/avm/gripper_geom.py`
  (pivots ±46 mm, L1 = 140, sin φ = s/L1, jaw centre-line points, pipe radius 45, saddle 97 mm below the pin line).
  If the Python module changes, update `G` too. `KNEE_UV` (the bend of the upper arm link) and `PAD_R` are drawing-only values.
  `index.html?s=40#gripper` deep-links the widget to a given stroke.

## Deploy (GitHub Pages)

This folder is a git repo on branch `gh-pages`.

**Option A: a dedicated repo for the page**
```bash
git add -A && git commit -m "Project page"
git remote add origin git@github.com:<user>/<repo>.git
git push -u origin gh-pages
```
Then on GitHub go to Settings → Pages → Build and deployment → Source: *Deploy from a branch*, and pick Branch `gh-pages` with folder `/ (root)`.
The site appears at `https://<user>.github.io/<repo>/`.

**Option B: the `gh-pages` branch of the code repo.** Add the code repo as the remote and push this branch to it, as above.
The branch shares no history with `main`, so it can live alongside the code. Pick `gh-pages` / root in Settings → Pages.

All paths are relative, so the page works under any sub-path and also when opened from a local server.
