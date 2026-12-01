"""Marker-based relative localisation from the rendered downward camera (AprilTag 36h11 via OpenCV + IMU-aided PnP)."""
from __future__ import annotations

import math
import numpy as np
import cv2

from .params import Params

# OpenCV camera axes expressed in the body frame (USD camera: -Z forward, +Y up, mounted yaw -90 deg)
R_BODY_CV = np.array([[0.0, -1.0, 0.0],
                      [-1.0, 0.0, 0.0],
                      [0.0, 0.0, -1.0]])


class MarkerLocalizer:
    def __init__(self, p: Params, marker_world: list):
        """marker_world: list of (id, (x, y, z)) marker centres in the world frame (markers lie flat, +y up-image)."""
        c = p.camera
        self.p = p
        self.W, self.H = c.width, c.height
        fx = self.W / (2 * math.tan(math.radians(c.hfov_deg) / 2))
        self.K = np.array([[fx, 0, self.W / 2], [0, fx, self.H / 2], [0, 0, 1]], float)
        self.dist = np.zeros(5)
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, p.marker.dictionary))
        prm = cv2.aruco.DetectorParameters()
        prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        # AprilTag 36h11 has 8x8 cells inside the quiet zone; small tags (~35 px at 1.75 m) need a finer
        # perspective-removal grid and a wider ignored margin to decode reliably.
        prm.perspectiveRemovePixelPerCell = 8
        prm.perspectiveRemoveIgnoredMarginPerCell = 0.2
        prm.errorCorrectionRate = p.marker.error_correction
        self.det = cv2.aruco.ArucoDetector(d, prm)
        s = p.marker.size / 2
        self.obj = {}
        for mid, (x, y, z) in marker_world:
            self.obj[mid] = np.array([[x - s, y + s, z], [x + s, y + s, z], [x + s, y - s, z], [x - s, y - s, z]])
        self.mount = np.array(c.mount)
        self.last_corners = None
        self.last_ids = None

    def detect(self, rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        corners, ids, _ = self.det.detectMarkers(gray)
        self.last_corners, self.last_ids = corners, ids
        return corners, ids

    def estimate(self, rgb, R_imu=None):
        """Return dict(p, R, n, reproj) or None.

        If the IMU attitude R_imu (world<-body) is given, roll/pitch are taken from the IMU, yaw from
        the marker PnP solution, and the translation is re-solved by linear least squares. This removes
        the tilt/translation ambiguity of planar PnP at near-fronto-parallel views."""
        corners, ids = self.detect(rgb)
        if ids is None:
            return None
        objp, imgp = [], []
        for c, i in zip(corners, ids.flatten()):
            if int(i) in self.obj:
                objp.append(self.obj[int(i)])
                imgp.append(c.reshape(4, 2))
        if not objp:
            return None
        objp = np.concatenate(objp).astype(np.float64)
        imgp = np.concatenate(imgp).astype(np.float64)
        if len(objp) == 4:
            # single tag: planar IPPE has two mirror solutions; keep the one whose tilt matches the IMU
            n_sol, rvecs, tvecs, _ = cv2.solvePnPGeneric(objp, imgp, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE)
            if n_sol == 0:
                return None
            best = 0
            if R_imu is not None and n_sol > 1:
                def tilt_err(rv):
                    Rb = cv2.Rodrigues(rv)[0].T @ R_BODY_CV.T
                    return -float(Rb[:, 2] @ R_imu[:, 2])
                best = int(np.argmin([tilt_err(rv) for rv in rvecs]))
            rvec, tvec = rvecs[best], tvecs[best]
        else:
            ok, rvec, tvec = cv2.solvePnP(objp, imgp, self.K, self.dist, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                return None
        Rcw, _ = cv2.Rodrigues(rvec)
        p_cam = (-Rcw.T @ tvec).ravel()
        R_wc = Rcw.T
        R_wb = R_wc @ R_BODY_CV.T
        if R_imu is not None:
            yaw_v = math.atan2(R_wb[1, 0], R_wb[0, 0])
            yaw_i = math.atan2(R_imu[1, 0], R_imu[0, 0])
            d = yaw_v - yaw_i
            Rz = np.array([[math.cos(d), -math.sin(d), 0], [math.sin(d), math.cos(d), 0], [0, 0, 1]])
            R_wb = Rz @ R_imu
            Rcw = (R_wb @ R_BODY_CV).T
            # u x (Rcw X + t) = 0  ->  [u]x t = -[u]x Rcw X
            Kinv = np.linalg.inv(self.K)
            A, b = [], []
            for X, px in zip(objp, imgp):
                u = Kinv @ np.array([px[0], px[1], 1.0])
                ux = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
                A.append(ux)
                b.append(-ux @ (Rcw @ X))
            tvec = np.linalg.lstsq(np.vstack(A), np.concatenate(b), rcond=None)[0].reshape(3, 1)
            rvec, _ = cv2.Rodrigues(Rcw)
            p_cam = (-Rcw.T @ tvec).ravel()
        p_body = p_cam - R_wb @ self.mount
        proj, _ = cv2.projectPoints(objp, rvec, tvec, self.K, self.dist)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - imgp) ** 2, axis=1))))
        if err > self.p.marker.max_reproj_px:
            return None
        return dict(p=p_body, R=R_wb, n=len(objp) // 4, reproj=err)

    def draw(self, rgb, est=None):
        img = rgb.copy()
        if self.last_ids is not None:
            cv2.aruco.drawDetectedMarkers(img, self.last_corners, self.last_ids, (0, 255, 0))
        return img


class RenderedCamera:
    """Replicator render product + RGB annotator on a USD camera prim."""

    def __init__(self, cam_path, width, height):
        import omni.replicator.core as rep
        self.rep = rep
        rep.orchestrator.set_capture_on_play(False)
        self.rp = rep.create.render_product(cam_path, (width, height))
        self.annot = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annot.attach([self.rp])

    def read(self, subframes=1):
        """Render one frame of the current physics state and return RGB (H, W, 3) uint8."""
        self.rep.orchestrator.step(rt_subframes=subframes, delta_time=0.0, pause_timeline=False)
        d = self.annot.get_data()
        if d is None or d.size == 0:
            return None
        return np.ascontiguousarray(d[..., :3])


class SyntheticMarkerSensor:
    """Fast surrogate used only for large parameter sweeps (documented in the README):
    returns the true body pose plus noise whose std grows with range, if the marker plate
    centre is inside the camera FOV. Noise level was fitted to the rendered pipeline."""

    def __init__(self, p: Params, plate_center, rng, sigma0=0.004, sigma_k=0.012):
        self.p, self.c, self.rng = p, np.asarray(plate_center), rng
        self.s0, self.k = sigma0, sigma_k
        self.half = math.radians(p.camera.hfov_deg) / 2 * 0.85

    def estimate(self, p_true, R_true):
        cam = p_true + R_true @ np.array(self.p.camera.mount)
        d = self.c - cam
        h = -d[2]
        if h <= 0.1:
            return None
        ang = math.atan2(np.linalg.norm(d[:2]), h)
        if ang > self.half:
            return None
        sig = self.s0 + self.k * h * h
        return dict(p=p_true + self.rng.normal(0, sig, 3) * np.array([1, 1, 1.5]), R=R_true, n=4, reproj=0.0)
