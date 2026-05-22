# ============================================================
# run_airsim_map_scan.py
#
# AirSim / Unreal MOUT focused low-altitude scanner
# with downward-looking camera.
#
# Purpose:
#   1) Scan only the dense useful MOUT asset area
#   2) Make the drone look toward the dense region center
#   3) Tilt the camera downward for more tactical / realistic views
#   4) Retry at safer altitudes if collision occurs
#
# Run:
#   cd battlefi_local_sim
#   python run_airsim_map_scan.py
#
# Required:
#   Unreal + AirSim Play must be running first.
# ============================================================

import os
os.environ.setdefault("SETUPTOOLS_USE_DISTUTILS", "stdlib")

import time
import math
from pathlib import Path
from datetime import datetime

import numpy as np
from PIL import Image

import airsim


# ============================================================
# Output
# ============================================================

OUT_DIR = Path("./airsim_map_scan_outputs")
FRAME_DIR = OUT_DIR / "frames"

OUT_DIR.mkdir(parents=True, exist_ok=True)
FRAME_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Focused scan settings
# ============================================================

CAMERA_NAME = "0"
IMAGE_TYPE = airsim.ImageType.Scene

# 좁힌 밀집 구역
X_MIN = 590
X_MAX = 700
Y_MIN = -270
Y_MAX = -220

STEP = 10

# 더 낮은 tactical altitude
# 충돌 시 아래 ALTITUDE_RETRY_LIST 순서대로 더 높은 고도로 재시도
SCAN_Z = -30.0
ALTITUDE_RETRY_LIST = [-30.0, -34.0, -38.0, -42.0]

SAFE_START_X = 650.0
SAFE_START_Y = -240.0
SAFE_START_Z = -30.0

# 드론이 바라볼 밀집 구역 중심
TARGET_CENTER_X = 650.0
TARGET_CENTER_Y = -240.0

# 중심을 정확히 보고, 약간 좌우 시야도 확보
YAW_OFFSETS = [0, -12, 12]

# 카메라를 아래로 기울임
# 음수일수록 아래 보기
CAMERA_PITCH_DEG = -25.0

TELEPORT_MODE = True
VELOCITY = 5.0
SLEEP_SEC = 0.45

SKIP_ON_COLLISION = True


# ============================================================
# Utility
# ============================================================

def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{now()}] {msg}", flush=True)


def normalize_yaw(yaw):
    while yaw > 180:
        yaw -= 360
    while yaw < -180:
        yaw += 360
    return yaw


def yaw_toward_target(x, y, target_x, target_y):
    dx = float(target_x) - float(x)
    dy = float(target_y) - float(y)
    yaw_rad = math.atan2(dy, dx)
    return normalize_yaw(math.degrees(yaw_rad))


def make_pose(x, y, z, yaw_deg):
    yaw_rad = math.radians(float(yaw_deg))
    quat = airsim.to_quaternion(0.0, 0.0, yaw_rad)

    return airsim.Pose(
        airsim.Vector3r(float(x), float(y), float(z)),
        quat,
    )


def response_to_pil(response):
    if response is None or response.height == 0 or response.width == 0:
        return None

    img1d = np.frombuffer(response.image_data_uint8, dtype=np.uint8)

    if img1d.size == 0:
        return None

    try:
        img_rgb = img1d.reshape(response.height, response.width, 3)
    except Exception:
        return None

    return Image.fromarray(img_rgb).convert("RGB")


def get_collision_info_safe(client):
    try:
        return client.simGetCollisionInfo()
    except Exception:
        return None


def has_collision(client):
    collision = get_collision_info_safe(client)
    if collision is None:
        return False, ""

    if collision.has_collided:
        return True, collision.object_name

    return False, ""


def clear_old_scan_outputs():
    for p in FRAME_DIR.glob("*.jpg"):
        try:
            p.unlink()
        except Exception:
            pass

    csv_path = OUT_DIR / "map_scan_index.csv"
    if csv_path.exists():
        try:
            csv_path.unlink()
        except Exception:
            pass


def set_camera_pitch(client, camera_name="0", pitch_deg=-25.0):
    """
    Set camera to look downward relative to the vehicle.
    """
    pitch_rad = math.radians(float(pitch_deg))
    quat = airsim.to_quaternion(pitch_rad, 0.0, 0.0)

    camera_pose = airsim.Pose(
        airsim.Vector3r(0.0, 0.0, 0.0),
        quat
    )

    try:
        client.simSetCameraPose(camera_name, camera_pose)
    except Exception as e:
        log(f"[WARN] simSetCameraPose failed: {repr(e)}")


def connect_and_initialize():
    log("Connecting to AirSim...")

    client = airsim.MultirotorClient()
    client.confirmConnection()

    log("Connected.")

    try:
        client.enableApiControl(True)
        time.sleep(0.2)

        client.armDisarm(True)
        time.sleep(0.2)

        safe_pose = make_pose(
            SAFE_START_X,
            SAFE_START_Y,
            SAFE_START_Z,
            0.0,
        )

        client.simSetVehiclePose(safe_pose, True)
        time.sleep(0.5)

        try:
            client.takeoffAsync(timeout_sec=8).join()
        except Exception as e:
            log(f"[WARN] takeoff skipped: {repr(e)}")

        try:
            client.moveToZAsync(SAFE_START_Z, 4, timeout_sec=10).join()
            client.hoverAsync().join()
        except Exception as e:
            log(f"[WARN] moveToZ/hover skipped: {repr(e)}")

        set_camera_pitch(client, CAMERA_NAME, CAMERA_PITCH_DEG)

        log(
            f"Initialized at safe pose: "
            f"x={SAFE_START_X}, y={SAFE_START_Y}, z={SAFE_START_Z}, "
            f"camera_pitch={CAMERA_PITCH_DEG}"
        )

    except Exception as e:
        log(f"[WARN] initialization issue: {repr(e)}")

    return client


def move_to_viewpoint_once(client, x, y, z, yaw_deg):
    if TELEPORT_MODE:
        pose = make_pose(x, y, z, yaw_deg)
        client.simSetVehiclePose(pose, True)

        try:
            client.hoverAsync().join()
        except Exception:
            pass

        time.sleep(SLEEP_SEC)

    else:
        try:
            yaw_mode = airsim.YawMode(is_rate=False, yaw_or_rate=float(yaw_deg))
            client.moveToPositionAsync(
                float(x),
                float(y),
                float(z),
                VELOCITY,
                yaw_mode=yaw_mode,
                timeout_sec=30,
            ).join()
        except TypeError:
            client.moveToPositionAsync(
                float(x),
                float(y),
                float(z),
                VELOCITY,
            ).join()

        try:
            client.hoverAsync().join()
        except Exception:
            pass

        time.sleep(SLEEP_SEC)

    # 이동 후 카메라 pitch 다시 보장
    set_camera_pitch(client, CAMERA_NAME, CAMERA_PITCH_DEG)
    time.sleep(0.05)


def move_to_viewpoint_with_collision_retry(client, x, y, yaw_deg):
    last_collision_object = ""

    for z in ALTITUDE_RETRY_LIST:
        try:
            move_to_viewpoint_once(client, x, y, z, yaw_deg)
        except Exception as e:
            log(
                f"[WARN] movement error at x={x}, y={y}, z={z}, yaw={yaw_deg}: {repr(e)}"
            )
            continue

        collided, obj_name = has_collision(client)

        if not collided:
            return True, z, ""

        last_collision_object = obj_name
        log(
            f"[WARN] collision at x={x:.1f}, y={y:.1f}, z={z:.1f}, "
            f"yaw={yaw_deg:.1f}, object={obj_name}; retrying higher..."
        )

    return False, ALTITUDE_RETRY_LIST[-1], last_collision_object


def capture_frame(client, frame_path, max_retries=2):
    for _ in range(max_retries):
        try:
            responses = client.simGetImages([
                airsim.ImageRequest(CAMERA_NAME, IMAGE_TYPE, False, False)
            ])

            if not responses or responses[0].height == 0:
                time.sleep(0.1)
                continue

            img = response_to_pil(responses[0])

            if img is None:
                time.sleep(0.1)
                continue

            img.save(frame_path, quality=92)
            return True

        except Exception:
            time.sleep(0.1)

    return False


def build_grid_waypoints():
    xs = list(range(X_MIN, X_MAX + 1, STEP))
    ys = list(range(Y_MIN, Y_MAX + 1, STEP))

    waypoints = []
    idx = 0

    for row_i, y in enumerate(ys):
        row_xs = xs if row_i % 2 == 0 else list(reversed(xs))

        for x in row_xs:
            base_yaw = yaw_toward_target(
                x=x,
                y=y,
                target_x=TARGET_CENTER_X,
                target_y=TARGET_CENTER_Y,
            )

            for offset in YAW_OFFSETS:
                yaw = normalize_yaw(base_yaw + offset)

                waypoints.append(
                    {
                        "idx": idx,
                        "x": float(x),
                        "y": float(y),
                        "requested_z": float(SCAN_Z),
                        "yaw_deg": float(yaw),
                        "yaw_offset": float(offset),
                    }
                )
                idx += 1

    return waypoints


def main():
    log("=" * 80)
    log("AirSim MOUT focused downward-camera scan started")
    log(f"OUT_DIR={OUT_DIR.resolve()}")
    log(f"FRAME_DIR={FRAME_DIR.resolve()}")
    log(f"X_RANGE=[{X_MIN}, {X_MAX}]")
    log(f"Y_RANGE=[{Y_MIN}, {Y_MAX}]")
    log(f"STEP={STEP}")
    log(f"SCAN_Z={SCAN_Z}")
    log(f"ALTITUDE_RETRY_LIST={ALTITUDE_RETRY_LIST}")
    log(f"TARGET_CENTER=({TARGET_CENTER_X}, {TARGET_CENTER_Y})")
    log(f"YAW_OFFSETS={YAW_OFFSETS}")
    log(f"CAMERA_PITCH_DEG={CAMERA_PITCH_DEG}")
    log(f"TELEPORT_MODE={TELEPORT_MODE}")

    clear_old_scan_outputs()

    client = connect_and_initialize()

    waypoints = build_grid_waypoints()
    log(f"Total viewpoints: {len(waypoints)}")

    saved = 0
    failed = 0
    skipped_collision = 0
    recovered_collision = 0

    csv_path = OUT_DIR / "map_scan_index.csv"

    with open(csv_path, "w", encoding="utf-8-sig") as f:
        f.write(
            "idx,x,y,requested_z,used_z,yaw_deg,yaw_offset,camera_pitch_deg,"
            "image_path,success,collision_skipped,collision_object\n"
        )

        for i, wp in enumerate(waypoints):
            x = wp["x"]
            y = wp["y"]
            requested_z = wp["requested_z"]
            yaw = wp["yaw_deg"]
            yaw_offset = wp["yaw_offset"]

            success_move, used_z, collision_object = move_to_viewpoint_with_collision_retry(
                client=client,
                x=x,
                y=y,
                yaw_deg=yaw,
            )

            if not success_move and SKIP_ON_COLLISION:
                skipped_collision += 1
                failed += 1

                f.write(
                    f"{wp['idx']},{x},{y},{requested_z},{used_z},{yaw},{yaw_offset},"
                    f"{CAMERA_PITCH_DEG},,False,True,{collision_object}\n"
                )
                f.flush()

                log(
                    f"[{i+1:04d}/{len(waypoints)}] "
                    f"SKIP collision x={x:.1f}, y={y:.1f}, "
                    f"requested_z={requested_z:.1f}, final_z={used_z:.1f}, "
                    f"yaw={yaw:.1f}, object={collision_object}"
                )
                continue

            if used_z != requested_z:
                recovered_collision += 1

            frame_name = (
                f"scan_{wp['idx']:04d}_"
                f"x{x:+.0f}_y{y:+.0f}_z{used_z:+.0f}_yaw{yaw:+.0f}.jpg"
            )
            frame_path = FRAME_DIR / frame_name

            success_capture = capture_frame(client, frame_path)

            if success_capture:
                saved += 1
            else:
                failed += 1
                log(f"[WARN] failed capture at idx={wp['idx']}")

            f.write(
                f"{wp['idx']},{x},{y},{requested_z},{used_z},{yaw},{yaw_offset},"
                f"{CAMERA_PITCH_DEG},{frame_path},{success_capture},False,\n"
            )
            f.flush()

            log(
                f"[{i+1:04d}/{len(waypoints)}] "
                f"x={x:.1f}, y={y:.1f}, requested_z={requested_z:.1f}, "
                f"used_z={used_z:.1f}, yaw={yaw:.1f}, "
                f"saved={success_capture}"
            )

    try:
        client.hoverAsync().join()
        client.armDisarm(False)
        client.enableApiControl(False)
    except Exception:
        pass

    log("=" * 80)
    log("AirSim MOUT focused downward-camera scan finished")
    log(f"Saved frames: {saved}")
    log(f"Failed/skipped frames: {failed}")
    log(f"Collision-recovered viewpoints: {recovered_collision}")
    log(f"Collision-skipped viewpoints: {skipped_collision}")
    log(f"Index CSV: {csv_path.resolve()}")
    log(f"Frames: {FRAME_DIR.resolve()}")


if __name__ == "__main__":
    main()