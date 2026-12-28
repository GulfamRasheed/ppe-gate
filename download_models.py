"""
download_models.py - download the MediaPipe Pose Landmarker model (about 6 MB).
Run once:  python download_models.py
"""
import urllib.request

import config


def main():
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dest = config.POSE_MODEL_PATH
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"Already downloaded: {dest}")
        return
    print(f"Downloading {config.POSE_MODEL_URL}")
    urllib.request.urlretrieve(config.POSE_MODEL_URL, dest)
    size = dest.stat().st_size
    if size < 100_000:
        dest.unlink()
        raise SystemExit("Download failed (file too small). Check your internet connection.")
    print(f"Saved {dest} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
