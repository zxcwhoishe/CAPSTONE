import os
import cv2
import numpy as np
from glob import glob

# -----------------------------------------
# SETTINGS
# -----------------------------------------
FRAME_DIR = "data/raw/"
OUT_LANE = "data/patches/lane/"
OUT_NOT = "data/patches/not_lane/"
PATCH_SIZE = 16

os.makedirs(OUT_LANE, exist_ok=True)
os.makedirs(OUT_NOT, exist_ok=True)

MAX_LANE_PER_FRAME = 1200     # good balance
MAX_NOT_PER_FRAME = 600       # keep dataset balanced


# -----------------------------------------
# STRONG LANE MASK (black-hat + darkness)
# -----------------------------------------
def get_lane_mask(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Black-hat → strong response on dark thin strokes
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    # Strong threshold (only darkest edges)
    mask = cv2.inRange(blackhat, 25, 255)

    # Remove bright areas (floor, carpet, timestamp)
    dark_only = cv2.inRange(gray, 0, 150)
    mask = cv2.bitwise_and(mask, dark_only)

    # Small cleanup
    mask = cv2.medianBlur(mask, 5)

    return mask


# -----------------------------------------
# EXTRACT PATCH FROM GRAYSCALE IMAGE
# -----------------------------------------
def extract_patch(gray, x, y, size=PATCH_SIZE):
    half = size // 2
    if (x < half or y < half or
        x + half >= gray.shape[1] or
        y + half >= gray.shape[0]):
        return None
    return gray[y-half:y+half, x-half:x+half]


# -----------------------------------------
# MAIN
# -----------------------------------------
def main():
    frames = sorted(glob(FRAME_DIR + "/*.png"))
    print(f"Found {len(frames)} frames.")

    lane_total = 0
    not_total = 0

    for path in frames:
        frame = cv2.imread(path)
        if frame is None:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = get_lane_mask(frame)

        # Lane pixel coords
        ys, xs = np.where(mask > 0)

        # Cap max per frame
        if len(xs) > MAX_LANE_PER_FRAME:
            idx = np.random.choice(len(xs), MAX_LANE_PER_FRAME, replace=False)
            xs = xs[idx]
            ys = ys[idx]

        # Non-lane coords
        ys_not, xs_not = np.where(mask == 0)
        if len(xs_not) > MAX_NOT_PER_FRAME:
            idx = np.random.choice(len(xs_not), MAX_NOT_PER_FRAME, replace=False)
            xs_not = xs_not[idx]
            ys_not = ys_not[idx]

        # ---- Save lane patches ----
        for x, y in zip(xs, ys):
            patch = extract_patch(gray, x, y)
            if patch is None:
                continue
            cv2.imwrite(f"{OUT_LANE}/lane_{lane_total}.png", patch)
            lane_total += 1

        # ---- Save not-lane patches ----
        for x, y in zip(xs_not, ys_not):
            patch = extract_patch(gray, x, y)
            if patch is None:
                continue
            cv2.imwrite(f"{OUT_NOT}/not_{not_total}.png", patch)
            not_total += 1

        print(f"{path} | lanes: {lane_total} | not-lane: {not_total}")

    print("\nDONE.")
    print(f"Total lane patches: {lane_total}")
    print(f"Total not-lane patches: {not_total}")


if __name__ == "__main__":
    main()
