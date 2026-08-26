import argparse
import os
import sys

import cv2


# Extract video wrt framerate

def open_video(video_path):
    """cv2.VideoCapture never raises: handed a path that does not exist it
    returns a capture that simply is not opened, whose FPS reads back as -1.0
    and whose first read() fails. Every caller downstream then behaves as if the
    clip were empty rather than missing, so a failed download surfaces as the
    perfectly calm 'Saved 0 frames'. Fail here instead."""
    if not os.path.isfile(video_path):
        sys.exit(f"No such video: {video_path}\n"
                 f"(if process_ytb.sh just ran, check that the download actually "
                 f"succeeded -- curl does not create the target directory.)")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        sys.exit(f"Could not open {video_path} ({os.path.getsize(video_path)} bytes). "
                 f"A truncated or HTML-error-page download looks like this.")
    return cap


def split_video_by_hz_precise(video_path, save_dir, target_hz):
    os.makedirs(save_dir, exist_ok=True)
    cap = open_video(video_path)

    period = 1.0 / target_hz
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0  # current time in seconds
        
        # saved * period rather than an accumulator: adding `period` each time
        # compounds float error (0.1 is not representable), which slips the
        # sample point by a whole source frame partway through a clip and makes
        # the extracted rate not quite the one requested.
        if t >= saved * period:
            out_path = os.path.join(save_dir, f"{saved:06d}.jpg")
            cv2.imwrite(out_path, frame)
            saved += 1

    cap.release()
    if saved == 0:
        sys.exit(f"Decoded 0 frames from {video_path}; the file opened but "
                 f"yielded no images, so it is very likely truncated.")
    print(f"Saved {saved} frames at exactly {target_hz} Hz.")


def parse_args():
    parser = argparse.ArgumentParser(description="Extract frames from a video at a fixed rate.")
    parser.add_argument("--video", dest="video_path", required=True,
                         help="Path to the source video file.")
    parser.add_argument("--save-dir", dest="save_dir", default=None,
                         help="Directory to save extracted frames (default: <video_dir>/frames).")
    parser.add_argument("--hz", dest="target_hz", type=float, default=2,
                         help="Target frame extraction rate in Hz. Defaults to navsim's "
                              "own 2 Hz, so a clip needs no subsampling at export.")
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    save_dir = args.save_dir or os.path.join(os.path.dirname(args.video_path), 'frames')

    # measure FPS
    cap = open_video(args.video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    print(f"source fps: {fps}")
    split_video_by_hz_precise(args.video_path, save_dir, args.target_hz)