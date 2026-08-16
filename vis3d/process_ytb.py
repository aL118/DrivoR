import argparse
import cv2
import os


# Extract video wrt framerate

def split_video_by_hz_precise(video_path, save_dir, target_hz):
    os.makedirs(save_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)

    period = 1.0 / target_hz
    next_t = 0.0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0  # current time in seconds
        
        if t >= next_t:
            out_path = os.path.join(save_dir, f"{saved:06d}.jpg")
            cv2.imwrite(out_path, frame)
            saved += 1
            next_t += period

    cap.release()
    print(f"Saved {saved} frames at exactly {target_hz} Hz.")


def parse_args():
    parser = argparse.ArgumentParser(description="Extract frames from a video at a fixed rate.")
    parser.add_argument("--video", dest="video_path", default='/fs/nexus-projects/sim2real/aliu/OpenVO/data/YTB/nightcrash/YTB.mp4',
                         help="Path to the source video file.")
    parser.add_argument("--save-dir", dest="save_dir", default=None,
                         help="Directory to save extracted frames (default: <video_dir>/frames).")
    parser.add_argument("--hz", dest="target_hz", type=float, default=10,
                         help="Target frame extraction rate in Hz.")
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    save_dir = args.save_dir or os.path.join(os.path.dirname(args.video_path), 'frames')

    # measure FPS
    cap = cv2.VideoCapture(args.video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    print(fps)
    split_video_by_hz_precise(args.video_path, save_dir, args.target_hz)