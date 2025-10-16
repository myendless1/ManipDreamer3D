import json
import imageio
import cv2
from pathlib import Path


def draw_points_on_image(image, object_point, gripper_center, gripper_open):
    # Ensure image is RGB (cv2 uses BGR by default)
    if image.shape[-1] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    img = image.copy()
    # Draw object point in red
    if object_point is not None:
        pt = tuple(int(x) for x in object_point)
        cv2.circle(img, pt, 8, (0, 0, 255), -1)  # Red in BGR
    # Draw gripper center in green (open) or blue (closed)
    if gripper_center is not None:
        pt = tuple(int(x) for x in gripper_center)
        color = (
            (0, 255, 0) if gripper_open == 1 else (255, 0, 0)
        )  # Green or Blue in BGR
        cv2.circle(img, pt, 12, color, -1)
    return img


def visualize_folder(folder_path):
    folder = Path(folder_path)
    data_path = folder / "data.json"
    if not data_path.exists():
        print(f"No data.json in {folder}")
        return
    with open(data_path, "r") as f:
        data = json.load(f)
    gripper_centers = data["gripper_centers"]
    gripper_opens = data["gripper_opens"]
    object_trajectory = data["object_trajectory"]
    # Find all frames
    frame_files = sorted(folder.glob("im_*.png"))
    frames = [imageio.imread(str(f)) for f in frame_files]
    output_frames = []
    for idx, image in enumerate(frames):
        obj_pt = object_trajectory[idx] if idx < len(object_trajectory) else None
        grip_ctr = gripper_centers[idx] if idx < len(gripper_centers) else None
        grip_open = gripper_opens[idx] if idx < len(gripper_opens) else None
        out_img = draw_points_on_image(image, obj_pt, grip_ctr, grip_open)
        output_frames.append(out_img)
    # Save as video (gif/mp4)
    out_path = folder / "visualized.mp4"
    imageio.mimsave(str(out_path), output_frames, format="MP4", fps=10)
    print(f"Saved visualization to {out_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Visualize dataset folder.")
    parser.add_argument('--folder', type=str, required=True, help='Path to the folder to visualize')
    args = parser.parse_args()
    dataset_root = Path(args.folder)
    for subfolder in dataset_root.iterdir():
        if subfolder.is_dir():
            visualize_folder(subfolder)


if __name__ == "__main__":
    main()
