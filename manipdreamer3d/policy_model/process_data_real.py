from pathlib import Path
import imageio
import json
from tqdm import tqdm
import numpy as np
from scipy.spatial.transform import Rotation


def get_delta_action(action, prev_action, step_idx):
    max_gripper = 0.06776405870914459
    min_gripper = 0.019596902653574944
    xyz_delta = np.array(action[:3]) - np.array(prev_action[:3])
    
    quat_current = np.array(action[3:7])
    quat_prev = np.array(prev_action[3:7])
    
    # 当前和前一姿态的旋转对象
    R_current = Rotation.from_quat(quat_current)
    R_prev = Rotation.from_quat(quat_prev)
    
    # 相对旋转（R_current * R_prev^-1）
    R_delta = R_current * R_prev.inv()
    
    # 转为轴角
    axangle_delta = R_delta.as_rotvec()
    
    delta_action = {
        "world_vector": xyz_delta.tolist(),
        "rot_axangle": axangle_delta.tolist(),
        "gripper": [1 if (action[7] - min_gripper) / (max_gripper - min_gripper) > 0.65 else 0],
        "step": step_idx,
        "is_final_subtask": True,
        "task_description": "",
        "success": "",
    }
    return delta_action


import argparse

def main():
    parser = argparse.ArgumentParser(description="Process IDM Simpler episodes.")
    parser.add_argument('--input_path', type=str, required=True, help='Input directory path')
    parser.add_argument('--output_path', type=str, required=True, help='Output directory path')
    args = parser.parse_args()

    SUCCESS_ONLY = True
    input_path = Path(args.input_path)
    output_path = Path(args.output_path)
    target_video_length = 25  # Example target length
    videos = input_path.glob("front_rgb_*.mp4")
    states = input_path.glob("trajectory_*.json")
    videos = sorted(videos, key=lambda x: x.stem.split("_")[-1])
    states = sorted(states, key=lambda x: x.stem.split("_")[-1])
    print(f"Found {len(videos)} videos and {len(states)} states infos.")
    indices_videos = set(int(x.stem.split("_")[-1]) for x in videos)
    indices_states = set(int(x.stem.split("_")[-1]) for x in states)
    common_indices = indices_videos.intersection(indices_states)
    uncommon_videos = (indices_videos - common_indices).union(indices_states - common_indices)
    
    assert len(states) == len(videos), f"Uncommon indices found: {uncommon_videos}"

    video_index = 0
    for video, state_info in tqdm(zip(videos, states), total=len(videos)):
        # try:
        episode_output_path = output_path / f"{video_index:06d}"
        state_info = json.load(open(state_info, "r"))
        if len(state_info) < target_video_length:
            print(f"Skipping episode {video} due to insufficient length.")
            continue
        images = imageio.mimread(video, memtest=False)
        steps = [get_delta_action(state_info[i+1]["robot_state"], state_info[i]["robot_state"], i) for i in range(len(state_info)-1)] # number of steps is len(images)-1

        episode_output_path.mkdir(parents=True, exist_ok=True)
        for i, image in enumerate(images):
            imageio.imwrite(episode_output_path / f"im_{i:03d}.png", image)
        with open(episode_output_path / "actions.json", "w") as f:
            json.dump(steps, f, indent=4)
        print(f"Processed episode {video_index}")
        # except Exception as e:
        #     print(f"Error processing episode {video}: {e}")
        video_index += 1


if __name__ == "__main__":
    main()