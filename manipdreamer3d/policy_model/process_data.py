from pathlib import Path
import imageio
import json
from tqdm import tqdm
import numpy as np
from scipy.spatial.transform import Rotation


def cumulative_axis_angle(rot_axangle):
    """
    计算按顺序执行多个轴角旋转后的等效轴角变化量（精确计算）。

    参数:
        rot_axangle: np.ndarray, 形状为 (N, 3) 的数组，每行是一个轴角旋转矢量 [θx, θy, θz]。

    返回:
        total_axis_angle: np.ndarray, 形状 (3,)，等效轴角矢量 [θx, θy, θz]。
    """
    # 初始化总旋转为单位矩阵
    R_total = np.eye(3)

    for axangle in rot_axangle:
        # 将当前轴角转换为旋转矩阵
        theta = np.linalg.norm(axangle)  # 旋转角度
        if theta < 1e-10:
            continue  # 忽略零旋转
        axis = axangle / theta  # 旋转轴单位向量
        R = Rotation.from_rotvec(axangle).as_matrix()  # 轴角 -> 旋转矩阵
        R_total = R @ R_total  # 按顺序左乘（固定坐标系下的连续旋转）

    # 从总旋转矩阵提取等效轴角
    total_rotation = Rotation.from_matrix(R_total)
    total_axis_angle = total_rotation.as_rotvec()

    return total_axis_angle


def combine_steps(steps):
    world_vectors = np.array([step["world_vector"] for step in steps])
    rot_axangle = np.array([step["rot_axangle"] for step in steps])

    gripper = steps[-1]["gripper"]
    terminate_episode = steps[-1]["terminate_episode"] if "terminate_episode" in steps[-1] else False
    success = steps[-1]["success"]
    task_description = steps[-1]["task_description"]
    is_final_subtask = steps[-1]["is_final_subtask"]

    # 1. accumulate world_vector
    combined_world_vector = np.sum(world_vectors, axis=0).tolist()
    # 2. accumulate rot_axangle
    combined_rot_axangle = cumulative_axis_angle(rot_axangle).tolist()
    combined_step = {
        "world_vector": combined_world_vector,
        "rot_axangle": combined_rot_axangle,
        "gripper": gripper,
        "terminate_episode": terminate_episode,
        "success": success,
        "task_description": task_description,
        "is_final_subtask": is_final_subtask,
    }
    return combined_step


def get_step_actions(steps, sampled_indices):
    result_steps = []
    for i in range(len(sampled_indices) - 1):
        start_idx = sampled_indices[i]
        end_idx = sampled_indices[i + 1]
        if start_idx == end_idx:
            step = steps[start_idx].copy()
            step["step"] = i
        else:
            selected_steps = steps[start_idx:end_idx]
            step = combine_steps(selected_steps)
            step["step"] = i
        result_steps.append(step)
    return result_steps


def process_episode(images, steps, target_length):
    action_start, action_end = None, None
    for i, step in enumerate(steps):
        if step["gripper"][0] == -1 and action_start is None:
            action_start = i
        if step["gripper"][0] == 1 and action_start is not None:
            action_end = i
            break

    def get_sampled_indices(total_length, target_length, action_start, action_end):
        sampled_indices = np.linspace(0, total_length - 1, target_length).astype(int)
        num_before_start = np.sum(sampled_indices <= action_start)
        num_during_action = np.sum(
            (sampled_indices > action_start) & (sampled_indices <= action_end)
        )
        num_after_end = np.sum(sampled_indices > action_end)
        sampled_before_start = np.linspace(0, action_start, num_before_start).astype(
            int
        )
        sampled_during_action = np.linspace(
            action_start, action_end, num_during_action + 1
        ).astype(int)
        sampled_after_end = np.linspace(
            action_end, total_length - 1, num_after_end + 1
        ).astype(int)
        sampled_indices = np.concatenate(
            [sampled_before_start[:-1], sampled_during_action[:-1], sampled_after_end]
        )
        return sampled_indices

    sampled_indices = get_sampled_indices(
        len(images), target_length, action_start, action_end
    )
    images = [images[i] for i in sampled_indices]
    steps = get_step_actions(steps, sampled_indices)
    return images, steps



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
    episodes = []
    meta_infos = []
    models = input_path.glob("*")
    for model in models:
        scenes = model.glob("*")
        for scene in scenes:
            settings = scene.glob("*")
            for setting in settings:
                tasks = setting.glob("*")
                for task in tasks:
                    inits = task.glob("*")
                    for init in inits:
                        data = list(init.glob("*.json"))
                        videos = list(init.glob("*.mp4"))
                        if SUCCESS_ONLY:
                            data = [d for d in data if "success" in d.name]
                            videos = [v for v in videos if "success" in v.name]
                        data = sorted(data)
                        videos = sorted(videos)
                        assert len(data) == len(videos)
                        for d, v in zip(data, videos):
                            episodes.append(v)
                            meta_infos.append(d)
    print(f"Found {len(episodes)} episodes and {len(meta_infos)} meta infos.")
    episode_index = 0
    for episode, meta_info in tqdm(zip(episodes, meta_infos), total=len(episodes)):
        try:
            episode_output_path = output_path / f"{episode_index:06d}"
            meta_info = json.load(open(meta_info, "r"))
            if len(meta_info["steps"]) < target_video_length:
                print(f"Skipping episode {episode} due to insufficient length.")
                continue
            images = imageio.mimread(episode)
            steps = meta_info["steps"]
            # images, steps = process_episode(images, steps, target_video_length)

            episode_output_path.mkdir(parents=True, exist_ok=True)
            for i, image in enumerate(images):
                imageio.imwrite(episode_output_path / f"im_{i:03d}.png", image)
            with open(episode_output_path / "actions.json", "w") as f:
                json.dump(steps, f, indent=4)
            print(f"Processed episode {episode_index}")
        except Exception as e:
            print(f"Error processing episode {episode}: {e}")
        episode_index += 1


if __name__ == "__main__":
    main()