import json
from PIL import Image
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset
import imageio


## V1 ops
# the difinition only fits for bridge-v1 and bridge-v2
pickplace_ops_v1 = [
    "lift",
    "take",
    "put",
    "pick",
    # "wipe", "zip", "unzip",
]
# key operation envolves rotation of hinge objects or gripper, cannot be modeled
_ = [
    "twist", "fold","open","close","turn","lever","upright","topple","right","pour","flip","move",
]

## V2 ops
pickplace_ops_v2 = [
    "move","pick","put","lift","position","relocate","place","take",
]

# difficult to model
_ = [
    "adjust", "slide", "uncover", "grasp", "shift",
    "throw", "store", "wipe", "sweep",
    "transfer", "cover", "stack", "balance",
    "arrange", "lay", "wrap", "assemble",
    "drop", "remove", "insert",
    "disassemble", "retrieve", "separate"
    ]

# key operation envolves rotation of hinge objects or gripper, cannot be modeled
_ = [
    "rotate","flip","open","tilt","close","turn","fold","bend","tip","invert","unfold",
    "straighten","drag","align","replace","touch","hold","keep","set","attach","stand","flatten","pull",
]

# uncertain or invalid operations
_ = [
    "fully", "clean", "rearrange","push", "dry","stretch","spread","fix","grab","pinch","press",
]


class StaticTaskDataset(Dataset):
    def __init__(
        self,
        data_path,
        bridge_version="v1",
        v2_language_convert_file="__assets__/language_v2.json",
    ):
        self.data_path = Path(data_path)
        self.episodes = (
            self.get_episodes_v1(data_path)
            if bridge_version == "v1"
            else self.get_episodes_v2(data_path) if bridge_version == "v2" else []
        )
        tasks = set()

        episodes = []
        pickplace_ops = (
            pickplace_ops_v1
            if bridge_version == "v1"
            else pickplace_ops_v2 if bridge_version == "v2" else []
        )
        self.lang_convert_map = None
        self.v2_language_convert_file = v2_language_convert_file
        lang_convert_fn = (
            self.lang_convert_fn_v1
            if bridge_version == "v1"
            else self.lang_convert_fn_v2
        )

        for episode in self.episodes:
            if not (episode / "lang.txt").exists():
                continue
            lang = open(episode / "lang.txt", "r").read().strip().split("\n")[0].strip()
            lang = lang_convert_fn(lang)
            first_word = lang.split(" ")[0]
            if first_word not in pickplace_ops:
                continue
            tasks.add(lang)
            episodes.append(episode)
        self.episodes = sorted(episodes)
        self.tasks = sorted(list(tasks))

    def get_episodes_v1(self, data_path):
        scenes = Path(data_path).glob("*")
        episodes = []
        for scene in scenes:
            tasks = scene.glob("*")
            for task in tasks:
                datetimes = task.glob("*")
                for datetime in datetimes:
                    traj_groups = (datetime / "raw").glob("*")
                    for traj_group in traj_groups:
                        trajs = traj_group.glob("*")
                        for traj in trajs:
                            if (traj / "policy_out.pkl").exists():
                                episodes.append(traj)
        return episodes

    def get_episodes_v2(self, data_path):
        scenes = Path(data_path).glob("*")
        episodes = []
        for scene in scenes:
            tasks = scene.glob("*")
            for task in tasks:
                variations = task.glob("*")
                for variation in variations:
                    datetimes = variation.glob("*")
                    for datetime in datetimes:
                        traj_groups = (datetime / "raw").glob("*")
                        for traj_group in traj_groups:
                            trajs = traj_group.glob("*")
                            for traj in trajs:
                                if (traj / "policy_out.pkl").exists():
                                    episodes.append(traj)
        return episodes

    def lang_convert_fn_v1(self, lang):
        return lang

    def lang_convert_fn_v2(self, lang):
        if self.lang_convert_map is None:
            self.lang_convert_map = json.load(open(self.v2_language_convert_file, "r"))
        if lang in self.lang_convert_map:
            return self.lang_convert_map[lang]
        else:
            return lang

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        episode_path = self.episodes[idx]
        lang = (
            open(episode_path / "lang.txt", "r").read().strip().split("\n")[0].strip()
        )
        # images = episode_path / "im_*.jpg"
        images = sorted(
            (episode_path / "images0").glob("im_*.jpg"),
            key=lambda x: int(x.stem.split("_")[1]),
        )
        images = [np.array(Image.open(img)) for img in images]
        import pickle

        policy = pickle.load((episode_path / "policy_out.pkl").open("rb"))
        actions = np.array([p["actions"] for p in policy])
        gripper_open = actions[:, -1].tolist()
        assert len(images) == len(gripper_open) + 1, f"The length of images and gripper_open does not match in {episode_path}"
        return {
            "lang": lang,
            "images": images,
            "episode_path": str(episode_path),
            "gripper_open": gripper_open,
            "actions": actions.tolist(),
        }


class SimplerEnvStaticTaskDataset(Dataset):
    def __init__(self, data_path, success_only=True):
        self.data_path = Path(data_path)
        self.tasks = set()
        self.episodes = self.get_episodes_simpler_env(data_path, success_only)
        self.episodes = sorted(self.episodes)
        self.tasks = sorted(list(self.tasks))

    def get_episodes_simpler_env(self, data_path, success_only):
        format_dirs = Path(data_path).glob("*")
        episodes = []
        for format_dir in format_dirs:
            task_rngs = format_dir.glob("*")
            for task_rng in task_rngs:
                for config in task_rng.glob("*"):
                    for episode in config.glob("*.mp4"):
                        if success_only and "success" not in episode.name:
                            continue
                        data_file = str(episode).replace(".mp4", ".json")
                        data = json.load(open(data_file, "r"))
                        lang = data["task"]
                        task_op = lang.split(" ")[0]
                        if task_op not in pickplace_ops_v2:
                            continue
                        self.tasks.add(lang)
                        episodes.append(episode)
        return episodes

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        episode_path = self.episodes[idx]
        data_file = str(episode_path).replace(".mp4", ".json")
        data = json.load(open(data_file, "r"))
        lang = data["task"]
        world_vectors = np.array([np.array(s["world_vector"]) for s in data["steps"]])
        rot_axangles = np.array([np.array(s["rot_axangle"]) for s in data["steps"]])
        gripper_open = (np.array([s["gripper"] for s in data["steps"]])[:, 0] + 1) / 2
        actions = np.concatenate(
            [world_vectors, rot_axangles, gripper_open[:, None]], axis=-1
        )

        video = imageio.mimread(str(episode_path))
        images = [np.array(frame) for frame in video]
        assert len(images) == len(gripper_open) + 1, f"The length of images and gripper_open does not match in {episode_path}"
        return {
            "lang": lang,
            "images": images,
            "episode_path": str(episode_path),
            "gripper_open": gripper_open.tolist(),
            "actions": actions.tolist(),
        }

class FrankaRealDataset(Dataset):
    def __init__(self, data_path, task=""):
        self.data_path = Path(data_path)
        self.task = task
        self.episodes = self.get_episodes_franka_real(data_path)
        self.episodes = sorted(self.episodes)

    def get_episodes_franka_real(self, data_path):
        episodes = []
        for episode in Path(data_path).glob("*.mp4"):
            data_file = str(episode).replace(".mp4", ".json").replace('front_rgb', 'trajectory')
            if not Path(data_file).exists():
                continue
            episodes.append(episode)
        return episodes

    def __len__(self):
        return len(self.episodes)
    
        

    def __getitem__(self, idx):
        episode_path = self.episodes[idx]
        data_file = str(episode_path).replace(".mp4", ".json").replace('front_rgb', 'trajectory')
        data = json.load(open(data_file, "r"))
        lang = self.task
        actions = np.array([np.array(s["robot_state"]) for s in data])
        max_gripper = 0.06776405870914459
        min_gripper = 0.019596902653574944
        gripper_open = (actions[:, -1] - min_gripper) / (max_gripper - min_gripper) > 0.65

        video = imageio.mimread(str(episode_path), memtest=False)
        images = [np.array(frame) for frame in video]
        assert len(images) == len(gripper_open) + 1, f"The length of images and gripper_open does not match in {episode_path}"
        return {
            "lang": lang,
            "images": images,
            "episode_path": str(episode_path),
            "gripper_open": gripper_open.tolist(),
            "actions": actions.tolist(),
        }

if __name__ == "__main__":
    dataset = StaticTaskDataset(
        data_path="../data/raw/bridge_data_v2",
        bridge_version="v2",
        v2_language_convert_file="__assets__/language_v2.json",
    )
    print(f"Dataset length: {len(dataset)}")
    print(dataset[0]["lang"])