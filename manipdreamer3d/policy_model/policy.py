from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

from torch.utils.data import Dataset, DataLoader

import pickle

from einops import rearrange
from PIL import Image

# transforms
from torchvision import transforms

import os
import json
import random
import wandb
import argparse
from pathlib import Path
from omegaconf import OmegaConf
from manipdreamer3d.utils import update_config
from manipdreamer3d.policy_model.dinov2_idm import Dino3DFlowIDM, Dino3DFlowTransformerIDM, DinoFlowGLU
from manipdreamer3d.policy_model.flow_idm import FarnebackIDM
from manipdreamer3d.policy_model.process_data import combine_steps


class MyDataset(Dataset):
    def __init__(self, train_data_path=None, max_interval=8):
        self.path = train_data_path
        self.episodes = list(Path(train_data_path).glob("*"))
        self.episodes = [p for p in self.episodes if p.is_dir()]
        self.ids = list(range(len(self.episodes)))
        random.Random(9).shuffle(self.ids)
        idx_path = f"{train_data_path}/idx.pkl"
        min_interval = 1
        max_interval = max_interval
        if not os.path.exists(idx_path):
            ids = []
            for ep_idx in tqdm(self.ids):
                train_data_path = self.episodes[ep_idx]
                if (train_data_path / "actions.json").exists():
                    action = json.load(open(str(train_data_path / "actions.json"), "r"))
                    # repeated the last frame
                    for interval in range(min_interval, max_interval + 1):
                        ids.extend([(ep_idx, start_frame, interval) for start_frame in range(0, len(action) - interval)])
            print("ids:", len(ids))
            with open(idx_path, "wb") as f:
                pickle.dump(ids, f)
        else:
            with open(idx_path, "rb") as f:
                ids = pickle.load(f)
        self.ids = ids
        random.Random(9).shuffle(self.ids)
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Resize((128, 128)),
            ]
        )
        
        mean_std_file = f"{train_data_path}/mean_std.json"
        if os.path.exists(mean_std_file):
            mean_std = json.load(open(mean_std_file, "r"))
            self.mean = np.array(mean_std["mean"])
            self.std = np.array(mean_std["std"])
        else:
            actions = []
            for _id in tqdm(self.ids):
                epi, idx, gap = _id
                actions.append(self.load_action(epi, idx, gap).tolist())
            actions = np.array(actions)
            self.mean = actions.mean(0)
            self.std = actions.std(0)
            json.dump({"mean": self.mean.tolist(), "std": self.std.tolist()}, open(mean_std_file, "w"))
        print("action mean/std:", self.mean, self.std)
    
    def load_action(self, epi, sample_idx, gap=1):
        data_path = self.episodes[epi]
        data = json.load(open(str(data_path / "actions.json"), "r"))
        action = []
        steps = data[sample_idx : sample_idx + gap]
        action = combine_steps(steps)
        gripper_open = [(action['gripper'][0] + 1) / 2]  # 0/1
        return np.array(action['world_vector'] + action['rot_axangle'] + gripper_open)  # (7,)

    def load_rgb(self, epi, sample_idx, gap=1):
        data_path = self.episodes[epi]
        images = [str(s) for s in data_path.glob("im_*.png")]
        images = sorted(
            images,
            key=lambda x: int(x.split("/")[-1].split("im_")[1].replace(".png", "")),
        )
        images = images[sample_idx : sample_idx + gap + 1: gap]
        rgb_image = [np.array(Image.open(image)) for image in images]  # [2, H, W, 3]
        rgb_image = [
            self.transform(im) for im in rgb_image
        ]
        rgb_image = torch.stack(rgb_image, 0)
        return rgb_image
        

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        try:
            epi, idx, gap = self.ids[idx]
            sample_idx = idx
            rgb_image = self.load_rgb(epi, sample_idx, gap)
            action = self.load_action(epi, sample_idx, gap)
            action = (action - self.mean) / (self.std + 1e-6)
            return rgb_image, action
        except Exception as e:
            print(idx, e)
            return self.__getitem__(np.random.randint(0, len(self.ids)))


class ResNet18Policy(nn.Module):
    def __init__(self, output_dim=8):
        super().__init__()
        self.model = models.resnet18(pretrained=False)

        self.model = nn.Sequential(*list(self.model.children()))[:7]
        self.down = nn.Conv2d(256, 256, 3, 2, 1)
        """a = torch.randn((1, 3, 128, 128))
        #print(self.model)
        print(self.model(a).shape)
        a = self.down(self.model(a))
        a = torch.flatten(a, 1)
        print(a.shape)"""

        self.gripper_base = nn.Sequential(
            nn.Linear(8, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU()
        )
        self.image_fc = nn.Linear(8192, 512)
        self.fc = nn.Sequential(
            nn.Linear(512, 1024),
            nn.LeakyReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 512),
            nn.LeakyReLU(),
            nn.Linear(512, 256),
            nn.LeakyReLU(),
            nn.Linear(256, output_dim),
        )

    def forward(self, rgb, gripper=None, instr=None):
        first = self.down(self.model(rgb[:, 0]))
        first = torch.flatten(first, 1)
        second = self.down(self.model(rgb[:, 1]))
        second = torch.flatten(second, 1)
        x = torch.cat([first, second], 1)
        x = self.image_fc(x)
        x = self.fc(x)
        return x


def cycle(dl):
    while True:
        for data in dl:
            yield data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra_params", type=str, default="")
    parser.add_argument("--DEBUG", action="store_true")
    args = parser.parse_args()
    if args.DEBUG:
        import debugpy;print("Waiting for debugger attach");debugpy.listen(("localhost", 5678));debugpy.wait_for_client()
    model_config = OmegaConf.load("manipdreamer3d/config/model_config.yaml")
    model_config = update_config(model_config, args.extra_params)
    dataset = MyDataset(train_data_path=model_config.policy.train_data_path, max_interval=8)
    dataset[0]
    print("dataset len:", len(dataset))
    if model_config.policy.model_type == "resnet":
        policy = ResNet18Policy(output_dim=7)
    elif model_config.policy.model_type == "dinov2_flow":
        policy = Dino3DFlowIDM(
            output_dim=model_config.policy.output_dim
            )
    elif model_config.policy.model_type == "dinov2_flow_transformer":
        policy = Dino3DFlowTransformerIDM(
            output_dim=model_config.policy.output_dim
        )
    elif model_config.policy.model_type == "dinov2_flow_glu":
        policy = DinoFlowGLU(
            output_dim=model_config.policy.output_dim
        )
    elif model_config.policy.model_type == "farneback":
        policy = FarnebackIDM(
            output_dim=model_config.policy.output_dim
        )
    else:
        raise NotImplementedError
    policy.cuda()
    wandb.init(project="idm", config={}, name=f"policy_{model_config.policy.model_type}")

    # split dataset into train and val
    train_size = int(0.99 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    train_dataloader = DataLoader(
        train_dataset, batch_size=model_config.policy.train_batch_size, num_workers=16, shuffle=True, drop_last=True
    )
    train_dataloader = cycle(train_dataloader)
    val_dataloader = DataLoader(val_dataset, batch_size=model_config.policy.train_batch_size, shuffle=False)
    opt = torch.optim.Adam(policy.parameters(), lr=2e-4)
    # learning rate scheduler

    save_path = f"manipdreamer3d/policy_model/checkpoints_{model_config.policy.model_type}_{model_config.policy.task_name}"
    os.makedirs(save_path, exist_ok=True)
    # load model
    start_step = 0
    ckpts = list(Path(save_path).glob("*.pth"))
    ckpts = [ckpt for ckpt in ckpts if "latest" not in str(ckpt)]
    if len(ckpts) > 0:
        ckpts = sorted(ckpts, key=lambda x: int(x.stem.split("_")[-1]))
        print("load model:", ckpts[-1])
        policy.load_state_dict(torch.load(ckpts[-1]))
        start_step = int(ckpts[-1].stem.split("_")[-1])
    policy.train()
    total_steps = model_config.policy.train_steps
    print("start training")
    _std, _mean = torch.from_numpy(dataset.std).float().cuda(), torch.from_numpy(dataset.mean).float().cuda()
    for step in tqdm(range(start_step, total_steps+1), total=total_steps+1, initial=start_step):
        total_loss = 0.0
        rgb_image, action = next(train_dataloader)

        # rgb: b, t, c, h, w; action: b, t, 8
        rgb_image = rgb_image.float().cuda()
        action = action.float().cuda()
        logits = policy(rgb_image)
        assert logits.shape == action.shape
        loss = (
            F.mse_loss(logits[:, :3], action[:, :3]) * 3
            + F.mse_loss(logits[:, 3:6], action[:, 3:6]) * 1.5
            + F.mse_loss(logits[:, 6], action[:, 6])
        )
        loss.backward()
        opt.step()
        opt.zero_grad()
        total_loss += loss.item()
        wandb.log(
            {
                "loss": loss,
            },
            step=step,
        )
        if step % model_config.policy.validate_steps == 0:
            total_loss = 0
            for batch in tqdm(val_dataloader, desc="validation"):
                rgb_image, action = batch
                # rgb: b, t, c, h, w; action: b, t, 8
                rgb_image = rgb_image.float().cuda()
                action = action.cuda()
                with torch.no_grad():
                    logits = policy(rgb_image).detach()
                    logits = logits * _std + _mean
                    action = action * _std + _mean
                    loss = (
                        F.mse_loss(logits[:, :3], action[:, :3]) * 3
                        + F.mse_loss(logits[:, 3:6], action[:, 3:6]) * 1.5
                        + F.mse_loss(logits[:, 6], action[:, 6])
                    )
                    total_loss += loss.item()
            print("val:", step, total_loss / len(val_dataloader))
            wandb.log(
                {
                    "val_loss": total_loss / len(val_dataloader),
                },
                step=step,
            )
        if step % 100 == 0:
            torch.save(policy.state_dict(), f"{save_path}/policy_{step}.pth")
        if step % 50 == 0:
            torch.save(policy.state_dict(), f"{save_path}/policy_latest.pth")
    wandb.finish()


if __name__ == "__main__":
    main()
