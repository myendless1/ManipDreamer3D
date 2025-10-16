import torch
import numpy as np
import cv2
from PIL import Image
from typing import List, Tuple
import groundingdino.datasets.transforms as T
from groundingdino.util.inference import load_model, predict as predict_dino, load_image
from pathlib import Path
from typing import List, Dict, Any
from sklearn.cluster import KMeans
from collections import Counter
from manipdreamer3d.path_planning.core.model_pool import ModelPool
from manipdreamer3d.path_planning.utils.geometry import centers_kmeans


def gdino_load_image(image_source: str) -> Tuple[np.array, torch.Tensor]:
    transform = T.Compose(
        [
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    image = image_source
    image_source = Image.fromarray(image_source).convert("RGB")
    image_transformed, _ = transform(image_source, None)
    return image, image_transformed


class GripperDetector:
    def __init__(self, config, model_pool: ModelPool):
        self.config = config
        self.model_pool = model_pool

    @property
    def gripper_model(self):
        return self.model_pool.yolo_model

    @property
    def dino_model(self):
        return self.model_pool.dino_model

    @property
    def sam_model(self):
        return self.model_pool.sam_model

    @property
    def sam2_predictor(self):
        return self.model_pool.sam2_predictor

    @property
    def qwen_vl(self):
        return self.model_pool.qwen_vl

    @property
    def qwen_vl_tokenizer(self):
        return self.model_pool.qwen_vl_tokenizer

    @property
    def cotracker(self):
        return self.model_pool.cotracker

    def detect_robot_arm_gdino(
        self,
        image_np,
        box_threshold=0.35,
        text_threshold=0.25,
        caption="a black robot gripper.",
    ):
        image_source, image_dino = gdino_load_image(
            image_np
        )  # image_dino: [3, 800, 1066] normalized

        # Detect gripper with DINO
        dino_boxes, logits, phrases = predict_dino(
            model=self.dino_model,
            image=image_dino,
            caption=caption,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
        )
        return dino_boxes[0] if len(dino_boxes) > 0 else None

    @torch.cuda.amp.autocast(dtype=torch.bfloat16)
    def detect_robot_arm_qwen(self, image_np, caption="a black robot gripper."):
        # 构造输入
        H, W = image_np.shape[:2]
        # save image_np to a temporary file
        from tempfile import NamedTemporaryFile

        with NamedTemporaryFile(suffix=".png", delete=False) as f:
            image_path = f.name
            Image.fromarray(image_np).save(image_path)
        query = self.qwen_vl_tokenizer.from_list_format(
            [
                {"image": image_path},
                {"text": f"give the bbox of {caption}"},
            ]
        )
        response, history = self.qwen_vl.chat(
            self.qwen_vl_tokenizer, query=query, history=None
        )
        # 解析response，提取物体和bbox
        import re

        pattern = re.compile(
            r"<ref>\s*(.*?)\s*</ref><box>\((\d+),(\d+)\),\((\d+),(\d+)\)</box>"
        )
        results = []
        for match in pattern.finditer(response):
            caption = match.group(1).strip()
            bbox = [
                int(match.group(2)),
                int(match.group(3)),
                int(match.group(4)),
                int(match.group(5)),
            ]
            x1, y1, x2, y2 = bbox
            # scale bbox to original image size
            bbox = [
                int(x1 * W / 1000),
                int(y1 * H / 1000),
                int(x2 * W / 1000),
                int(y2 * H / 1000),
            ]
            results.append({"name": caption, "bbox": bbox})
        return np.array(results[0]["bbox"]) if results else None

    def predict_finger_yolo(self, image_np):
        finger_boxes_xywh = (
            self.gripper_model.predict(source=image_np, verbose=False)[0]
            .boxes.xywh.cpu()
            .numpy()
        )
        # Filter small boxes
        valid_boxes = [
            box for box in finger_boxes_xywh if box[2] >= 15 and box[3] >= 15
        ]

        # If more than 2 boxes, find closest pair
        if len(valid_boxes) > 2:
            distances = []
            for i in range(len(valid_boxes)):
                for j in range(i + 1, len(valid_boxes)):
                    x1, y1, w1, h1 = valid_boxes[i]
                    x2, y2, w2, h2 = valid_boxes[j]
                    dist = np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
                    distances.append((dist, i, j))
            distances.sort()
            i, j = distances[0][1], distances[0][2]
            finger_boxes_xywh = [valid_boxes[i], valid_boxes[j]]
        elif len(valid_boxes) == 1 or len(valid_boxes) == 2:
            finger_boxes_xywh = valid_boxes
        else:
            finger_boxes_xywh = None
        return finger_boxes_xywh

    def detect_gripper_mask(self, image_inp: np.ndarray, gripper_info: dict):
        def validate_black_object_box(img, bbox, min_black_ratio=0.25):
            """
            验证一个边界框是否很可能框到了显著黑色物体
            Args:
                img: 原始彩色图像 (BGR格式)
                bbox: 边界框 (x, y, w, h)
                min_black_ratio: 所需的最小黑色像素比例
            Returns:
                valid: 是否是有效黑色物体框 (True/False)
                black_ratio: 计算得到的黑色像素比例
                ... 其他信息如轮廓等也可以返回
            """
            x, y, w, h = np.array(bbox).astype(int)
            # 1. 提取ROI
            roi = img[
                (y - h // 2) : (y + h // 2), (x - w // 2) : (x + w // 2), :
            ].copy()

            # 2. 转HSV
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            # 3. 定义黑色阈值 (根据场景调整！)
            v_thresh = 50
            # 4. 创建黑色像素掩码
            mask_black = cv2.inRange(hsv, (0, 0, 0), (180, 255, v_thresh))

            # 5. 计算黑色像素比例
            total_pixels = w * h
            num_black_pixels = cv2.countNonZero(mask_black)
            black_ratio = num_black_pixels / total_pixels

            # 6. 核心判断：黑色比例是否足够高？
            valid = black_ratio >= min_black_ratio

            mask_black_image = np.zeros(img.shape[:2]).astype(np.uint8)
            mask_black_image[
                (y - h // 2) : (y + h // 2), (x - w // 2) : (x + w // 2)
            ] = mask_black
            # erode mask to remove small artifacts
            # mask_black_image = cv2.erode(mask_black_image, np.ones((5, 5), np.uint8), iterations=1).astype(bool)

            return valid, mask_black_image.astype(bool)

        H, W = image_inp.shape[:2]
        finger_centers = gripper_info["finger_centers"]
        positive_point_labels = np.ones(len(finger_centers), dtype=int)
        qwen_box = self.detect_robot_arm_qwen(
            image_inp, caption=self.config.gripper_detection.caption
        )
        # gdino_box = self.detect_robot_arm_gdino(image_inp, caption="a black robot gripper.")
        self.sam2_predictor.set_image(image_inp)
        if qwen_box is not None:
            x1, y1, x2, y2 = qwen_box
            sam_bbox = np.array([x1, y1, x2, y2])
            masks, _, _ = self.sam2_predictor.predict(
                point_coords=finger_centers,
                point_labels=positive_point_labels,
                box=sam_bbox,
                multimask_output=False,
            )
            masks = masks.astype(bool)
            qwen_mask = masks[0]
        masks, _, _ = self.sam2_predictor.predict(
            point_coords=finger_centers,
            point_labels=positive_point_labels,
            box=None,
            multimask_output=False,
        )
        masks = masks.astype(bool)
        finger_center_mask = masks[0]
        finger_center_mask_xys = np.argwhere(finger_center_mask > 0)
        min_x, max_x, min_y, max_y = (
            finger_center_mask_xys[:, 1].min(),
            finger_center_mask_xys[:, 1].max(),
            finger_center_mask_xys[:, 0].min(),
            finger_center_mask_xys[:, 0].max(),
        )
        finger_center_bbox = [
            (min_x + max_x) / 2,
            (min_y + max_y) / 2,
            max_x - min_x,
            max_y - min_y,
        ]

        gripper_mask = np.zeros((H, W), dtype=bool)
        if qwen_box is not None:
            qwen_mask = cv2.erode(
                qwen_mask.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1
            ).astype(bool)
            finger_centers = np.clip(
                finger_centers, np.array([0, 0]), np.array([W - 1, H - 1])
            )
            if self.config.gripper_detection.check_finger_in_qwen_box:
                # prefer checking whether both finger centers lie inside the qwen bounding box, if not, the box is likely wrong
                try:
                    x1, y1, x2, y2 = map(int, qwen_box)
                    if finger_centers is not None and len(finger_centers) > 0:
                        xs = finger_centers[:, 0].astype(int)
                        ys = finger_centers[:, 1].astype(int)
                        inside = ((xs >= x1) & (xs <= x2) & (ys >= y1) & (ys <= y2)).all()
                        if inside:
                            gripper_mask |= qwen_mask
                except Exception:
                    # fallback to previous behavior if anything goes wrong
                    gripper_mask |= qwen_mask
            else:
                gripper_mask |= qwen_mask

        if self.config.gripper_detection.check_black_ratio:
            valid, black_mask = validate_black_object_box(
                image_inp, finger_center_bbox, min_black_ratio=0.5
            )
        else:
            valid = True
        if valid:
            gripper_mask |= finger_center_mask

        return gripper_mask.astype(bool) if gripper_mask.sum() > 0 else None

    def kmeans_top2_clusters(self, points, n_clusters=4, random_state=42):
        """
        Use sklearn's K-means clustering to return centers of two clusters with most points

        Args:
            points: numpy array of shape (n, 2) representing 2D coordinates
            n_clusters: number of clusters (default 3)
            random_state: random seed (for reproducibility)

        Returns:
            (center1, center2): centers of two clusters with most points, sorted by point count
            cluster_counts: point counts for each cluster
        """
        # Apply K-means clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
        kmeans.fit(points)

        # Get cluster labels for each point
        labels = kmeans.labels_

        # Count points in each cluster
        cluster_counts = Counter(labels)

        # Get IDs of two clusters with most points
        if len(cluster_counts) < 2:
            # If only 1 cluster, return same center twice
            top2 = [0, 0]
        else:
            top2 = [item[0] for item in cluster_counts.most_common(2)]

        # Return centers (sorted by point count)
        return (
            kmeans.cluster_centers_[top2[0]],
            kmeans.cluster_centers_[top2[1]],
            cluster_counts,
        )

    def detect_gripper_centers_refined_with_cotracker(
        self, image_inps: List[np.ndarray]
    ) -> List[Dict[str, Any]]:
        """
        Detect and refine gripper centers using YOLO detection followed by CoTracker tracking and clustering

        Args:
            image_inps: List of input images as numpy arrays

        Returns:
            List of dictionaries containing refined finger and gripper centers:
            {
                "finger_centers": refined finger center coordinates,
                "gripper_centers": refined gripper center coordinates
            }
        """
        # 1. First detect finger boxes in all frames using YOLO
        yolo_finger_boxes = [
            self.predict_finger_yolo(image_np) for image_np in image_inps
        ]
        first_valid_idx = next((i for i, boxes in enumerate(yolo_finger_boxes) if boxes is not None), None)
        if first_valid_idx is None:
            return [], []
        first_valid_idx = max(first_valid_idx, 1)
        valid_indexes = [i for i in range(first_valid_idx, len(image_inps))]
        image_inps = image_inps[first_valid_idx:]
        yolo_finger_boxes = yolo_finger_boxes[first_valid_idx:]
        
        all_finger_centers = []

        # 2. Prepare queries for CoTracker (only from frames where we detected
        # fingers)
        queries = []

        for i in range(len(image_inps)):
            finger_boxes = yolo_finger_boxes[i]
            if finger_boxes is None or len(finger_boxes) != 2:
                all_finger_centers.append(None)
                continue
            # Add queries for both fingers in this frame
            finger_centers = [finger_box[:2] for finger_box in finger_boxes]
            queries.extend(
                [[i] + finger_box[:2].tolist() for finger_box in finger_boxes]
            )
            all_finger_centers.append(finger_centers)

        if not queries:
            return [], []

        # Convert to tensor for CoTracker
        queries = torch.tensor(queries, device="cuda").float().unsqueeze(0)
        if queries.shape[1] <= 4:
            return [], []

        # 3. Prepare video tensor for CoTracker
        video = torch.stack([torch.tensor(img).permute(2, 0, 1) for img in image_inps])
        video = video[None].float().to("cuda")  # B T C H W

        # 4. Run CoTracker
        with torch.no_grad():
            pred_tracks, pred_visibility = self.cotracker(
                video, queries=queries
            )  # B T N 2, B T N 1

        # 5. Process tracking results with clustering
        results = []

        for i, frame_idx in enumerate(range(len(image_inps))):
            finger_centers = all_finger_centers[i]
            if finger_centers is not None:
                center1, center2 = finger_centers
            else:
                # Get all tracked points for this frame
                frame_tracks = pred_tracks[0, frame_idx].cpu().numpy()  # N 2

                # Cluster points to find two main finger positions
                centers, clusters = centers_kmeans(frame_tracks, n_clusters=2)
                if len(centers) < 2:
                    continue
                center1, center2 = centers

            results.append(
                {
                    "finger_centers": np.array([center1, center2]),
                    "gripper_centers": np.mean([center1, center2], axis=0),
                }
            )

        return results, valid_indexes

    def detect_gripper_mask_and_finger_centers(
        self, image_np: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect gripper mask and finger centers in a single image.

        Args:
            image_np: Input image as numpy array (H,W,3)

        Returns:
            Tuple containing:
            - gripper_mask: Binary mask (H,W) where True indicates gripper pixels
            - finger_centers: Array of finger center coordinates (N,2) where N is number of fingers detected
        """
        # 1. Detect finger boxes using YOLO
        finger_boxes = self.predict_finger_yolo(image_np)

        # 2. Detect gripper box using Qwen-VL (fallback to GroundingDINO if
        # needed)
        gripper_bbox = self.detect_robot_arm_qwen(image_np)
        if gripper_bbox is None:
            gripper_bbox = self.detect_robot_arm_gdino(image_np)
            if gripper_bbox is not None:
                # Convert GroundingDINO format to x1y1x2y2
                H, W = image_np.shape[:2]
                x, y, w, h = gripper_bbox.cpu().numpy()
                gripper_bbox = np.array(
                    [
                        int((x - w / 2) * W),
                        int((y - h / 2) * H),
                        int((x + w / 2) * W),
                        int((y + h / 2) * H),
                    ]
                )

        # 3. Get finger centers from YOLO boxes
        finger_centers = (
            np.array([box[:2] for box in finger_boxes])
            if finger_boxes is not None
            else None
        )  # (N,2) array

        # 4. Prepare SAM inputs
        self.sam2_predictor.set_image(image_np)

        # Use finger centers as positive points
        point_coords = finger_centers
        point_labels = (
            np.ones(len(point_coords), dtype=int)
            if finger_centers is not None
            else None
        )

        # 5. Predict mask with SAM
        masks, _, _ = self.sam2_predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=gripper_bbox,
            multimask_output=False,
        )

        # 6. Post-process mask
        gripper_mask = masks[0]
        gripper_mask = cv2.erode(
            gripper_mask.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1
        ).astype(bool)

        return gripper_mask, finger_centers
