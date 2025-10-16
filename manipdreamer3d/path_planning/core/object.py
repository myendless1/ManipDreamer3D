import cv2
import torch
import os
import numpy as np
from PIL import Image
from openai import OpenAI
from sklearn.cluster import KMeans
from manipdreamer3d.path_planning.core.model_pool import ModelPool


class ObjectDetector:
    def __init__(
        self, config,
        model_pool: ModelPool,
    ):
        self.config = config
        self.model_pool = model_pool
        self.client = OpenAI(
            api_key=os.environ.get("api_key", None),
            base_url="https://api.deepseek.com",
        )
        instruction2object_cache_file = config['grounding']['object']['instr2name_cache']
        self.instruction2object_cache = {}
        if os.path.exists(instruction2object_cache_file):
            import json
            with open(instruction2object_cache_file, "r") as f:
                self.instruction2object_cache = json.load(f)
            print(f"Loaded {len(self.instruction2object_cache)} entries from {instruction2object_cache_file}")
        self.instruction2object_cache_file = instruction2object_cache_file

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

    def response_deepseek(self, instruction):
        response = self.client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "You are a helpful assistant"},
                {"role": "user", "content": instruction},
            ],
            stream=False,
        )

        response = response.choices[0].message.content
        return response

    def response_qwen_v2_5_local(self, instruction):
        messages = [
            {
                "role": "system",
                "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
            },
            {"role": "user", "content": instruction},
        ]
        text = self.model_pool.qwen_v2_5_tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        model_inputs = self.model_pool.qwen_v2_5_tokenizer(
            [text], return_tensors="pt"
        ).to(self.model_pool.qwen_v2_5.device)

        generated_ids = self.model_pool.qwen_v2_5.generate(
            **model_inputs,
            max_new_tokens=64,
        )
        generated_ids = [
            output_ids[len(input_ids) :]
            for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        response = self.model_pool.qwen_v2_5_tokenizer.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0]

        return response.strip()

    def parse_object_name(self, instruction):
        prompt = f"""
        Find the manipulated object in instruction and return it in the format <object> object_name </object>, no article.
        Q: In a manipulation instruction: "fold the yellow cloth" , what's the manipulated object?
        A: The manipulated object in above instruction is <object> yellow cloth </object> as it is to be folded.
        Q: In a manipulation instruction: "{instruction}", what's the manipulated object?
        A:
        """
        if instruction in self.instruction2object_cache:
            return self.instruction2object_cache[instruction]
        try:
            response = self.response_qwen_v2_5_local(prompt)
            if "<object>" not in response or "</object>" not in response:
                response = self.response_deepseek(prompt)
        except Exception as e:
            response = self.response_deepseek(prompt)
        import re

        pattern = re.compile(r"<object>\s*(.*?)\s*</object>")
        match = pattern.search(response)
        if match:
            object_name = match.group(1).strip()
            self.instruction2object_cache[instruction] = object_name
            with open(self.instruction2object_cache_file, "w") as f:
                import json

                json.dump(self.instruction2object_cache, f, indent=4)
            return object_name
        else:
            return None

    def parse_target_name(self, instruction):
        prompt = f"""
        Find the target object in instruction and return it in the format <object> object_name </object>, no article.
        Q: In a manipulation instruction: "put the eggplant in basket" , what's the target object?
        A: The target object in above instruction is <object> basket </object> as it is the destination of eggplant.
        Q: In a manipulation instruction: "{instruction}", what's the target object?
        A:
        """
        if instruction in self.instruction2object_cache:
            return self.instruction2object_cache[instruction]
        try:
            response = self.response_qwen_v2_5_local(prompt)
            if "<object>" not in response or "</object>" not in response:
                response = self.response_deepseek(prompt)
        except Exception as e:
            response = self.response_deepseek(prompt)
        import re

        pattern = re.compile(r"<object>\s*(.*?)\s*</object>")
        match = pattern.search(response)
        if match:
            object_name = match.group(1).strip()
            self.instruction2object_cache[instruction] = object_name
            with open(self.instruction2object_cache_file, "w") as f:
                import json

                json.dump(self.instruction2object_cache, f, indent=4)
            return object_name
        else:
            return None

    def confirm_object_qwen(self, image_np, object_name):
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
                {"text": f"Is there a {object_name} in the image?[yes/no]. "},
            ]
        )
        response, history = self.qwen_vl.chat(
            self.qwen_vl_tokenizer, query=query, history=None
        )
        print(response)
        return "yes" in response.strip().lower()

    @torch.cuda.amp.autocast(dtype=torch.bfloat16)
    def detect_object_qwen(self, image_np, object_name="green mug.", near_point=None):
        object_name = "the stuff" if object_name is None else object_name.strip()
        # 构造输入
        H, W = image_np.shape[:2]
        # save image_np to a temporary file
        from tempfile import NamedTemporaryFile

        with NamedTemporaryFile(suffix=".png", delete=False) as f:
            image_path = f.name
            Image.fromarray(image_np).save(image_path)
        if near_point is not None:
            near_point = (
                (near_point / np.array([W, H]) * np.array([1000, 1000]))
                .astype(int)
                .tolist()
            )
            near_str = f"near point ({near_point[0]}, {near_point[1]})"
        else:
            near_str = ""
        query = self.qwen_vl_tokenizer.from_list_format(
            [
                {"image": image_path},
                {"text": f"give the bbox of {object_name} {near_str} in the image."},
            ]
        )
        response, history = self.qwen_vl.chat(
            self.qwen_vl_tokenizer, query=query, history=None, max_new_tokens=64
        )
        # 解析response，提取物体和bbox
        import re

        pattern = re.compile(
            r"<ref>\s*(.*?)\s*</ref><box>\((\d+),(\d+)\),\((\d+),(\d+)\)</box>"
        )
        results = []
        for match in pattern.finditer(response):
            name = match.group(1).strip()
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
            results.append({"name": name, "bbox": bbox})
        return results[0]["bbox"] if results else None

    def meta_detect_object_qwen(
        self, image_np, object_name="green mug.", near_point=None, half_percentage=0.15
    ):
        """ "
        Detects an object in the image using Qwen-VL-Chat model and returns the bounding box.
        This is to relieve the issue of Qwen-VL-Chat model detecting the object and its container together.
        """

        # crop the image first, get a 40% x 40% crop around the near_point
        original_near_point = (
            near_point.astype(int).tolist() if near_point is not None else None
        )
        assert near_point is not None, "near_point must be provided for meta detection"
        H, W = image_np.shape[:2]
        # original base
        # give a 20% x 20% crop around the near_point, may be too small for
        # some large objects but meta_get_object_mask should handle it (by
        # sampling points and no box)
        half_percentage = half_percentage
        x1 = max(0, int(near_point[0] - W * half_percentage))
        y1 = max(0, int(near_point[1] - H * half_percentage))
        x2 = min(W, int(near_point[0] + W * half_percentage))
        y2 = min(H, int(near_point[1] + H * half_percentage))

        # meta detection 1
        cropped_image1 = image_np[y1:y2, x1:x2]
        meta1_bbox = self.detect_object_qwen(
            cropped_image1, object_name, near_point - np.array([x1, y1])
        )
        if meta1_bbox is None:
            return None
        meta1_x1, meta1_y1, meta1_x2, meta1_y2 = meta1_bbox
        area = (meta1_x2 - meta1_x1) * (meta1_y2 - meta1_y1)
        if area < 1000:
            return None
        # update base
        x1 = x1 + meta1_x1
        y1 = y1 + meta1_y1

        # meta detection 2
        cropped_image2 = cropped_image1[meta1_y1:meta1_y2, meta1_x1:meta1_x2]
        meta2_bbox = self.detect_object_qwen(
            cropped_image2, object_name, near_point=None
        )
        if meta2_bbox is None:
            return None
        meta2_x1, meta2_y1, meta2_x2, meta2_y2 = meta2_bbox
        area = (meta2_x2 - meta2_x1) * (meta2_y2 - meta2_y1)
        if area < 800:
            return None
        # this order cannot be changed, otherwise the bbox will be wrong (x1
        # and y1 are changed)
        x2 = x1 + meta2_x2
        y2 = y1 + meta2_y2
        x1 = x1 + meta2_x1
        y1 = y1 + meta2_y1
        detected_bbox = [x1, y1, x2, y2]

        return detected_bbox

    def combined_detect_object_qwen(
        self, image_np, object_name="green mug.", near_point=None, half_percentage=0.15
    ):
        """
        First use meta_detect_object_qwen to get a more precise bbox, if failed, use detect_object_qwen.
        """
        # 1. use meta_detect_object_qwen
        bbox1 = self.meta_detect_object_qwen(
            image_np, object_name, near_point, half_percentage
        )
        # 2. detect directly
        bbox2 = self.detect_object_qwen(image_np, object_name, near_point)
        # 3. choose the bbox with the smallest area that contains the
        # near_point
        candidate_bboxes = [bbox for bbox in [bbox1, bbox2] if bbox is not None]
        if len(candidate_bboxes) == 0:
            return None
        if near_point is not None:
            candidate_bboxes = [
                bbox
                for bbox in candidate_bboxes
                if bbox[0] <= near_point[0] <= bbox[2]
                and bbox[1] <= near_point[1] <= bbox[3]
            ]
            if len(candidate_bboxes) > 0:
                dist_to_near = [
                    np.linalg.norm(
                        np.array([(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]) - near_point
                    )
                    for bbox in candidate_bboxes
                ]
                nearest_bbox = candidate_bboxes[np.argmin(dist_to_near)]
                return nearest_bbox
            else:
                return None
        else:
            areas = [(bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) for bbox in candidate_bboxes]
            best_bbox = candidate_bboxes[np.argmin(areas)] # smaller box are more specific
            return best_bbox

    def get_object_mask(self, image_np, points, bbox=None):
        self.sam2_predictor.set_image(image_np)
        points = points.reshape(-1, 2).copy() if points is not None else None
        point_labels = (
            np.ones((points.shape[0],), dtype=np.int32) if points is not None else None
        )
        bbox = np.array(bbox) if bbox is not None else None
        masks, _, _ = self.sam2_predictor.predict(
            point_coords=points,
            point_labels=point_labels,
            box=bbox,
            multimask_output=False,
        )
        mask = masks[0]
        return mask

    def meta_get_object_mask(self, image_np, points=None, bbox=None):
        assert (
            points is not None or bbox is not None
        ), "Either points or bbox must be provided"
        mask = self.get_object_mask(image_np, points, bbox)
        if mask.sum() < 10:
            return None
        # sample 10 positive points coordinates in this mask
        positive_points = np.column_stack(np.where(mask)).astype(np.float32)
        positive_points = positive_points[
            np.random.choice(positive_points.shape[0], 10, replace=False)
        ][:, ::-1]
        all_positive_points = (
            np.concatenate([points, positive_points], axis=0)
            if points is not None
            else positive_points
        )

        final_mask = self.get_object_mask(image_np, all_positive_points, None)

        all_area = image_np.shape[0] * image_np.shape[1]
        if final_mask.sum() > all_area * 0.2:  # too large, may include background
            return mask.astype(bool)
        return final_mask.astype(bool)

    def tracker_object(
        self, object_mask: np.ndarray, image_inps: list, num_query_points: int = 16
    ):
        """
        Track object motion using cotracker, given an object mask and image sequence.
        Args:
            object_mask: binary mask (H, W) for the first frame
            image_inps: list of images (numpy arrays, shape HxWx3)
            num_query_points: number of query points to sample in mask
        Returns:
            List of object center positions (one per frame)
        """
        # 1. Sample query points from mask
        mask_points = np.column_stack(np.where(object_mask > 0))  # (N, 2), (y, x)
        if len(mask_points) < num_query_points:
            sampled_points = mask_points
        else:
            idx = np.random.choice(len(mask_points), num_query_points, replace=False)
            sampled_points = mask_points[idx]
        # Convert to (frame_idx, x, y) for cotracker (frame 0)
        queries = [[0, float(x), float(y)] for y, x in sampled_points]
        queries = torch.tensor(queries, device="cuda").float().unsqueeze(0)  # (1, N, 3)

        # 2. Prepare video tensor for cotracker
        video = torch.stack([torch.tensor(img).permute(2, 0, 1) for img in image_inps])
        video = video[None].float().to("cuda")  # (1, T, 3, H, W)

        # 3. Run cotracker
        with torch.no_grad():
            pred_tracks, pred_visibility = self.cotracker(
                video, queries=queries
            )  # (1, T, N, 2), (1, T, N, 1)
        pred_tracks = pred_tracks[0].cpu().numpy()  # (T, N, 2)

        # 4. For each frame,聚类去除离群点，取均值
        centers = []
        for t in range(pred_tracks.shape[0]):
            points = pred_tracks[t]  # (N, 2)
            # KMeans聚成1类
            if len(points) > 1:
                kmeans = KMeans(n_clusters=1, random_state=42).fit(points)
                center = kmeans.cluster_centers_[0]
                # 计算每个点到中心的距离
                dists = np.linalg.norm(points - center, axis=1)
                # 取距离最小的25%点
                keep_num = max(1, int(len(points) * 0.25))
                keep_idx = np.argsort(dists)[:keep_num]
                filtered_points = points[keep_idx]
                mean_center = filtered_points.mean(axis=0)
            else:
                mean_center = points[0]
            centers.append(mean_center)
        return centers

    def extract_object_mask(self, image_np, object_name=None, object_point=None):
        """
        Extract object mask from image using either object name or point location.

        Args:
            image_np: numpy array of the image (H, W, 3)
            object_name: string describing the object (optional)
            object_point: numpy array of shape (2,) with (x,y) coordinates (optional)

        Returns:
            numpy array (H,W) boolean mask of the object
        """
        # Validate inputs - at least one of object_name or object_point must be
        # provided
        if object_name is None and object_point is None:
            raise ValueError("Either object_name or object_point must be provided")

        points = None if object_point is None else np.array(object_point).reshape(-1)

        if points is not None:
            bbox = self.meta_detect_object_qwen(
                image_np, object_name, near_point=points
            )
        else:  # due to lack of point, we are unable to crop the image, so the default method is applied.
            bbox = self.detect_object_qwen(image_np, object_name, near_point=points)

        # Get the object mask using SAM
        mask = self.meta_get_object_mask(
            image_np,
            points=points.reshape(1, 2) if points is not None else None,
            bbox=bbox,
        )

        return mask

    def rule_driven_detect_object(self, images):
        """
        Rule-driven object detection using color + tracking.

        Steps:
        - Convert rgb_candidates to HSV using the first frame
        - Build an HSV inRange mask per color using hsv_tolerance from config
        - Extract contours on each color mask and treat each contour as a candidate object
        - Track each candidate across frames using self.tracker_object
        - Compute movement for each candidate and pick the one whose movement
          exceeds a threshold (considered manipulated)

        Returns:
            boolean mask (H, W) of the selected object or None if none found
        """
        if not images or len(images) == 0:
            return None

        # Ensure images are numpy arrays in RGB format
        first = images[0]
        H, W = first.shape[:2]

        # Load candidates and tolerances from config
        cfg_obj = self.config.get("object_detection", {}) if hasattr(self, "config") else {}
        rgb_candidates = cfg_obj.get("rgb_candidates", [])
        hsv_tolerance = cfg_obj.get("hsv_tolerance", [])

        # convert image to HSV (input images are RGB in this codebase)
        image_hsv = cv2.cvtColor(first, cv2.COLOR_RGB2HSV)

        candidate_masks = []  # list of binary masks (H, W)

        for idx, rgb in enumerate(rgb_candidates):
            try:
                base_rgb = np.array(rgb, dtype=np.uint8).reshape(1, 1, 3)
            except Exception:
                continue
            base_hsv = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2HSV)[0, 0]

            # per-color tolerance
            tol = np.array([10, 10, 10], dtype=np.int32)
            if idx < len(hsv_tolerance):
                try:
                    tol = np.array(hsv_tolerance[idx], dtype=np.int32)
                except Exception:
                    tol = tol

            if int(base_hsv[0] - tol[0]) < 0:
                # handle hue wrap-around
                lower1 = np.array([0, lower[1], lower[2]], dtype=np.uint8)
                upper1 = np.array([base_hsv[0] + tol[0], upper[1], upper[2]], dtype=np.uint8)
                lower2 = np.array([179 + (base_hsv[0] - tol[0]), lower[1], lower[2]], dtype=np.uint8)
                upper2 = np.array([179, upper[1], upper[2]], dtype=np.uint8)
                mask1 = cv2.inRange(image_hsv, lower1, upper1)
                mask2 = cv2.inRange(image_hsv, lower2, upper2)
                mask = cv2.bitwise_or(mask1, mask2)
            elif int(base_hsv[0] + tol[0]) > 179:
                # handle hue wrap-around
                lower1 = np.array([base_hsv[0] - tol[0], lower[1], lower[2]], dtype=np.uint8)
                upper1 = np.array([179, upper[1], upper[2]], dtype=np.uint8)
                lower2 = np.array([0, lower[1], lower[2]], dtype=np.uint8)
                upper2 = np.array([(base_hsv[0] + tol[0]) - 179, upper[1], upper[2]], dtype=np.uint8)
                mask1 = cv2.inRange(image_hsv, lower1, upper1)
                mask2 = cv2.inRange(image_hsv, lower2, upper2)
                mask = cv2.bitwise_or(mask1, mask2)
            else:
                lower = np.array([max(0, int(base_hsv[0] - tol[0])), max(0, int(base_hsv[1] - tol[1])), max(0, int(base_hsv[2] - tol[2]))], dtype=np.uint8)
                upper = np.array([min(179, int(base_hsv[0] + tol[0])), min(255, int(base_hsv[1] + tol[1])), min(255, int(base_hsv[2] + tol[2]))], dtype=np.uint8)
                mask = cv2.inRange(image_hsv, lower, upper)
                
            # dilate and erode to clean up noise
            kernel = np.ones((5, 5), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

            # find contours for connected regions
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < 50:  # ignore very small regions
                    continue
                # build a candidate mask
                candidate_mask = np.zeros((H, W), dtype=np.uint8)
                cv2.drawContours(candidate_mask, [cnt], -1, color=255, thickness=-1)
                candidate_masks.append(candidate_mask.astype(bool))

        if len(candidate_masks) == 0:
            return None, None, None

        # For each candidate, track and compute movement
        movements = []  # total displacement per candidate
        centers_per_candidate = []
        for cmask in candidate_masks:
            # tracker_object expects binary mask (nonzero values)
            try:
                centers = self.tracker_object(cmask.astype(np.uint8), images)
            except Exception:
                # If tracker fails, skip candidate
                movements.append(0.0)
                centers_per_candidate.append(None)
                continue

            centers = np.array(centers)
            if centers.shape[0] < 2:
                movements.append(0.0)
                centers_per_candidate.append(centers)
                continue

            # compute total movement as sum of frame-to-frame distances
            diffs = np.linalg.norm(np.diff(centers, axis=0), axis=1)
            total_movement = float(diffs.sum())
            movements.append(total_movement)
            centers_per_candidate.append(centers)

        # decide threshold: relative to image diagonal, but at least 20 pixels
        diag = float(np.sqrt(H * H + W * W))
        movement_threshold = max(20, 0.02 * diag)

        # pick the candidate with maximum movement above threshold
        movements = np.array(movements)
        if movements.max() < movement_threshold:
            return None, None, None

        best_idx = int(np.argmax(movements))
        object_centers = centers_per_candidate[best_idx]
        best_mask = candidate_masks[best_idx]

        # sample up to 3 positive points inside best_mask for SAM prompting
        rows, cols = np.where(best_mask)
        if len(rows) == 0:
            return best_mask.astype(bool)

        pts = np.column_stack((cols, rows))  # (x, y) order
        n_samples = min(3, len(pts))
        try:
            sel_idx = np.random.choice(len(pts), size=n_samples, replace=False)
        except Exception:
            sel_idx = np.arange(n_samples)
        sampled_pts = pts[sel_idx].astype(np.float32)

        # SAM expects points as (N, 2) in (x, y) format; use get_object_mask to refine
        sam_mask = self.get_object_mask(first, points=sampled_pts)
        
        xs, ys = np.where(sam_mask)
        bbox = [ys.min(), xs.min(), ys.max(), xs.max()]
        return bbox, sam_mask.astype(bool), object_centers