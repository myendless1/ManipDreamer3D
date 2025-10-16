from PIL import Image
import numpy as np
import torch
import cv2
from diffusers import AutoencoderKLTemporalDecoder
from ultralytics import YOLO
from omegaconf import OmegaConf
from sam2.sam2_image_predictor import SAM2ImagePredictor


def predict_finger_yolo(image_np, config):
    # Load config parameters
    yolo_config = config["yolo"]
    weight_path = yolo_config["weight_path"]
    yolo_model = YOLO(weight_path)
    min_box_size = yolo_config["min_box_size"]
    max_detections = yolo_config["max_detections"]

    # Convert PIL Image to numpy array if needed
    if isinstance(image_np, Image.Image):
        image_np = np.array(image_np)

    results = yolo_model.predict(source=image_np, verbose=False)
    if len(results) == 0:
        return None

    finger_boxes_xywh = results[0].boxes.xywh.cpu().numpy()

    # Filter small boxes
    valid_boxes = [
        box
        for box in finger_boxes_xywh
        if box[2] >= min_box_size and box[3] >= min_box_size
    ]

    # If more than max_detections boxes, find closest pair
    if len(valid_boxes) > max_detections:
        distances = []
        for i in range(len(valid_boxes)):
            for j in range(i + 1, len(valid_boxes)):
                x1, y1, w1, h1 = valid_boxes[i]
                x2, y2, w2, h2 = valid_boxes[j]
                dist = np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
                distances.append((dist, i, j))
        distances.sort()
        # Keep the closest pairs
        kept_indices = set()
        for dist, i, j in distances[:max_detections]:
            kept_indices.add(i)
            kept_indices.add(j)
        finger_boxes_xywh = [valid_boxes[i] for i in sorted(kept_indices)]
    elif len(valid_boxes) >= 1:
        finger_boxes_xywh = valid_boxes[:max_detections]
    else:
        finger_boxes_xywh = None
    return finger_boxes_xywh


def predict_mask_bbox(sam2_predictor, image, bbox):
    if isinstance(image, Image.Image):
        image = np.array(image)

    # Convert bbox from [x,y,w,h] to [x1,y1,x2,y2] format
    x, y, w, h = bbox
    bbox_xyxy = np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])

    sam2_predictor.set_image(image)
    masks, _, _ = sam2_predictor.predict(
        point_coords=None,
        point_labels=None,
        box=bbox_xyxy,
        multimask_output=False,
    )
    mask = masks[0]
    return mask


@torch.no_grad()
def get_gripper_latent_vector(
    image, sam2_predictor, vae, config=None
):
    if isinstance(image, Image.Image):
        image_np = np.array(image)
    else:
        image_np = image

    finger_boxes = predict_finger_yolo(image_np, config)
    if finger_boxes is None or len(finger_boxes) == 0:
        return None

    masks = []
    for box in finger_boxes:
        mask = predict_mask_bbox(sam2_predictor, image_np, box)
        masks.append(mask)

    if not masks:
        return None

    # Combine masks into a single tensor
    combined_mask = np.max(masks, axis=0)
    cv2.imwrite(f"manipdreamer3d/robot/gripper_mask.png", combined_mask * 255)

    # Prepare image for VAE
    image_tensor = torch.from_numpy(image_np).float() / 255.0
    if len(image_tensor.shape) == 3:
        image_tensor = image_tensor.permute(2, 0, 1)  # HWC to CHW
    image_tensor = image_tensor.unsqueeze(0)  # Add batch dimension

    # Move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_tensor = image_tensor.to(device)
    vae = vae.to(device)

    # Encode image
    image_latent = vae.encode(image_tensor).latent_dist.mode()

    # Process mask
    latent_h, latent_w = image_latent.shape[-2:]
    latent_mask = torch.from_numpy(
        cv2.resize(combined_mask.astype(np.float32), (latent_w, latent_h)) > 0.5
    )
    latent_mask = latent_mask.to(device)

    # Extract and pool latent vectors
    latent_vectors = image_latent[:, :, latent_mask]
    pooled_latent_vector = latent_vectors.mean(dim=2).squeeze(0)

    np.save(
        f"manipdreamer3d/robot/gripper_latent.npy", pooled_latent_vector.cpu().detach().numpy()
    )
    return pooled_latent_vector


if __name__ == "__main__":
    
    config = OmegaConf.load("manipdreamer3d/config/model_config.yaml")
    # Load images
    gripper_open_image = Image.open("manipdreamer3d/robot/gripper.png").convert("RGB")

    # Load models
    vae = AutoencoderKLTemporalDecoder.from_pretrained(
        "stabilityai/stable-video-diffusion-img2vid",
        subfolder="vae",
        revision=None,
        variant="fp16",
    )

    sam_model_name = config["sam2"]["model_name"]
    sam2_predictor = SAM2ImagePredictor.from_pretrained(sam_model_name)

    # Process images
    with torch.autocast(device_type="cuda", dtype=torch.float32):
        gripper_open_latent = get_gripper_latent_vector(
            gripper_open_image, sam2_predictor, vae, config
        )

    print(
        "Open gripper latent shape:",
        gripper_open_latent.shape if gripper_open_latent is not None else None,
    )