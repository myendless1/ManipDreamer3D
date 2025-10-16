import logging
from modelscope import snapshot_download
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    AutoConfig,
)
from groundingdino.util.inference import load_model
from segment_anything import sam_model_registry, SamPredictor

import torch
from vggt.models.vggt import VGGT
from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.sam2_video_predictor import SAM2VideoPredictor


class ModelPool:
    def __init__(
        self,
        model_config,
    ):
        self.yolo_weight_path = model_config['yolo']['weight_path']
        self.dino_config_path = model_config['dino']['config_path']
        self.dino_weight_path = model_config['dino']['weight_path']
        self.sam_weight_path = model_config['sam']['weight_path']
        self.qwen_vl_model_name = model_config['qwen_vl']['model_name']
        self.vggt_model_name = model_config['vggt']['model_name']
        self.sam2_model_name = model_config['sam2']['model_name']

        self._dino_model = None
        self._sam_model = None
        self._qwen_vl = None
        self._qwen_vl_tokenizer = None
        self._reconstructor = None
        self._vggt_model = None
        self._qwen_v2_5_7b = None
        self._qwen_v2_5_7b_tokenizer = None
        self._cotracker = None
        self._sam2_model = None
        self._sam2_predictor = None
        self._sam2_video_predictor = None

        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger("ModelPool")
        preload_models = model_config.get("preload_models", None)
        preload_models = [] if preload_models is None else preload_models
        self.models = {
            "YOLO": "yolo_model",
            "GroundingDINO": "dino_model",
            # "SAM Predictor": "sam_predictor",
            "Qwen-VL-Chat": "qwen_vl",
            "Reconstructor": "reconstructor",
            "VGGT": "vggt_model",
            "Qwen V2.5-7B": "qwen_v2_5",
            "Cotracker": "cotracker",
        }
        for model_name in preload_models:
            if model_name in self.models:
                getattr(self, self.models[model_name])
            else:
                self.logger.warning(
                    f"Model {model_name} not recognized. Available models: {list(self.models.keys())}"
                )

    def _load_all_models(self):
        import time
        start_time = time.time()
        self.yolo_model
        self.dino_model
        # self.sam_model
        # self.sam_predictor
        self.qwen_vl
        self.reconstructor
        self.vggt_model
        end_time = time.time()
        self.logger.info(f"All models loaded in {end_time - start_time:.2f} seconds.")

    @property
    def yolo_model(self):
        if not hasattr(self, "_yolo_model"):
            self.logger.info("Loading YOLO model...")
            from ultralytics import YOLO

            self._yolo_model = YOLO(self.yolo_weight_path)
            self.logger.info("YOLO model loaded.")
        return self._yolo_model

    @property
    def dino_model(self):
        if self._dino_model is None:
            self.logger.info("Loading GroundingDINO model...")
            self._dino_model = load_model(self.dino_config_path, self.dino_weight_path)
            self.logger.info("GroundingDINO model loaded.")
        return self._dino_model

    # @property
    # def sam_model(self):
    #     if self._sam_model is None:
    #         self.logger.info("Loading SAM model...")
    #         self._sam_model = sam_model_registry["vit_h"](
    #             checkpoint=self.sam_weight_path
    #         ).cuda()
    #         self.logger.info("SAM model loaded.")
    #     return self._sam_model

    # @property
    # def sam_predictor(self):
    #     if not hasattr(self, "_sam_predictor"):
    #         self.logger.info("Initializing SAM predictor...")
    #         self._sam_predictor = SamPredictor(self.sam_model)
    #         self.logger.info("SAM predictor initialized.")
    #     return self._sam_predictor

    @property
    def sam2_predictor(self):
        if self._sam2_predictor is None:
            self.logger.info("Initializing SAM2 image predictor...")
            self._sam2_predictor = SAM2ImagePredictor.from_pretrained(self.sam2_model_name)
            self.logger.info("SAM2 image predictor initialized.")
        return self._sam2_predictor

    @property
    def sam2_video_predictor(self):
        if self._sam2_video_predictor is None:
            self.logger.info("Initializing SAM2 video predictor...")
            self._sam2_video_predictor = SAM2VideoPredictor.from_pretrained(self.sam2_model_name)
            self.logger.info("SAM2 video predictor initialized.")
        return self._sam2_video_predictor

    @property
    def qwen_vl(self):
        if self._qwen_vl is None:
            self.logger.info("Loading Qwen-VL-Chat model...")
            model_dir = snapshot_download(self.qwen_vl_model_name)
            qwen_vl = AutoModelForCausalLM.from_pretrained(
                model_dir, device_map="auto", trust_remote_code=True
            ).eval()
            qwen_vl.generation_config = GenerationConfig.from_pretrained(
                model_dir, trust_remote_code=True
            )
            # make sure there is enough GPU memory else this step will fail
            self._qwen_vl = qwen_vl.to("cuda").to(torch.bfloat16)
            self.logger.info("Qwen-VL-Chat model loaded.")
        return self._qwen_vl

    @property
    def qwen_vl_tokenizer(self):
        if self._qwen_vl_tokenizer is None:
            self.logger.info("Loading Qwen-VL-Chat tokenizer...")
            model_dir = snapshot_download(self.qwen_vl_model_name)
            self._qwen_vl_tokenizer = AutoTokenizer.from_pretrained(
                model_dir, trust_remote_code=True
            )
            self.logger.info("Qwen-VL-Chat tokenizer loaded.")
        return self._qwen_vl_tokenizer

    @property
    def reconstructor(self):
        if self._reconstructor is None:
            self.logger.info("Loading nksr Reconstructor model...")
            import nksr

            self._reconstructor = nksr.Reconstructor(device="cuda")
            self._reconstructor.chunk_tmp_device = torch.device("cpu")
            self.logger.info("nksr Reconstructor model loaded.")
        return self._reconstructor

    @property
    def vggt_model(self):
        if self._vggt_model is None:
            self.logger.info("Loading VGGT model...")
            self._vggt_model = VGGT.from_pretrained(self.vggt_model_name).to("cuda")
            self.logger.info("VGGT model loaded.")
        return self._vggt_model

    @property
    def qwen_v2_5(self):
        if self._qwen_v2_5_7b is None:
            self.logger.info("Loading Qwen V2.5-7B model...")
            tokenizer = AutoTokenizer.from_pretrained(
                "Qwen/Qwen2.5-7B", trust_remote_code=True
            )
            model = AutoModelForCausalLM.from_pretrained(
                "Qwen/Qwen2.5-7B", trust_remote_code=True
            )
            self._qwen_v2_5_7b = model.to("cuda")
            self._qwen_v2_5_7b_tokenizer = tokenizer
            self.logger.info("Qwen V2.5-7B model loaded.")
        return self._qwen_v2_5_7b

    @property
    def qwen_v2_5_tokenizer(self):
        if self._qwen_v2_5_7b_tokenizer is None:
            self.logger.info("Loading Qwen V2.5-7B tokenizer...")
            tokenizer = AutoTokenizer.from_pretrained(
                "Qwen/Qwen2.5-7B", trust_remote_code=True
            )
            self._qwen_v2_5_7b_tokenizer = tokenizer
            self.logger.info("Qwen V2.5-7B tokenizer loaded.")
        return self._qwen_v2_5_7b_tokenizer

    @property
    def cotracker(self):
        if self._cotracker is None:
            self.logger.info("Loading Facebook Cotracker...")
            self._cotracker = torch.hub.load(
                "facebookresearch/co-tracker", "cotracker3_offline"
            ).to("cuda")
            self.logger.info("Facebook Cotracker loaded.")
        return self._cotracker
