
from omegaconf import OmegaConf


def update_config(config, extra_params):
    if extra_params:
        extra_config = OmegaConf.from_dotlist(extra_params.split("&"))
        config = OmegaConf.merge(config, extra_config)
    return config