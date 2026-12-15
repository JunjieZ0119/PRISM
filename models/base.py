"""User and item dimensions and the two fixed input feature matrices."""

from pathlib import Path

import numpy as np
import torch
from torch import nn


class GeneralRecommender(nn.Module):
    """Shared model inputs, adapted from MMRec."""

    def __init__(self, config, dataloader):
        super().__init__()
        self.n_users = dataloader.dataset.get_user_num()
        self.n_items = dataloader.dataset.get_item_num()
        self.batch_size = config["train_batch_size"]
        self.device = config["device"]
        directory = Path(config["data_path"]) / config["dataset"]
        self.v_feat = self._features(directory / config["vision_feature_file"])
        self.t_feat = self._features(directory / config["text_feature_file"])

    def _features(self, path):
        array = np.load(path, allow_pickle=False)
        return torch.from_numpy(array).float().to(self.device)
