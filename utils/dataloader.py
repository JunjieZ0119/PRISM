"""Encoded interactions and training batches with uniform negative sampling."""

import math
import random
import numpy as np
import torch
from scipy import sparse


class EncodedDataset:
    uid_field = "userID"
    iid_field = "itemID"

    def __init__(self, frame, n_users, n_items):
        self.df = frame
        self.user_num, self.item_num = int(n_users), int(n_items)
        self.inter_num = len(frame)

    def copy(self, frame):
        return type(self)(frame, self.user_num, self.item_num)

    def shuffle(self):
        self.df = self.df.sample(frac=1, replace=False).reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        return self.df.iloc[index]

    def get_user_num(self):
        return self.user_num

    def get_item_num(self):
        return self.item_num


class EncodedLoader:
    def __init__(self, dataset):
        self.dataset = dataset

    def inter_matrix(self, form="coo"):
        frame = self.dataset.df
        matrix = sparse.coo_matrix(
            (np.ones(len(frame), dtype=np.float32), (frame.userID, frame.itemID)),
            shape=(self.dataset.user_num, self.dataset.item_num),
        )
        return matrix.asformat(form)


class TrainDataLoader(EncodedLoader):
    """Draw one unobserved training item per interaction, following MMRec."""

    def __init__(self, config, dataset, batch_size=2048, shuffle=True):
        super().__init__(dataset)
        self.device = config["device"]
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.original = dataset.df
        self.all_items = self.original.itemID.unique().tolist()
        self.history_items_per_u = {
            uid: set(items.values) for uid, items in self.original.groupby("userID").itemID
        }

    def pretrain_setup(self):
        if self.shuffle:
            self.dataset = self.dataset.copy(self.original)
        self.all_items.sort()
        random.shuffle(self.all_items)

    def __len__(self):
        return math.ceil(len(self.dataset) / self.batch_size)

    def __iter__(self):
        if self.shuffle:
            self.dataset.shuffle()
        for start in range(0, len(self.dataset), self.batch_size):
            batch = self.dataset[start : start + self.batch_size]
            users = batch.userID.to_numpy()
            negatives = [self._negative(uid) for uid in users]
            triples = np.stack([users, batch.itemID.to_numpy(), negatives])
            yield torch.as_tensor(triples, dtype=torch.long, device=self.device)

    def _negative(self, user):
        seen = self.history_items_per_u[user]
        item = random.sample(self.all_items, 1)[0]
        while item in seen:
            item = random.sample(self.all_items, 1)[0]
        return item
