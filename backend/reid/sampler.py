"""
P×K Sampler for Person Re-ID Training

This module implements a P×K sampler for person re-identification training.
Each batch contains P identities, each with K images.
"""

import torch
import copy
from torch.utils.data import Sampler
from typing import List, Iterator
import numpy as np
from collections import defaultdict


class RandomIdentitySampler(Sampler):
    """
    Randomly samples P identities and K images per identity for each batch.
    
    This sampler ensures that each batch contains P different identities,
    each with K images, which is important for triplet loss computation.
    """
    
    def __init__(
        self,
        data_source,
        batch_size: int,
        num_instances: int = 4
    ):
        """
        Initialize the P×K sampler.
        
        Args:
            data_source: Dataset instance with labels.
            batch_size: Total batch size (should be P × K).
            num_instances: Number of images per identity (K).
        """
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_pids_per_batch = batch_size // num_instances
        
        # Group indices by identity
        self.index_dic = defaultdict(list)
        for index, (_, pid) in enumerate(data_source):
            self.index_dic[pid].append(index)
        
        self.pids = list(self.index_dic.keys())
        
        # Verify we have enough identities
        if len(self.pids) < self.num_pids_per_batch:
            raise ValueError(
                f"Dataset has only {len(self.pids)} identities, "
                f"but need at least {self.num_pids_per_batch} for P×K sampling."
            )
        
        # Estimate number of batches
        self.length = 0
        for pid in self.pids:
            idxs = self.index_dic[pid]
            num = len(idxs)
            if num < num_instances:
                num = num_instances
            self.length += num - num % num_instances
        
        self.length = self.length // self.num_instances
    
    def __iter__(self) -> Iterator[List[int]]:
        """
        Generate batch indices.
        
        Yields:
            List of indices for a batch.
        """
        batch_idxs_dict = defaultdict(list)
        
        for pid in self.pids:
            idxs = self.index_dic[pid]
            if len(idxs) < self.num_instances:
                idxs = np.random.choice(idxs, size=self.num_instances, replace=True).tolist()
            else:
                idxs = np.random.permutation(idxs).tolist()
            
            batch_idxs = []
            for idx in idxs:
                batch_idxs.append(idx)
                if len(batch_idxs) == self.num_instances:
                    batch_idxs_dict[pid].append(batch_idxs)
                    batch_idxs = []
            
            if len(batch_idxs) > 0:
                batch_idxs_dict[pid].append(batch_idxs)
        
        avai_pids = copy.deepcopy(self.pids)
        final_idxs = []
        
        while len(avai_pids) >= self.num_pids_per_batch:
            selected_pids = np.random.choice(avai_pids, self.num_pids_per_batch, replace=False).tolist()
            
            for pid in selected_pids:
                batch_idxs = batch_idxs_dict[pid].pop(0)
                final_idxs.extend(batch_idxs)
                
                if len(batch_idxs_dict[pid]) == 0:
                    avai_pids.remove(pid)
        
        # Chunk final_idxs into batches
        batch_indices = []
        for i in range(0, len(final_idxs), self.batch_size):
            batch_indices.append(final_idxs[i:i + self.batch_size])
        
        return iter(batch_indices)
    
    def __len__(self) -> int:
        """Return the number of batches."""
        return self.length
