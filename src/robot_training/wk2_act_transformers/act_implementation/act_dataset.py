import torch
from torch.utils.data import Dataset
import numpy as np

class ACTDataset(Dataset):
    def __init__(self, data_path, chunk_size=20):
        super().__init__()
        self.chunk_size = chunk_size
        
        # Load data
        # data is a dict inside a 0-d array if saved with np.save(..., allow_pickle=True)
        # We need to extract the dict.
        loaded = np.load(data_path, allow_pickle=True)
        # If it was saved as a dict directly, np.load might return a singleton array containing the dict
        if isinstance(loaded, np.ndarray) and loaded.shape == ():
            data = loaded.item()
        else:
            data = loaded
            
        self.obs = torch.from_numpy(data["obs"]).float()
        self.axs = torch.from_numpy(data["act"]).float()
        self.episode_ends = data["episode_ends"]
        
        # Normalize Data
        self.obs_mean = self.obs.mean(dim=0)
        self.obs_std = self.obs.std(dim=0) + 1e-6
        
        self.act_mean = self.axs.mean(dim=0)
        self.act_std = self.axs.std(dim=0) + 1e-6
        
        self.obs = (self.obs - self.obs_mean) / self.obs_std
        self.axs = (self.axs - self.act_mean) / self.act_std
        
        # Pre-compute episode ranges for fast access
        self.episode_ranges = []
        prev_end = 0
        for end in self.episode_ends:
            self.episode_ranges.append((prev_end, end))
            prev_end = end
            
        print(f"Dataset loaded: {len(self.obs)} steps, {len(self.episode_ends)} episodes.")
        print(f"Chunk Size: {chunk_size}")
        
    def __len__(self):
        return len(self.obs)
        
    def __getitem__(self, idx):
        # 1. Identify which episode this idx belongs to
        # Simple search (could be binary search but num_episodes is small)
        episode_idx = -1
        start_idx = 0
        end_idx = 0
        
        # Optimization: We know episodes are sequential.
        # But random access `idx` makes it hard.
        # Given uniform 200 steps, we could divmod.
        # But let's be general.
        # np.searchsorted can find the insertion point in episode_ends.
        
        episode_idx = np.searchsorted(self.episode_ends, idx, side='right')
        # If idx is exactly an end (e.g. 200), searchsorted returns next.
        # But indices are 0-based.
        # End 200 means indices 0..199.
        # if idx = 199, 'right' in [200, 400] -> index 0 (value 200). Correct.
        # if idx = 200, 'right' -> index 1. Correct.
        
        if episode_idx == 0:
            start_pos = 0
            end_pos = self.episode_ends[0]
        else:
            start_pos = self.episode_ends[episode_idx-1]
            end_pos = self.episode_ends[episode_idx]
            
        # 2. Get Obs (Current state)
        qpos = self.obs[idx]
        
        # 3. Get Action Sequence (Future k steps)
        # We want acts[idx : idx + k]
        # But we must stop at end_pos
        remainder = end_pos - idx
        take_len = min(self.chunk_size, remainder)
        
        raw_actions = self.axs[idx : idx + take_len]
        
        # 4. Padding
        if take_len < self.chunk_size:
            pad_len = self.chunk_size - take_len
            # Replicate the last action
            last_action = raw_actions[-1].unsqueeze(0)
            padding = last_action.repeat(pad_len, 1)
            actions = torch.cat([raw_actions, padding], dim=0)
            # Create a mask if we wanted to be fancy (is_pad), but simple ACT doesn't strictly require it for L1 loss usually,
            # or we set loss weight to 0 for padded regions?
            # Standard ACT uses is_pad.
            # But here let's validly assume the last action holds (RHC assumption) 
            # so we train the model to output "stay/hold" at the end.
            is_pad = torch.zeros(self.chunk_size, dtype=torch.bool)
            is_pad[take_len:] = True
        else:
            actions = raw_actions
            is_pad = torch.zeros(self.chunk_size, dtype=torch.bool)
            
        return qpos, actions, is_pad

    def get_stats(self):
        return {
            "obs_mean": self.obs_mean, "obs_std": self.obs_std,
            "act_mean": self.act_mean, "act_std": self.act_std
        }
