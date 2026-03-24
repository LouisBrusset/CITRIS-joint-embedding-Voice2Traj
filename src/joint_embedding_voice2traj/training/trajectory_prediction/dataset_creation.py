# Standard library imports
from pathlib import Path

# Third-party imports
import numpy as np
import netCDF4 as nc
import torch
from torch.utils.data import Dataset, Subset, DataLoader

class TrajectoryDataset(Dataset):
    def __init__(self, file_path: Path):
        with nc.Dataset(file_path) as ds:
            # NetCDF file has the "trajectory" variable of dim (sample, sequence, features). We need to divide 'sequence' into 'past' (10) and 'future' (4) parts.
            trajectory = ds.variables['trajectory'][:]
            self.timestamps = ds.variables['timestamps'][:]
            
            # Split the trajectory into past and future parts
            self.past_trajectory = trajectory[:, :10, :]
            self.future_trajectory = trajectory[:, 10:14, :]
        
        ## Normalization for train and valid sets (we will apply the same normalization to test set)
        # Shape: (N * 10+4, 6) = (N * 14, 6)
        all_data = np.concatenate([self.past_trajectory, self.future_trajectory], axis=1)
        _ , _, n_features = all_data.shape
        all_data = all_data.reshape(-1, n_features)
        self.mean = torch.tensor(all_data.mean(axis=0), dtype=torch.float32)
        self.std = torch.tensor(all_data.std(axis=0), dtype=torch.float32)
        self.std[self.std == 0] = 1.0       # avoid division by zero for features with zero variance
        del all_data                        # free memory

    def __len__(self):
        return len(self.past_trajectory)

    def __getitem__(self, idx):
        # Convert to torch tensors
        past_tensor = torch.tensor(self.past_trajectory[idx], dtype=torch.float32)
        future_tensor = torch.tensor(self.future_trajectory[idx], dtype=torch.float32)
        timestamps_tensor = torch.tensor(self.timestamps[idx], dtype=torch.float32)

        # Normalize the data
        past_norm = (past_tensor - self.mean) / self.std
        future_norm = (future_tensor - self.mean) / self.std
        
        return past_norm, future_norm, timestamps_tensor

    def get_norm_params(self):
        """Returns the mean and standard deviation per feature (as PyTorch tensors)."""
        return self.mean, self.std
    
    def display_norm_params(self):
        print("Mean per feature:")
        print(self.mean, "\n")
        print("Standard deviation per feature:")
        print(self.std, "\n")
    


def create_dataloaders(
        file_path: Path, 
        batch_size: int = 32, 
        train_valid_split: float = 0.2, 
        shuffle: bool = True
    ) -> tuple[DataLoader, DataLoader]:
    """
    
    """
    dataset = TrajectoryDataset(file_path)
    split_idx = int(len(dataset) * (1 - train_valid_split))
    train_dataset = Subset(dataset, list(range(split_idx)))
    valid_dataset = Subset(dataset, list(range(split_idx, len(dataset))))

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=1, pin_memory=True)
    valid_dataloader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=1, pin_memory=True)
    # Here num_workers=1 is set to avoid this potential issues with multiprocessing on Windows
    # _pickle.UnpicklingError: pickle data was truncated
    # OSError: [Errno 22] Invalid argument

    return train_dataloader, valid_dataloader