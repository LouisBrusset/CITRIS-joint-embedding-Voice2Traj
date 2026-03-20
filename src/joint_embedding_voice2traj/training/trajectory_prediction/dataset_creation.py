# Standard library imports
from pathlib import Path

# Third-party imports
import netCDF4 as nc
import torch
from torch.utils.data import Dataset

class TrajectoryDataset(Dataset):
    def __init__(self, file_path: Path):
        with nc.Dataset(file_path) as ds:
            # NetCDF file has the "trajectory" variable of dim (sample, sequence, features). We need to divide 'sequence' into 'past' (10) and 'future' (4) parts.
            trajectory = ds.variables['trajectory'][:]
            self.timestamps = ds.variables['timestamps'][:]
            
            # Split the trajectory into past and future parts
            self.past_trajectory = trajectory[:, :10, :]
            self.future_trajectory = trajectory[:, 10:14, :]

    def __len__(self):
        return len(self.past_trajectory)

    def __getitem__(self, idx):
        # Convert to torch tensors
        past_tensor = torch.tensor(self.past_trajectory[idx], dtype=torch.float32)
        future_tensor = torch.tensor(self.future_trajectory[idx], dtype=torch.float32)
        timestamps_tensor = torch.tensor(self.timestamps[idx], dtype=torch.float32)
        
        return past_tensor, future_tensor, timestamps_tensor
    
