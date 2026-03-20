# Standard library imports
from pathlib import Path

# Third-party imports
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader, Subset

# Local imports
from joint_embedding_voice2traj.ml_tools.device_selection import select_torch_device
from joint_embedding_voice2traj.ml_tools.random_seeds_setting import seed_everything
from joint_embedding_voice2traj.training.trajectory_prediction.dataset_creation import TrajectoryDataset
from joint_embedding_voice2traj.model.lstm_normal import LSTMPredictor
from joint_embedding_voice2traj.ml_tools.train_callbacks import EarlyStopping



def create_dataloaders(file_path: Path, batch_size: int = 32, train_valid_split: float = 0.2, shuffle: bool = True) -> tuple[DataLoader, DataLoader]:
    dataset = TrajectoryDataset(file_path)
    split_idx = int(len(dataset) * (1 - train_valid_split))
    train_dataset = Subset(dataset, list(range(split_idx)))
    valid_dataset = Subset(dataset, list(range(split_idx, len(dataset))))

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=4, pin_memory=True)
    val_dataloader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    return train_dataloader, val_dataloader


def train_LSTM_model(model: LSTMPredictor, optimizer: torch.optim.Optimizer, train_loader: DataLoader, valid_loader: DataLoader, num_epochs: int = 10, callbacks: dict = None, device: torch.device = None):
    if callbacks is None:
        callbacks = {}
    else:
        early_stopper = callbacks.get("early_stopper", None)
        lr_scheduler = callbacks.get("lr_scheduler", None)
        gradient_clipper = callbacks.get("gradient_clipper", None)
        dropout_scheduler = callbacks.get("dropout_scheduler", None)
        ema = callbacks.get("ema", None)
    torch.cuda.empty_cache()
    print("------training on {}-------\n".format(device))
    model.to(device)

    history = {'train_loss': [], 'valid_loss': []}
    print(f"{f'Epoch 0   /{num_epochs}':<20} ||| {'Train Loss':<15} ||| {'Valid Loss':<15}")

    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0.0
        for past, future, _ in tqdm(train_loader, desc="Training", leave=False):
            past, future = past.to(device), future.to(device)
            predictions, _ = model(x=past, hidden=None, truncate_length=None)
            loss = torch.nn.functional.mse_loss(predictions, future)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)
        history['train_loss'].append(train_loss)

        # Validation
        model.eval()
        valid_loss = 0.0
        with torch.no_grad():
            for past, future, _ in tqdm(valid_loader, desc="Validation", leave=False):
                past, future = past.to(device), future.to(device)
                predictions, hidden_states = model(x=past, hidden=None, truncate_length=None)
                loss = torch.nn.functional.mse_loss(predictions, future)
                valid_loss += loss.item()
        valid_loss /= len(valid_loader)
        history['valid_loss'].append(valid_loss)
        print(f"{f'Epoch {epoch+1:<4}/{num_epochs}':<20}  |  {train_loss:<15.6f}  |  {valid_loss:<15.6f}")

        # Callbacks
        if early_stopper is not None:
            if early_stopper.check_stop(valid_loss, model):
                print(f"Early stopping at epoch {epoch + 1} with loss {valid_loss:.4f}")
                print(f"Restoring best weights for model.")
                early_stopper.restore_best_weights(model)
                break

        if lr_scheduler is not None:
            lr_scheduler.step(valid_loss)
    
    return history


def plot_history(history_train: list, history_valid: list) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(history_train, 'b-', linewidth=2, label='Train Loss')
    plt.plot(history_valid, 'r-', linewidth=2, label='Valid Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    #path = config.DIR_FIGURES / "training_validation_loss.png"
    #plt.savefig(path)
    return None



def main():
    seed_everything(42)
    device = select_torch_device("cuda")

    file_path = Path(__file__).parent.parent.parent.parent.parent / "data" / "step_1_trajectories" / "trajectories.nc"
    train_dataloader, valid_dataloader = create_dataloaders(
        file_path,
        train_valid_split=0.2, 
        batch_size=4096,
        shuffle=True,
    )

    
    model = LSTMPredictor(
        input_size=6,
        hidden_size=64,
        output_size=6,
        prediction_horizon=4,
        num_series_layers=1,
        num_parallel=1,
        dropout=0.0,
        batch_first=True
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    early_stopping = EarlyStopping(min_delta=0.001, patience=5)
    callbacks = {
        "early_stopper": early_stopping
    }

    history = train_LSTM_model(model, optimizer, train_dataloader, valid_dataloader, num_epochs=8, callbacks=callbacks, device=device)

    plot_history(history['train_loss'], history['valid_loss'])


if __name__ == "__main__":
    main()