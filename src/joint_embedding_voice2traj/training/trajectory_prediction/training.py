# Standard library imports
from pathlib import Path

# Third-party imports
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader

# Local imports
from joint_embedding_voice2traj.ml_tools.device_selection import select_torch_device
from joint_embedding_voice2traj.ml_tools.random_seeds_setting import seed_everything
from joint_embedding_voice2traj.training.trajectory_prediction.dataset_creation import TrajectoryDataset, create_dataloaders
from joint_embedding_voice2traj.ml_tools.train_callbacks import EarlyStopping



def train_model_trajectory_prediction(
        model: torch.nn.Module, 
        optimizer: torch.optim.Optimizer, 
        loss_fn: torch.nn.Module | torch.nn.functional | callable,
        train_loader: DataLoader, 
        valid_loader: DataLoader, 
        num_epochs: int = 10, 
        callbacks: dict = None, 
        device: torch.device = None,
        train_kwargs: dict = None,
        ) -> dict:
    """
    Training routine for the LSTM model.
    Loop contains training and validation phases for each epoch, with loss computation and optimization steps.
    Normalization is already handled in the dataset, so no need to do it here.
    But we should keep the normalization parameters (mean and std) from the dataset to performs post analysis and denormalization if needed.
    Supports optional callbacks for early stopping, learning rate scheduling, gradient clipping, dropout scheduling, and exponential moving average (EMA) of model weights.
    """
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

    # Get normalization prams and denormalize the past predictions and future
    # mean, std = train_loader.dataset.dataset.get_norm_params()  # accessing the original dataset through the Subset wrapper
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0.0
        for past, future, _ in tqdm(train_loader, desc="Training", leave=False):
            past, future = past.to(device), future.to(device)
            predictions, _ = model(x=past, **(train_kwargs if train_kwargs is not None else {}))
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
                predictions, hidden_states = model(x=past, )
                loss = loss_fn(predictions, future)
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


def train_model(model: torch.nn.Module, train_kwargs: dict = None) -> None:
    seed_everything(42)
    device = select_torch_device("cuda")
    file_path = Path(__file__).parent.parent.parent.parent.parent / "data" / "step_1_trajectories" / "trajectories_2.nc"
    train_dataloader, valid_dataloader = create_dataloaders(
        file_path,
        train_valid_split=0.2, 
        batch_size=10000,
        shuffle=True,
    )
    train_dataloader.dataset.dataset.display_norm_params()  # accessing the original dataset through the Subset wrapper
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = torch.nn.functional.mse_loss()
    callbacks = {
        "early_stopper": EarlyStopping(min_delta=0.001, patience=5)
    }
    history = train_model_trajectory_prediction(model, optimizer, train_dataloader, valid_dataloader, loss_fn, num_epochs=8, callbacks=callbacks, device=device, train_kwargs=train_kwargs)
    plot_history(history['train_loss'], history['valid_loss'])

    return None



from joint_embedding_voice2traj.model.lstm_normal import LSTMPredictor
def main_lstm_normal():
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
    train_kwargs = {
        "hidden": None,
        "truncate_length": None,
    }
    train_model(model, train_kwargs=train_kwargs)


from joint_embedding_voice2traj.model.encoder_decoder import Encoder_Decoder
def main_encoder_decoder():
    model = Encoder_Decoder(
        input_dim=60, 
        hidden_enc=[256, 512], 
        representation_dim=512, 
        hidden_dec=[512, 256], 
        output_dim=24, 
        activation=torch.nn.SELU()
    )
    train_kwargs = {
        "representation_only": False,
    }
    train_model(model, train_kwargs=train_kwargs)










if __name__ == "__main__":
    main_encoder_decoder()