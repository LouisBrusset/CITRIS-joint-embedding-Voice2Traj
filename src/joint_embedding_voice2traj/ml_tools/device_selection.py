import torch
import warnings

try:
    import torch_directml
    DIRECTML_AVAILABLE = True
except ImportError:
    DIRECTML_AVAILABLE = False


def print_torch_info():
    """Print information about PyTorch, CUDA, and DirectML availability."""
    print("\nTorch version? ", torch.__version__)
    print("Cuda available? ", torch.cuda.is_available())

    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        print(f"\nGPU number : {device_count}")
        for i in range(device_count):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("\nNo NVIDIA GPU is available for PyTorch.")

    # DirectML info
    print("\nDirectML available? ", DIRECTML_AVAILABLE)
    if DIRECTML_AVAILABLE:
        try:
            dml_device = torch_directml.device()
            print(f"DirectML device name: {dml_device}")
        except Exception as e:
            print(f"Could not retrieve DirectML device info: {e}")


def is_directml_available() -> bool:
    """Check if torch-directml is installed and a DirectML-capable device exists."""
    return DIRECTML_AVAILABLE


def select_torch_device(
    device_type: str = "auto",
    nb_gpu: int | str = "all",
    gpu_id: int | None = None,
) -> torch.device:
    """
    Select the appropriate PyTorch device based on user preference and hardware.

    Args:
        device_type (str): Device selection mode.
            - "auto": automatically choose CUDA if available, otherwise CPU.
            - "cuda": use CUDA (all GPUs or single GPU depending on temporal_dim/gpu_id).
            - "cpu": use CPU.
            - "dml": use DirectML (requires torch-directml).
        nb_gpu (int | str): The number of GPUs to use. 
            - If "all", use all available GPUs.
            - If an integer, use the specified number of GPUs. If nb_gpu > 1, data parallelism will be enabled across available GPUs.
        gpu_id (int | None): Specific GPU index to use when nb_gpu=1.

    Returns:
        torch.device: The selected PyTorch device.

    Raises:
        ValueError: If an invalid device_type is provided, or if the requested device is not available.
    """
    if device_type == "cpu":
        return torch.device("cpu")

    elif device_type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        # CUDA logic (unchanged from original)
        if torch.cuda.device_count() > 1 and nb_gpu == 1:
            if gpu_id is not None:
                torch.cuda.set_device(gpu_id)
                device = torch.device(f"cuda:{gpu_id}")
            else:
                torch.cuda.set_device(0)
                device = torch.device("cuda:0")
        else:
            device = torch.device("cuda")
        print(f"\n\nChosen device = {device}")
        return device

    elif device_type == "dml":
        if not is_directml_available():
            raise RuntimeError(
                "DirectML requested but torch-directml is not installed or available."
            )
        device = torch_directml.device()
        print(f"\n\nChosen device = {device}")
        return device

    elif device_type == "auto":
        # Original auto-detection logic
        if torch.cuda.is_available():
            if torch.cuda.device_count() > 1:
                if nb_gpu == 1:
                    if gpu_id is not None:
                        torch.cuda.set_device(gpu_id)
                        device = torch.device(f"cuda:{gpu_id}")
                    else:
                        torch.cuda.set_device(0)
                        device = torch.device("cuda:0")
                elif nb_gpu == "all":
                    device = torch.device("cuda")
                else:
                    raise ValueError("nb_gpu must be either 1 or 'all' when multiple GPUs are available.")
            else:
                device = torch.device("cuda")
        else:
            device = torch.device("cpu")
        print(f"\n\nChosen device = {device}")
        return device

    else:
        raise ValueError(
            f"Invalid device_type '{device_type}'. Choose from 'auto', 'cuda', 'cpu', 'dml'."
        )


if __name__ == "__main__":
    print_torch_info()

    print("\n--- Auto selection ---")
    device = select_torch_device()
    print(f"Using device: {device}")

    print("\n--- Force CPU ---")
    device = select_torch_device(device_type="cpu")
    print(f"Using device: {device}")

    if torch.cuda.is_available():
        print("\n--- Force CUDA (parallel) ---")
        device = select_torch_device(nb_gpu="all", device_type="cuda")
        print(f"Using device: {device}")

        print("\n--- Force CUDA (sequential, GPU 1) ---")
        device = select_torch_device(nb_gpu=1, gpu_id=1, device_type="cuda")
        print(f"Using device: {device}")

    if is_directml_available():
        print("\n--- Force DirectML ---")
        device = select_torch_device(device_type="dml")
        print(f"Using device: {device}")