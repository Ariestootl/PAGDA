import os
import subprocess
import torch


def use_device(device="auto"):
  """Sets up and returns the PyTorch device ('cuda', 'mps', 'cpu', or 'auto').

  Args:
      device (str): Target device platform. Defaults to 'auto'.

  Returns:
      torch.device: Configured PyTorch device instance.
  """
  device = device.lower()

  # Auto-detect best available accelerator
  if device == "auto":
    if torch.cuda.is_available():
      device = "cuda"
    elif torch.backends.mps.is_available():
      device = "mps"
    else:
      device = "cpu"

  # CUDA (NVIDIA GPU)
  if device == "cuda":
    if not torch.cuda.is_available():
      print("CUDA is not available. Falling back to CPU.")
      target_device = torch.device("cpu")
    else:
      target_device = torch.device("cuda")
      print("Using NVIDIA CUDA GPU for computation.")

      # Deterministic settings for reproducibility
      import torch.backends.cudnn as cudnn

      cudnn.deterministic = True
      cudnn.benchmark = False

      # Execute nvidia-smi safely in standard Python (.py) scripts
      try:
        subprocess.run(["nvidia-smi"], check=False)
      except FileNotFoundError:
        pass

  # MPS (Apple Silicon GPU)
  elif device == "mps":
    if not torch.backends.mps.is_available():
      print("MPS is not available on this hardware/OS. Falling back to CPU.")
      target_device = torch.device("cpu")
    else:
      target_device = torch.device("mps")
      print("Using Apple Silicon GPU (MPS) for computation.")

  # CPU
  elif device == "cpu":
    target_device = torch.device("cpu")
    print(f"Using CPU. Available cores: {os.cpu_count()}")

  else:
    raise ValueError(
        f"Unsupported device '{device}'. Select from 'auto', 'cuda', 'mps', or"
        " 'cpu'."
    )

  print(f"Final device selected: {target_device}")
  return target_device


def initials(add=True, initial_loss: float = 0.0):
    for i in range(1,13):
        results_dict = globals()[f"results{i}"]
        if add == True:
            results_dict["total_loss"].insert(0, initial_loss)
        else:
            if "total_loss" in results_dict and results_dict["total_loss"]:
                del results_dict["total_loss"][0]

        # print(list(results_dict.values())[0])
        first_key = list(results_dict.keys())[0]
        print(f"Key: {first_key}, Value: {results_dict[first_key]}")

