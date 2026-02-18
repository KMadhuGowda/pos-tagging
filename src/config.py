
import torch, random, numpy as np
SEED=42
def set_seed():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")
PAD_TOKEN="<PAD>"
UNK_TOKEN="<UNK>"
