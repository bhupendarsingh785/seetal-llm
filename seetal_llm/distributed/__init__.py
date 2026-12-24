"""seetal_llm.distributed — train loop + config-driven factory."""
from seetal_llm.distributed.factory import CausalTokenDataset, build_from_env
from seetal_llm.distributed.train import train_loop

__all__ = ["CausalTokenDataset", "build_from_env", "train_loop"]
