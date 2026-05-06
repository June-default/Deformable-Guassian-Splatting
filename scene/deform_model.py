import torch
import os

from utils.control_node import ControlNodeDeform
from utils.system_utils import searchForMaxIteration
from utils.general_utils import get_expon_lr_func


class DeformModel:
    """Thin wrapper around ControlNodeDeform.

    Keeps the same surface (``step``, ``train_setting``, ``save_weights``,
    ``load_weights``, ``update_learning_rate``) used by the training loop.
    Two optimizer param groups — the deform MLP and the control nodes —
    with separate learning rates.
    """

    def __init__(self, is_blender=False, is_6dof=False,
                 node_num=512, node_K=4, use_p2dR=True, p2dR_knn=8):
        self.deform = ControlNodeDeform(
            is_blender=is_blender, is_6dof=is_6dof,
            node_num=node_num, K=node_K, use_p2dR=use_p2dR, p2dR_knn=p2dR_knn,
        ).cuda()
        self.optimizer = None
        self.spatial_lr_scale = 5

    # ---- init ----
    def init_from_pcl(self, pcl: torch.Tensor):
        self.deform.init_from_pcl(pcl)

    # ---- forward ----
    def step(self, xyz, time_emb):
        return self.deform(xyz, time_emb)

    # ---- ARAP loss ----
    def arap_loss(self, K: int = 8):
        return self.deform.arap_loss(K=K)

    # ---- optimizer ----
    def train_setting(self, training_args):
        lr_mlp = training_args.position_lr_init * self.spatial_lr_scale
        # Nodes move at canonical scale, not MLP scale; use position_lr_init.
        lr_nodes = training_args.position_lr_init
        param_groups = [
            {"params": list(self.deform.network.parameters()),
             "lr": lr_mlp, "name": "deform"},
            {"params": [self.deform.nodes, self.deform._node_radius],
             "lr": lr_nodes, "name": "nodes"},
        ]
        self.optimizer = torch.optim.Adam(param_groups, lr=0.0, eps=1e-15)
        self.deform_scheduler_args = get_expon_lr_func(
            lr_init=lr_mlp,
            lr_final=training_args.position_lr_final,
            lr_delay_mult=training_args.position_lr_delay_mult,
            max_steps=training_args.deform_lr_max_steps,
        )

    def save_weights(self, model_path, iteration):
        out = os.path.join(model_path, "deform/iteration_{}".format(iteration))
        os.makedirs(out, exist_ok=True)
        torch.save(self.deform.state_dict(), os.path.join(out, "deform.pth"))

    def load_weights(self, model_path, iteration=-1):
        if iteration == -1:
            loaded_iter = searchForMaxIteration(os.path.join(model_path, "deform"))
        else:
            loaded_iter = iteration
        weights_path = os.path.join(model_path, "deform/iteration_{}/deform.pth".format(loaded_iter))
        state = torch.load(weights_path)
        # nodes/radius shapes may differ after densify/prune; overwrite Parameters.
        for key in ("nodes", "_node_radius"):
            if key in state and getattr(self.deform, key).shape != state[key].shape:
                setattr(self.deform, key, torch.nn.Parameter(state[key].clone()))
        self.deform.load_state_dict(state, strict=False)

    def update_learning_rate(self, iteration):
        for group in self.optimizer.param_groups:
            if group["name"] == "deform":
                lr = self.deform_scheduler_args(iteration)
                group["lr"] = lr
        return None
