"""Control-node based deformation (SC-GS style), pure-torch implementation.

Only a small set of sparse control nodes (default 512) carries a deform MLP
and per-node ARAP. Each Gaussian gets its d_xyz / d_rotation / d_scaling via
LBS interpolation from its K nearest nodes, so SVD and KNN work on hundreds
of points instead of hundreds of thousands.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.time_utils import DeformNetwork


# ----- small helpers -------------------------------------------------------

def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """FPS on a single point cloud. xyz: [N, 3], returns indices [npoint]."""
    device = xyz.device
    N = xyz.shape[0]
    if npoint >= N:
        return torch.arange(N, device=device)
    centroids = torch.zeros(npoint, dtype=torch.long, device=device)
    distance = torch.full((N,), 1e10, device=device)
    farthest = torch.randint(0, N, (1,), dtype=torch.long, device=device).item()
    for i in range(npoint):
        centroids[i] = farthest
        centroid = xyz[farthest].unsqueeze(0)
        dist = ((xyz - centroid) ** 2).sum(dim=-1)
        mask = dist < distance
        distance = torch.where(mask, dist, distance)
        farthest = int(torch.argmax(distance).item())
    return centroids


def knn_torch(query: torch.Tensor, ref: torch.Tensor, k: int, chunk: int = 4096):
    """Exclusive-or-inclusive KNN using torch.cdist chunked over query.

    Returns (nn_dist_sq, nn_idx) each of shape [Nq, k]. Distances are squared.
    Caller handles self-exclusion if query is ref.
    """
    Nq = query.shape[0]
    dist_out = torch.empty((Nq, k), device=query.device)
    idx_out = torch.empty((Nq, k), dtype=torch.long, device=query.device)
    for s in range(0, Nq, chunk):
        e = min(s + chunk, Nq)
        d = torch.cdist(query[s:e].unsqueeze(0), ref.unsqueeze(0)).squeeze(0)  # [e-s, Nr]
        d = d * d  # squared distance
        vals, idx = d.topk(k, dim=-1, largest=False)
        dist_out[s:e] = vals
        idx_out[s:e] = idx
    return dist_out, idx_out


def quaternion_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = torch.unbind(a, -1)
    bw, bx, by, bz = torch.unbind(b, -1)
    ow = aw * bw - ax * bx - ay * by - az * bz
    ox = aw * bx + ax * bw + ay * bz - az * by
    oy = aw * by - ax * bz + ay * bw + az * bx
    oz = aw * bz + ax * by - ay * bx + az * bw
    return torch.stack((ow, ox, oy, oz), -1)


def _sqrt_pos(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    m = x > 0
    out[m] = torch.sqrt(x[m])
    return out


def matrix_to_quaternion(m: torch.Tensor) -> torch.Tensor:
    """m: [..., 3, 3] -> quat [..., 4] (w, x, y, z)."""
    batch = m.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(m.reshape(*batch, 9), dim=-1)
    q_abs = _sqrt_pos(torch.stack([
        1.0 + m00 + m11 + m22,
        1.0 + m00 - m11 - m22,
        1.0 - m00 + m11 - m22,
        1.0 - m00 - m11 + m22,
    ], dim=-1))
    cand = torch.stack([
        torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1),
        torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1),
        torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1),
        torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1),
    ], dim=-2)
    flr = torch.tensor(0.1, dtype=q_abs.dtype, device=q_abs.device)
    cand = cand / (2.0 * q_abs[..., None].max(flr))
    sel = F.one_hot(q_abs.argmax(dim=-1), num_classes=4) > 0.5
    return cand[sel].reshape(*batch, 4)


def quaternion_to_matrix(q: torch.Tensor) -> torch.Tensor:
    r, i, j, k = torch.unbind(q, -1)
    two_s = 2.0 / ((q * q).sum(-1) + 1e-8)
    o = torch.stack((
        1 - two_s * (j * j + k * k),
        two_s * (i * j - k * r),
        two_s * (i * k + j * r),
        two_s * (i * j + k * r),
        1 - two_s * (i * i + k * k),
        two_s * (j * k - i * r),
        two_s * (i * k - j * r),
        two_s * (j * k + i * r),
        1 - two_s * (i * i + j * j),
    ), -1)
    return o.reshape(*q.shape[:-1], 3, 3)


# ----- main module ---------------------------------------------------------

class ControlNodeDeform(nn.Module):
    """Sparse-control-node deformation in the SC-GS spirit.

    Components
    ----------
    nodes : [M, 3] learnable control-node positions (canonical).
    _node_radius : [M] log-radius controlling the LBS Gaussian kernel.
    network : shared DeformNetwork that maps (node_xyz, t) -> (d_xyz, d_rot, d_scale).
    forward(x, t) -> d_xyz, d_rotation, d_scaling for all Gaussians via LBS.
    """

    def __init__(self, is_blender=False, is_6dof=False,
                 node_num=512, K=4, use_p2dR=True, p2dR_knn=8):
        super().__init__()
        self.node_num_init = node_num
        self.K = K
        self.use_p2dR = use_p2dR
        self.p2dR_knn = p2dR_knn
        self.is_blender = is_blender

        # MLP that predicts per-node deltas. Same architecture as the baseline.
        self.network = DeformNetwork(is_blender=is_blender, is_6dof=is_6dof)

        # Placeholders; real values are set in init_from_pcl().
        self.nodes = nn.Parameter(torch.zeros(node_num, 3))
        self._node_radius = nn.Parameter(torch.zeros(node_num))
        self.register_buffer("inited", torch.tensor(False))

    # ---- initialization ---------------------------------------------------

    @torch.no_grad()
    def init_from_pcl(self, pcl: torch.Tensor):
        """Initialize control nodes by FPS from the canonical point cloud.

        pcl: [N, 3] tensor on CUDA.
        """
        N = pcl.shape[0]
        node_num = min(self.node_num_init, N)
        idx = farthest_point_sample(pcl, node_num)
        init_nodes = pcl[idx].contiguous()
        scene_range = float((pcl.max() - pcl.min()).item())
        init_radius = 0.1 * scene_range + 1e-7

        # Replace Parameters (shape may change when node_num < node_num_init).
        self.nodes = nn.Parameter(init_nodes)
        self._node_radius = nn.Parameter(
            torch.full((node_num,), float(torch.tensor(init_radius).log()),
                       device=pcl.device)
        )
        self.inited = torch.tensor(True, device=pcl.device)
        print(f"[ControlNode] Initialized {node_num} nodes from {N} points "
              f"(scene_range={scene_range:.3f}, init_radius={init_radius:.3f}).")

    @property
    def node_radius(self):
        return torch.exp(self._node_radius)

    @property
    def num_nodes(self):
        return self.nodes.shape[0]

    # ---- LBS weights ------------------------------------------------------

    def compute_lbs_weights(self, x: torch.Tensor, K: int = None):
        """LBS weights from each Gaussian to its K nearest nodes.

        x: [N, 3]. Returns (weight [N, K], idx [N, K]).
        Weights use a per-node Gaussian kernel (learnable radius), then
        normalize over K. Detach node positions so weights do not try to
        explain geometry by moving nodes.
        """
        K = self.K if K is None else K
        nodes = self.nodes.detach()
        nn_dist_sq, nn_idx = knn_torch(x, nodes, K)
        nn_radius = self.node_radius[nn_idx]  # [N, K]
        w = torch.exp(-nn_dist_sq / (2.0 * nn_radius ** 2 + 1e-8))
        w = w + 1e-7
        w = w / w.sum(dim=-1, keepdim=True)
        return w, nn_idx

    # ---- p2dR: SVD-based node rotation from positions --------------------

    def p2dR(self, nodes_canonical: torch.Tensor, nodes_deformed: torch.Tensor):
        """Estimate a per-node rotation quaternion via SVD on node-edges.

        Runs only on ~node_num points, so cuBLAS/SVD batch is small and stable.
        Returns [M, 4] quaternion (w, x, y, z).
        """
        M = nodes_canonical.shape[0]
        K = self.p2dR_knn
        # KNN on canonical nodes; K+1 to exclude self.
        nn_dist_sq, nn_idx = knn_torch(nodes_canonical, nodes_canonical, K + 1)
        nn_dist_sq, nn_idx = nn_dist_sq[:, 1:], nn_idx[:, 1:]
        # Softmax weights (same scale as SC-GS p2dR in 'trajectory' branch).
        mean_d = nn_dist_sq.mean().clamp(min=1e-8)
        w = torch.softmax(nn_dist_sq / mean_d, dim=-1)  # [M, K]

        canon_edges = nodes_canonical[nn_idx] - nodes_canonical.unsqueeze(1)   # [M, K, 3]
        deform_edges = nodes_deformed[nn_idx] - nodes_deformed.unsqueeze(1)    # [M, K, 3]
        # Normalize edges — this is the key stability trick from SC-GS.
        canon_edges = canon_edges / (canon_edges.norm(dim=-1, keepdim=True) + 1e-5)
        deform_edges = deform_edges / (deform_edges.norm(dim=-1, keepdim=True) + 1e-5)

        W = torch.zeros((M, K, K), dtype=canon_edges.dtype, device=canon_edges.device)
        W[:, range(K), range(K)] = w
        # S = Σ_k w_k · e^can_k · (e^def_k)^T  — cross-covariance per node.
        S = torch.einsum("nka,nkg,ngb->nab", canon_edges, W, deform_edges)
        U, _, V = torch.svd(S)
        dR = torch.matmul(V, U.transpose(1, 2))  # [M, 3, 3]

        # Fix reflections (det == -1).
        det = torch.det(dR)
        # Flip the last column of V where det < 0, then recompute.
        flip = torch.ones_like(det)
        flip = torch.where(det < 0, -flip, flip)
        V_fixed = V.clone()
        V_fixed[:, :, -1] = V_fixed[:, :, -1] * flip.unsqueeze(-1)
        dR = torch.matmul(V_fixed, U.transpose(1, 2))

        return matrix_to_quaternion(dR)

    # ---- forward: per-Gaussian LBS ---------------------------------------

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor):
        """Predict per-Gaussian (d_xyz, d_rotation, d_scaling) via LBS.

        x: [N, 3] (canonical). t_emb: [N, 1] or broadcastable to [M, 1].
        """
        assert bool(self.inited.item()), "ControlNodeDeform.init_from_pcl must be called first"
        M = self.num_nodes
        x = x.detach()

        # 1) Per-node MLP query on detached canonical node positions.
        nodes_canonical = self.nodes[..., :3].detach()
        # Build per-node time input.
        if t_emb.shape[0] == 1:
            t_node = t_emb.expand(M, -1)
        elif t_emb.shape[0] == M:
            t_node = t_emb
        else:
            # x-sized time: take the first row (all equal in training loop).
            t_node = t_emb[:1].expand(M, -1)
        node_dxyz, node_drot, node_dscale = self.network(nodes_canonical, t_node)

        # 2) LBS weights for all Gaussians.
        nn_weight, nn_idx = self.compute_lbs_weights(x)

        # 3) Interpolate translation.
        d_xyz = (node_dxyz[nn_idx] * nn_weight[..., None]).sum(dim=1)

        # 4) Rotation: LBS over node quaternion residuals, plus optional p2dR bias.
        rot_bias = torch.tensor([1.0, 0.0, 0.0, 0.0], device=x.device)
        if self.use_p2dR:
            with torch.no_grad():
                nodes_def = nodes_canonical + node_dxyz.detach()
                q_svd = self.p2dR(nodes_canonical, nodes_def)  # [M, 4]
            # Compose SVD rotation with MLP residual: q_total = q_res ⊗ q_svd.
            q_res = node_drot + rot_bias
            q_node = quaternion_multiply(q_res, q_svd)
            # Baseline renderer adds d_rotation to get_rotation; to mimic, output
            # quaternion residual = q_node - identity to keep the same semantic.
            node_drot_final = q_node - rot_bias
        else:
            node_drot_final = node_drot

        d_rotation = (node_drot_final[nn_idx] * nn_weight[..., None]).sum(dim=1)
        d_scaling = (node_dscale[nn_idx] * nn_weight[..., None]).sum(dim=1)

        # 5) Cache node deltas so the trainer can compute ARAP loss on nodes.
        #    Store non-detached canonical positions so ARAP can update `self.nodes`.
        self._last_node_deform = {
            "d_xyz": node_dxyz,
            "d_rotation": node_drot,
            "nodes_canonical": self.nodes[..., :3],
        }
        return d_xyz, d_rotation, d_scaling

    # ---- ARAP loss on the sparse node set --------------------------------

    def arap_loss(self, K: int = 8):
        """Pairwise edge-length preservation on control nodes (cheap, stable).

        Runs KNN on ~M nodes and an MSE on edge lengths, then an SVD-based
        rotation residual. M ~ 512, so SVD is a tight small batch.
        """
        if not hasattr(self, "_last_node_deform"):
            return torch.zeros((), device=self.nodes.device)
        nc = self._last_node_deform["nodes_canonical"]         # [M, 3] detached
        dxyz = self._last_node_deform["d_xyz"]                 # [M, 3]
        nd = nc + dxyz                                         # deformed nodes
        M = nc.shape[0]
        K = min(K, M - 1)

        with torch.no_grad():
            _, nn_idx = knn_torch(nc, nc, K + 1)
            nn_idx = nn_idx[:, 1:]

        canon_edges = nc[nn_idx] - nc.unsqueeze(1)              # [M, K, 3]
        deform_edges = nd[nn_idx] - nd.unsqueeze(1)             # [M, K, 3]
        canon_len = canon_edges.norm(dim=-1)                    # [M, K]
        deform_len = deform_edges.norm(dim=-1)
        dist_loss = ((deform_len - canon_len) ** 2).mean()

        # SVD-based rotation residual — small batch, guarded with normalized edges.
        ce = canon_edges / (canon_edges.norm(dim=-1, keepdim=True) + 1e-5)
        de = deform_edges / (deform_edges.norm(dim=-1, keepdim=True) + 1e-5)
        W = torch.zeros((M, K, K), dtype=ce.dtype, device=ce.device)
        w = torch.softmax(canon_len.detach() / (canon_len.detach().mean() + 1e-8), dim=-1)
        W[:, range(K), range(K)] = w
        S = torch.einsum("nka,nkg,ngb->nab", ce, W, de)
        try:
            U, _, V = torch.svd(S)
            dR = torch.matmul(V, U.transpose(1, 2))
            det = torch.det(dR)
            V_fixed = V.clone()
            V_fixed[:, :, -1] = V_fixed[:, :, -1] * torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det)).unsqueeze(-1)
            dR = torch.matmul(V_fixed, U.transpose(1, 2))
            predicted = torch.einsum("nab,nkb->nka", dR, canon_edges)
            rot_loss = ((deform_edges - predicted) ** 2).sum(dim=-1).mean()
        except Exception as e:
            print(f"[ControlNode ARAP] SVD skipped ({type(e).__name__}): {e}")
            rot_loss = torch.zeros((), device=nc.device)

        return dist_loss, rot_loss

    # ---- densify/prune stubs ---------------------------------------------

    @torch.no_grad()
    def maybe_densify_prune(self, x: torch.Tensor, grad_threshold: float,
                            min_edges: int = 1):
        """Lightweight densify / prune: add a node where many Gaussians have
        large d_xyz gradient but no node explains them; drop nodes with no
        Gaussian neighbor. No-op by default — hook reserved for future use.
        """
        return
