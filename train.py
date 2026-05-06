#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import torch
from random import randint
from utils.loss_utils import l1_loss, ssim, kl_divergence, compute_aiap_loss
from utils.arap_utils import get_reg_weight_scale, get_arap_warmup_scale
from gaussian_renderer import render, network_gui
import sys
from scene import Scene, GaussianModel, DeformModel
from utils.general_utils import safe_state, get_linear_noise_func
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


def training(dataset, opt, pipe, testing_iterations, saving_iterations,
             lambda_arap=0.0, lambda_rot=1.0, arap_start_iter=3000,
             arap_decay_start=30000, arap_decay_end=40000, arap_decay_ratio=0.1,
             arap_warmup_iters=1000, arap_knn=8,
             node_num=512, node_K=4, use_p2dR=True, p2dR_knn=8):
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree)
    deform = DeformModel(
        is_blender=dataset.is_blender, is_6dof=dataset.is_6dof,
        node_num=node_num, node_K=node_K, use_p2dR=use_p2dR, p2dR_knn=p2dR_knn,
    )

    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)

    # AIAP: build KNN graph on canonical positions (K=6 hardcoded)
    gaussians.update_knn(K=6)

    # Control nodes are sampled from the current Gaussian positions via FPS,
    # then optimized alongside the MLP. Must happen AFTER the scene loads pcl.
    deform.init_from_pcl(gaussians.get_xyz.detach())
    deform.train_setting(opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    best_psnr = 0.0
    best_iteration = 0
    progress_bar = tqdm(range(opt.iterations), desc="Training progress")
    smooth_term = get_linear_noise_func(lr_init=0.1, lr_final=1e-15, lr_delay_mult=0.01, max_steps=20000)

    for iteration in range(1, opt.iterations + 1):
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.do_shs_python, pipe.do_cov_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifer)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2,
                                                                                                               0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        iter_start.record()

        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()

        total_frame = len(viewpoint_stack)
        time_interval = 1 / total_frame

        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))
        if dataset.load2gpu_on_the_fly:
            viewpoint_cam.load2device()
        fid = viewpoint_cam.fid

        if iteration < opt.warm_up:
            d_xyz, d_rotation, d_scaling = 0.0, 0.0, 0.0
        else:
            xyz_param = gaussians.get_xyz
            N = xyz_param.shape[0]
            time_input = fid.unsqueeze(0).expand(N, -1)
            ast_noise = 0 if dataset.is_blender else torch.randn(1, 1, device='cuda').expand(N, -1) * time_interval * smooth_term(iteration)
            d_xyz, d_rotation, d_scaling = deform.step(xyz_param.detach(), time_input + ast_noise)

        # Render
        render_pkg_re = render(viewpoint_cam, gaussians, pipe, background, d_xyz, d_rotation, d_scaling, dataset.is_6dof)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg_re["render"], render_pkg_re[
            "viewspace_points"], render_pkg_re["visibility_filter"], render_pkg_re["radii"]

        # Photo loss
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))

        # Node-level ARAP regularization (only after warm_up, because nodes
        # have no meaningful MLP output before deform.step has run).
        loss_reg = torch.tensor(0.0, device="cuda")
        dist_loss_val = 0.0
        rot_loss_val = 0.0
        if (lambda_arap > 0 and iteration >= arap_start_iter
                and iteration >= opt.warm_up
                and not isinstance(d_xyz, float)):
            dist_loss, rot_loss = deform.arap_loss(K=arap_knn)
            loss_reg = dist_loss + lambda_rot * rot_loss
            weight_scale = get_reg_weight_scale(iteration, arap_decay_start, arap_decay_end, arap_decay_ratio)
            warmup_scale = get_arap_warmup_scale(iteration, arap_start_iter, arap_warmup_iters)
            loss = loss + lambda_arap * weight_scale * warmup_scale * loss_reg
            dist_loss_val = float(dist_loss.item())
            rot_loss_val = float(rot_loss.item())

        # AIAP loss on full Gaussian point cloud (hardcoded: lambda=20, K=6, huber delta=0.001, start=3000)
        aiap_loss_val = 0.0
        if iteration >= 3000 and not isinstance(d_xyz, float):
            deformed_xyz = gaussians.get_xyz.detach() + d_xyz
            loss_aiap = compute_aiap_loss(deformed_xyz, gaussians.knn_indices, gaussians.canonical_distances)
            loss = loss + 20.0 * loss_aiap
            aiap_loss_val = float(loss_aiap.item())

        loss.backward()
        iter_end.record()

        if dataset.load2gpu_on_the_fly:
            viewpoint_cam.load2device('cpu')

        with torch.no_grad():
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                postfix = {"Loss": f"{ema_loss_for_log:.7f}"}
                if lambda_arap > 0 and iteration >= arap_start_iter:
                    postfix["Dist"] = f"{dist_loss_val:.5f}"
                    postfix["Rot"] = f"{rot_loss_val:.5f}"
                if iteration >= 3000 and aiap_loss_val > 0:
                    postfix["AIAP"] = f"{aiap_loss_val:.2e}"
                progress_bar.set_postfix(postfix)
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            gaussians.max_radii2D[visibility_filter] = torch.max(
                gaussians.max_radii2D[visibility_filter], radii[visibility_filter])

            cur_psnr = training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end),
                                       testing_iterations, scene, render, (pipe, background), deform,
                                       dataset.load2gpu_on_the_fly, dataset.is_6dof)
            if tb_writer and lambda_arap > 0 and iteration >= arap_start_iter:
                tb_writer.add_scalar('train_loss_patches/arap_dist', dist_loss_val, iteration)
                tb_writer.add_scalar('train_loss_patches/arap_rot', rot_loss_val, iteration)
            if tb_writer and iteration >= 3000 and aiap_loss_val > 0:
                tb_writer.add_scalar('train_loss_patches/aiap_loss', aiap_loss_val, iteration)
            if iteration in testing_iterations:
                if cur_psnr.item() > best_psnr:
                    best_psnr = cur_psnr.item()
                    best_iteration = iteration

            if iteration in saving_iterations:
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)
                deform.save_weights(args.model_path, iteration)

            # Gaussian densification — unchanged.
            if iteration < opt.densify_until_iter:
                viewspace_point_tensor_densify = render_pkg_re["viewspace_points_densify"]
                gaussians.add_densification_stats(viewspace_point_tensor_densify, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold)

                if iteration % opt.opacity_reset_interval == 0 or (
                        dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            # Optimizer step.
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.update_learning_rate(iteration)
                deform.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
                deform.optimizer.zero_grad()
                deform.update_learning_rate(iteration)

    print("Best PSNR = {} in Iteration {}".format(best_psnr, best_iteration))


def prepare_output_and_logger(args):
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str = os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])

    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer


def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene: Scene, renderFunc,
                    renderArgs, deform, load2gpu_on_the_fly, is_6dof=False):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    test_psnr = 0.0
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras': scene.getTestCameras()},
                              {'name': 'train',
                               'cameras': [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in
                                           range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                images = torch.tensor([], device="cuda")
                gts = torch.tensor([], device="cuda")
                for idx, viewpoint in enumerate(config['cameras']):
                    if load2gpu_on_the_fly:
                        viewpoint.load2device()
                    fid = viewpoint.fid
                    xyz = scene.gaussians.get_xyz
                    time_input = fid.unsqueeze(0).expand(xyz.shape[0], -1)
                    d_xyz, d_rotation, d_scaling = deform.step(xyz.detach(), time_input)
                    image = torch.clamp(
                        renderFunc(viewpoint, scene.gaussians, *renderArgs, d_xyz, d_rotation, d_scaling, is_6dof)["render"],
                        0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    images = torch.cat((images, image.unsqueeze(0)), dim=0)
                    gts = torch.cat((gts, gt_image.unsqueeze(0)), dim=0)

                    if load2gpu_on_the_fly:
                        viewpoint.load2device('cpu')
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name),
                                             image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name),
                                                 gt_image[None], global_step=iteration)

                l1_test = l1_loss(images, gts)
                psnr_test = psnr(images, gts).mean()
                if config['name'] == 'test' or len(validation_configs[0]['cameras']) == 0:
                    test_psnr = psnr_test
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

    return test_psnr


if __name__ == "__main__":
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int,
                        default=[5000, 6000, 7_000] + list(range(10000, 40001, 1000)))
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 10_000, 20_000, 30_000, 40000])
    parser.add_argument("--quiet", action="store_true")
    # ARAP (node-level) weight schedule
    parser.add_argument("--lambda_arap", type=float, default=0.0)
    parser.add_argument("--lambda_rot", type=float, default=1.0)
    parser.add_argument("--arap_start_iter", type=int, default=3000)
    parser.add_argument("--arap_decay_start", type=int, default=30000)
    parser.add_argument("--arap_decay_end", type=int, default=40000)
    parser.add_argument("--arap_decay_ratio", type=float, default=0.1)
    parser.add_argument("--arap_warmup_iters", type=int, default=1000)
    parser.add_argument("--arap_knn", type=int, default=8,
                        help="K for ARAP KNN on the sparse node graph")
    # Control-node topology
    parser.add_argument("--node_num", type=int, default=512)
    parser.add_argument("--node_K", type=int, default=4,
                        help="K nodes used for LBS interpolation per Gaussian")
    parser.add_argument("--use_p2dR", action="store_true", default=True,
                        help="SVD-based rotation estimation on node positions (SC-GS p2dR)")
    parser.add_argument("--no_p2dR", dest="use_p2dR", action="store_false")
    parser.add_argument("--p2dR_knn", type=int, default=8,
                        help="K for SVD cross-covariance on nodes")
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)

    safe_state(args.quiet)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args),
             args.test_iterations, args.save_iterations,
             lambda_arap=args.lambda_arap, lambda_rot=args.lambda_rot,
             arap_start_iter=args.arap_start_iter,
             arap_decay_start=args.arap_decay_start, arap_decay_end=args.arap_decay_end,
             arap_decay_ratio=args.arap_decay_ratio, arap_warmup_iters=args.arap_warmup_iters,
             arap_knn=args.arap_knn,
             node_num=args.node_num, node_K=args.node_K,
             use_p2dR=args.use_p2dR, p2dR_knn=args.p2dR_knn)

    print("\nTraining complete.")
