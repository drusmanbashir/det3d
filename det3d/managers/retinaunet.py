from copy import deepcopy
from inspect import signature
from pathlib import Path

import nndet
import nndet.compat  # noqa: F401  nnDetection's runtime shims, as its own scripts/train.py imports them
import numpy as np
import torch
import yaml
from fran.architectures.nnunet import encoder_widths
from fran.configs.mnemonics import project_mnemonic
from fran.managers.project import Project
from fran.managers.unet import LossLoggingModule
from nndet.evaluator.seg import SegmentationEvaluator

from det3d.detection.postprocess import postprocess_values
from det3d.managers.det_schedule import configure_detection_optimizers
from det3d.geometry.nndet_boxes import nndet_pred_to_vis, to_nndet
from det3d.utils.tensor import to_numpy


# %%
class RetinaUNetManager(LossLoggingModule):
    """nnDetection RetinaUNetV001 on det3d DataManager batches."""

    NNDET_LOSS_LOG_NAMES = {
        "cls": "cls_loss",
        "reg": "box_reg_loss",
        "seg_ce": "loss_ce",
        "seg_dice": "loss_dice",
    }

    def __init__(self, project_title, configs, lr=None, sync_dist=False, finetuning=None):
        """Build RetinaUNet from the project configuration, translating legacy finetuning settings."""
        super().__init__()
        self.sync_dist = sync_dist
        self.project = Project(project_title)
        configs = deepcopy(configs)
        legacy = configs.pop("nnfoundation", None)
        if legacy is not None and "encoder" not in configs["plan_train"]:
            configs["plan_train"]["encoder"] = "resenc"
        if legacy is not None and "finetuning" not in configs:
            configs["finetuning"] = {"checkpoint": legacy["checkpoint"]}
        if finetuning is not None:
            if configs["plan_train"]["encoder"] != "resenc":
                raise ValueError("pretrained='nnfoundation' requires a resume checkpoint with a ResEnc-L encoder")
            if "finetuning" not in configs:
                raise ValueError("Cannot resume a from-scratch optimizer with pretrained='nnfoundation'.")
        if configs.get("mnemonic") is None:
            configs["mnemonic"] = project_mnemonic(self.project.global_properties["mnemonic"])
        self.save_hyperparameters("project_title", "configs", "lr")
        self.configs = configs
        self.plan = configs["plan_train"]
        self.model_params = configs["model_params"]
        self.lr = float(lr if lr is not None else self.model_params["lr"])
        self.class_names = [self.model_params["class_name"]]
        self.nndet_module, self.nndet_plan = self.build_nndet_module(self.configs)
        self._val_patch_stream = False

    @property
    def net(self):
        """Return the RetinaUNet model wrapped by the nnDetection training module."""
        return self.nndet_module.model

    @staticmethod
    def inference_tile_settings():
        """Return the default box filters RetinaUNet applies within each inference tile.
        The candidate limit, minimum box size and final detection cap come from
        BaseRetinaNet. RetinaUNet sets the score threshold to 0 and the IoU
        threshold for non-maximum suppression to 0.6. The inferer combines
        these defaults with tile overrides when matching a fitted merge plan.
        """
        from nndet.core.retina import BaseRetinaNet
        parameters = signature(BaseRetinaNet.__init__).parameters
        settings = {key: parameters[key].default for key in
                    ("detections_per_img", "topk_candidates", "remove_small_boxes")}
        # RetinaUNetModule.from_config_plan overrides these two BaseRetinaNet defaults.
        settings.update(score_thresh=0, nms_thresh=0.6)
        return settings

    @staticmethod
    def nndet_cfgs(configs):  #AI
        """nnDetection's V001 model and trainer config, with the det loss sheet applied to the matcher and sampler."""
        train_cfg = yaml.safe_load((Path(nndet.__file__).parent / "conf/train/v001.yaml").read_text())
        model_cfg, trainer_cfg = train_cfg["model_cfg"], train_cfg["trainer_cfg"]
        loss = configs["loss_params"]
        model_cfg["matcher_kwargs"].update(
            num_candidates=int(loss["matcher_num_candidates"]), center_in_gt=bool(loss["matcher_center_in_gt"])
        )
        model_cfg["head_sampler_kwargs"].update(
            batch_size_per_image=int(loss["sampler_batch_size_per_image"]),
            positive_fraction=float(loss["balanced_sampler_pos_fraction"]),
            pool_size=int(loss["sampler_pool_size"]),
            min_neg=int(loss["sampler_min_neg"]),
        )
        return model_cfg, trainer_cfg

    @staticmethod
    def network_class(plan):
        """Select the nnFoundation RetinaUNet for a resenc encoder or the standard V001 otherwise."""
        if plan["encoder"] == "resenc":
            from det3d.detection.nnfoundation_encoder import RetinaUNetV001NNF

            return RetinaUNetV001NNF
        from nndet.ptmodule.retinaunet.v001 import RetinaUNetV001

        return RetinaUNetV001

    @staticmethod
    def build_nndet_module(configs):  #AI
        """Build the plan's RetinaUNet and initialise its encoder when finetuning is active."""
        model_cfg, trainer_cfg = RetinaUNetManager.nndet_cfgs(configs)
        plan = RetinaUNetManager.plan_from_det3d(configs)
        network_cls = RetinaUNetManager.network_class(configs["plan_train"])
        module = network_cls(model_cfg=model_cfg, trainer_cfg=trainer_cfg, plan=plan)
        if "finetuning" in configs:
            from fran.architectures.nnfoundation import load_nnfoundation_encoder, nnfoundation_checkpoint

            load_nnfoundation_encoder(module.model.encoder, nnfoundation_checkpoint(configs))
        if configs["model_params"]["compiled"]:
            # in-place compile of the conv modules only; anchors, matching and losses stay eager, state-dict keys unchanged
            for part in (module.model.encoder, module.model.decoder, module.model.head, module.model.segmenter):
                part.compile()
        module.seg_evaluator = SegmentationEvaluatorTorch.create()
        return module, plan

    @staticmethod
    def plan_from_det3d(configs):
        """Build the nnDetection plan with the architecture, anchors and training patch size."""
        # AI
        plan_train = configs["plan_train"]
        plan = {
            "architecture": RetinaUNetManager.plan_architecture_from_det3d(configs),
            "anchors": deepcopy(configs["plan_train"]["model"]["anchors"]),
            "patch_size": [int(v) for v in plan_train["patch_size"]],
        }
        return plan

    @staticmethod
    def plan_architecture_from_det3d(configs):
        # AI
        """nnDetection's flat architecture dict, built from the nested configs; the only place these keys are flattened."""
        from det3d.detection.retinaunet_network import plan_model

        plan_train = configs["plan_train"]
        model_params = configs["model_params"]
        model = plan_model(configs)
        postprocess = postprocess_values(configs)
        n_fg = len(plan_train["fg_labels"])
        start_channels, max_channels = encoder_widths(model_params, plan_train)
        arch = {
            "dim": int(model_params["spatial_dims"]),
            "in_channels": int(model_params["in_channels"]),
            "start_channels": start_channels,
            "max_channels": max_channels,
            "conv_kernels": model["conv_kernels"],
            "strides": model["strides"],
            "decoder_levels": tuple(model["decoder_levels"]),
            "fpn_channels": start_channels * 4,
            "head_channels": start_channels * 4,
            "classifier_classes": n_fg,
            "seg_classes": n_fg,
            "score_thresh": float(postprocess["score_thresh"]),
            "nms_thresh": float(postprocess["nms_thresh"]),
            "detections_per_img": int(postprocess["detections_per_img"]),
            "topk_candidates": int(configs["postprocess"]["topk_candidates_per_level"]),
            "remove_small_boxes": float(configs["postprocess"]["remove_small_boxes"]),
        }
        return arch

    @staticmethod
    def nndet_target_classes(target_boxes, target_classes_raw, fg_labels):
        """Map box labels to zero-based indices in fg_labels order, ignoring labels beyond each case’s box count."""
        # AI
        label_to_idx = {int(v): i for i, v in enumerate(fg_labels)}
        out = []
        for boxes, cls in zip(target_boxes, target_classes_raw):
            cls = torch.as_tensor(cls, dtype=torch.long).reshape(-1)
            n = int(boxes.shape[0])
            cls = cls[:n]
            mapped = torch.tensor(
                [label_to_idx[int(v.item())] for v in cls],
                dtype=torch.long,
                device=boxes.device,
            )
            out.append(mapped)
        return out

    @staticmethod
    def det3d_batch_to_nndet(
        batch,
        fg_labels,
        *,
        seg_key="lm",
    ):
        """Convert images, boxes and masks to nnDetection training inputs.

        Box classes start at zero. In the mask from seg_key, foreground classes
        follow fg_labels order starting at one. All other voxels map to zero."""
        # AI
        data = batch["image"].as_subclass(torch.Tensor)
        n = int(data.shape[0])
        target_boxes = []
        target_classes_raw = []
        for i in range(n):
            target_boxes.append(to_nndet(batch["bbox"][i]))
            label = torch.as_tensor(batch["label"][i], dtype=torch.long).reshape(-1)
            target_classes_raw.append(label)
        target_classes = RetinaUNetManager.nndet_target_classes(target_boxes, target_classes_raw, fg_labels)
        lm = batch[seg_key]
        if isinstance(lm, list):
            lm = torch.stack(lm, dim=0)
        lm = lm.squeeze(1).long()
        label_to_seg = {int(label): index + 1 for index, label in enumerate(fg_labels)}
        target_seg = torch.zeros_like(lm)
        for label, mapped in label_to_seg.items():
            target_seg[lm == label] = mapped
        out = {
            "data": data,
            "target_boxes": target_boxes,
            "target_classes": target_classes,
            "target_seg": target_seg,
        }
        return out

    @staticmethod
    def fast_nndet_batch_to_device(nb, device):
        """Move images and all detection and segmentation targets to device in place and return the batch."""
        # AI
        nb["data"] = nb["data"].to(device)
        nb["target_boxes"] = [b.to(device) for b in nb["target_boxes"]]
        nb["target_classes"] = [c.to(device) for c in nb["target_classes"]]
        nb["target_seg"] = nb["target_seg"].to(device)
        return nb

    def step_losses(self, batch, batch_idx, evaluation=False):
        """Run nnDetection’s train_step and return its losses, prediction and converted batch."""
        nb = self.det3d_batch_to_nndet(batch, self.plan["fg_labels"])
        nb = self.fast_nndet_batch_to_device(nb, batch["image"].device)
        losses, prediction = self.net.train_step(
            images=nb["data"],
            targets={
                "target_boxes": nb["target_boxes"],
                "target_classes": nb["target_classes"],
                "target_seg": nb["target_seg"],
            },
            evaluation=evaluation,
            batch_num=batch_idx,
        )
        return losses, prediction, nb

    def training_step(self, batch, batch_idx):
        """Log the component losses and return their sum, storing predictions when the trainer requests them."""
        store_preds = getattr(self.trainer, "store_preds", False)
        losses, prediction, nb = self.step_losses(batch, batch_idx, evaluation=store_preds)
        if store_preds:
            batch["pred"] = batch_pred_to_vis_list(prediction)
        total = sum(losses.values())
        d = {"loss": total, **{self.NNDET_LOSS_LOG_NAMES.get(k, k): v for k, v in losses.items()}}
        self.log_losses(d, "train0", batch_size=nb["data"].shape[0])
        return total

    def on_validation_epoch_start(self):
        """Reset both evaluators and clear the patch-stream flag for the new epoch."""
        self._val_patch_stream = False
        self.nndet_module.box_evaluator.reset()
        self.nndet_module.seg_evaluator.reset()

    def validate_full_volume(self, batch):
        """Evaluate the highest-scoring boxes for one full volume and store them in the batch for display."""
        from det3d.inference.retinaunet_nifti import nndet_predict_case

        image = batch["image"][0]
        prediction = nndet_predict_case(
            self.net, self.nndet_plan, self.configs, image, image.device, do_seg=False, mirror_axes=(),
            native_boxes=True, validation_postprocess=True,
        )
        limit = postprocess_values(self.configs)["detections_per_img"]
        keep = prediction["pred_scores"][0].argsort(descending=True)[:limit]
        boxes = prediction["pred_boxes"][0][keep]
        scores = prediction["pred_scores"][0][keep]
        labels = prediction["pred_labels"][0][keep]
        targets = self.nndet_target_classes(batch["bbox"], batch["label"], self.plan["fg_labels"])
        self.nndet_module.box_evaluator.run_online_evaluation(
            pred_boxes=to_numpy([boxes]),
            pred_classes=to_numpy([labels]),
            pred_scores=to_numpy([scores]),
            gt_boxes=to_numpy([to_nndet(box) for box in batch["bbox"]]),
            gt_classes=to_numpy(targets),
            gt_ignore=None,
        )
        batch["pred"] = [nndet_pred_to_vis(
            {"pred_boxes": [boxes], "pred_labels": [labels], "pred_scores": [scores]}
        )]

    def validation_step(self, batch, batch_idx):
        """Evaluate boxes on full volumes, or log patch losses and evaluate segmentation.

        Patch batches also contribute box metrics unless validation_impl is patch_stream."""
        if self.configs["dataset_params"].get("valid_impl") == "full_volume":
            self.validate_full_volume(batch)
            return
        patch_stream = batch["validation_impl"] == "patch_stream"
        self._val_patch_stream = self._val_patch_stream or patch_stream
        losses, prediction, nb = self.step_losses(
            batch, batch_idx, evaluation=not patch_stream
        )
        if patch_stream:
            _, _, pred_seg = self.net(nb["data"])
            prediction = {
                "pred_seg": self.net.segmenter.postprocess_for_inference(pred_seg)[
                    "pred_seg"
                ]
            }
        total = sum(losses.values())
        d = {"loss": total, **{self.NNDET_LOSS_LOG_NAMES.get(k, k): v for k, v in losses.items()}}
        self.log_losses(d, "val0", batch_size=nb["data"].shape[0])
        if not patch_stream:
            self.nndet_module.box_evaluator.run_online_evaluation(
                pred_boxes=to_numpy(prediction["pred_boxes"]),
                pred_classes=to_numpy(prediction["pred_labels"]),
                pred_scores=to_numpy(prediction["pred_scores"]),
                gt_boxes=to_numpy(nb["target_boxes"]),
                gt_classes=to_numpy(nb["target_classes"]),
                gt_ignore=None,
            )
            batch["pred"] = batch_pred_to_vis_list(prediction)
        self.nndet_module.seg_evaluator.run_online_evaluation(
            seg_probs=prediction["pred_seg"],
            target=nb["target_seg"],
        )

    def on_validation_epoch_end(self):
        """Log epoch metrics and use segmentation Dice for val0_metric when validation included a patch stream."""
        metric_scores, _ = self.nndet_module.box_evaluator.finish_online_evaluation()
        self.nndet_module.box_evaluator.reset()
        for key, value in metric_scores.items():
            self.log(f"val0_{key}", float(value), sync_dist=self.sync_dist)

        val_metric = float(metric_scores[self.nndet_module.eval_score_key])
        if self.configs["dataset_params"].get("valid_impl") != "full_volume":
            seg_scores, _ = self.nndet_module.seg_evaluator.finish_online_evaluation()
            self.nndet_module.seg_evaluator.reset()
            for key, value in seg_scores.items():
                self.log(f"val0_{key}", float(value), sync_dist=self.sync_dist)
            if self._val_patch_stream:
                val_metric = float(seg_scores["seg_dice"])
        self.log("val0_metric", val_metric, prog_bar=True, sync_dist=self.sync_dist)

    def configure_optimizers(self):
        """Build the detection optimizer and learning-rate scheduler using the configured monitor."""
        holder = {}
        return configure_detection_optimizers(
            self.net,
            self.configs,
            self.lr,
            holder,
            self.trainer,
            monitor=self.configs["scheduler_params"]["scheduler_monitor"],
        )


def batch_pred_to_vis_list(pred):
    #AI
    """Per-case grid predictions as detached views on the device; the grid copies only what it draws."""
    vis_preds = []
    for b in range(len(pred["pred_boxes"])):
        item = {
            "pred_boxes": [pred["pred_boxes"][b].detach()],
            "pred_labels": [pred["pred_labels"][b].detach()],
            "pred_scores": [pred["pred_scores"][b].detach()],
            "pred_seg": pred["pred_seg"][b : b + 1].detach(),
        }
        vis_preds.append(nndet_pred_to_vis(item))
    return vis_preds


class SegmentationEvaluatorTorch(SegmentationEvaluator):
    """nnDetection's global seg dice with tp/fp/fn counted on the device; finish_online_evaluation is nnDetection's."""

    def run_online_evaluation(self, seg_probs, target):  #AI
        """Accumulate per-class foreground TP, FP and FN counts from the highest-probability class at each voxel."""
        output_seg = seg_probs.argmax(dim=1)
        tp, fp, fn = [], [], []
        for c in range(1, seg_probs.shape[1]):
            pred_c = output_seg == c
            true_c = target == c
            tp.append((pred_c & true_c).sum().item())
            fp.append((pred_c & ~true_c).sum().item())
            fn.append((~pred_c & true_c).sum().item())
        self.results_list["tp"].append(np.array(tp, dtype=np.float64))
        self.results_list["fp"].append(np.array(fp, dtype=np.float64))
        self.results_list["fn"].append(np.array(fn, dtype=np.float64))
        return {}


# %%
if __name__ == "__main__":
# SECTION:-------------------- setup --------------------------------------------------------------------------------------
    from det3d.configs.parser import ConfigMakerDet
    from fran.managers import Project

    project_title = "lidca"
    plan_id = 1

    P = Project(project_title)
    C = ConfigMakerDet(P)
    C.setup(plan_id)
    conf = C.configs
    conf["dataset_params"]["fold"] = 0
    conf["model_params"]["arch"] = "retinaunet"
    conf["plan_train"]["patch_size"] = [128, 128, 64]
    lr = None
    sync_dist = False

    N = RetinaUNetManager(
        project_title=P.project_title,
        configs=conf,
        lr=lr,
        sync_dist=sync_dist,
    )
# %%
    print(N.net)
    print([int(v) for v in N.plan["patch_size"]])
    print(N.class_names)
    print(N.nndet_plan)
# %%
