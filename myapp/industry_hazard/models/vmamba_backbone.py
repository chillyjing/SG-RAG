from .vmamba.classification.models.vmamba import Backbone_VSSM
import torch.nn as nn
import torch.nn.functional as F
import torch
import os
from ..util.misc import NestedTensor, is_main_process
from typing import Dict, List
from .position_encoding import build_position_encoding
from torchvision.models._utils import IntermediateLayerGetter
from .vmamba.classification.config import my_config


def path_join(path):
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), path)


class BackboneBase(nn.Module):

    def __init__(self, backbone: nn.Module, train_backbone: bool, num_channels: int, return_interm_layers: bool):
        super().__init__()
        for name, parameter in backbone.named_parameters():
            if not train_backbone or 'layers.1' not in name and 'layers.2' not in name and 'layers.3' not in name:
                parameter.requires_grad_(False)
        # if return_interm_layers:
        #     return_layers = {"layer1": "0", "layer2": "1", "layer3": "2", "layer4": "3"}
        # else:
        #     return_layers = {'layer4': "0"}
        self.body = backbone#IntermediateLayerGetter(backbone, return_layers=return_layers)
        self.num_channels = num_channels

    def forward(self, tensor_list: NestedTensor):
        xs = self.body(tensor_list.tensors)
        out: List[NestedTensor] = []
        for x in xs:
            m = tensor_list.mask
            assert m is not None
            mask = F.interpolate(m[None].float(), size=x.shape[-2:]).to(torch.bool)[0]
            out.append(NestedTensor(x, mask))
        return out


class Backbone_VMamba(BackboneBase):
    def __init__(self, name: str,
                train_backbone: bool,
                return_interm_layers: bool,
                ckpt: str,
                config_path: str):
        # config_path = path_join(config_path)
        # ckpt = path_join(ckpt)
        config = my_config(config_path)
        backbone = Backbone_VSSM(pretrained=ckpt, 
        patch_size=config.MODEL.VSSM.PATCH_SIZE, 
        in_chans=config.MODEL.VSSM.IN_CHANS, 
        num_classes=config.MODEL.NUM_CLASSES, 
        depths=config.MODEL.VSSM.DEPTHS, 
        dims=config.MODEL.VSSM.EMBED_DIM, 
        # ===================
        ssm_d_state=config.MODEL.VSSM.SSM_D_STATE,
        ssm_ratio=config.MODEL.VSSM.SSM_RATIO,
        ssm_rank_ratio=config.MODEL.VSSM.SSM_RANK_RATIO,
        ssm_dt_rank=("auto" if config.MODEL.VSSM.SSM_DT_RANK == "auto" else int(config.MODEL.VSSM.SSM_DT_RANK)),
        ssm_act_layer=config.MODEL.VSSM.SSM_ACT_LAYER,
        ssm_conv=config.MODEL.VSSM.SSM_CONV,
        ssm_conv_bias=config.MODEL.VSSM.SSM_CONV_BIAS,
        ssm_drop_rate=config.MODEL.VSSM.SSM_DROP_RATE,
        ssm_init=config.MODEL.VSSM.SSM_INIT,
        forward_type=config.MODEL.VSSM.SSM_FORWARDTYPE,
        # ===================
        mlp_ratio=config.MODEL.VSSM.MLP_RATIO,
        mlp_act_layer=config.MODEL.VSSM.MLP_ACT_LAYER,
        mlp_drop_rate=config.MODEL.VSSM.MLP_DROP_RATE,
        # ===================
        drop_path_rate=config.MODEL.DROP_PATH_RATE,
        patch_norm=config.MODEL.VSSM.PATCH_NORM,
        norm_layer=config.MODEL.VSSM.NORM_LAYER,
        downsample_version=config.MODEL.VSSM.DOWNSAMPLE,
        patchembed_version=config.MODEL.VSSM.PATCHEMBED,
        gmlp=config.MODEL.VSSM.GMLP,
        use_checkpoint=config.TRAIN.USE_CHECKPOINT,
        # ===================
        posembed=config.MODEL.VSSM.POSEMBED,)
        # imgsize=config.DATA.IMG_SIZE,)
        num_channels = 768
        super().__init__(backbone, train_backbone, num_channels, return_interm_layers)


class Joiner(nn.Sequential):
    def __init__(self, backbone, position_embedding):
        super().__init__(backbone, position_embedding)

    def forward(self, tensor_list: NestedTensor):
        xs = self[0](tensor_list)
        out: List[NestedTensor] = []
        pos = []
        for x in xs:
            out.append(x)
            # position encoding
            pos.append(self[1](x).to(x.tensors.dtype))

        return out, pos
    

def build_vmamba_backbone(args):
    position_embedding = build_position_encoding(args)
    train_backbone = args.lr_backbone > 0
    return_interm_layers = args.return_interm_layers
    backbone = Backbone_VMamba(args.backbone, train_backbone, return_interm_layers, args.vmamba_backbone, args.vmamba_config)
    model = Joiner(backbone, position_embedding)
    model.num_channels = backbone.num_channels
    return model


# def build_vmamba_backbone(args):
#     config_path = path_join('vmamba/classification/configs/vssm/vmambav2v_tiny_224.yaml')
#     ckpt = path_join('/home/wjw/sgg/models/vmamba/vssm1_tiny_0230s_ckpt_epoch_264.pth')
#     config = my_config(config_path)
#     backbone = Backbone_VSSM(pretrained=ckpt, 
#             patch_size=config.MODEL.VSSM.PATCH_SIZE, 
#             in_chans=config.MODEL.VSSM.IN_CHANS, 
#             num_classes=config.MODEL.NUM_CLASSES, 
#             depths=config.MODEL.VSSM.DEPTHS, 
#             dims=config.MODEL.VSSM.EMBED_DIM, 
#             # ===================
#             ssm_d_state=config.MODEL.VSSM.SSM_D_STATE,
#             ssm_ratio=config.MODEL.VSSM.SSM_RATIO,
#             ssm_rank_ratio=config.MODEL.VSSM.SSM_RANK_RATIO,
#             ssm_dt_rank=("auto" if config.MODEL.VSSM.SSM_DT_RANK == "auto" else int(config.MODEL.VSSM.SSM_DT_RANK)),
#             ssm_act_layer=config.MODEL.VSSM.SSM_ACT_LAYER,
#             ssm_conv=config.MODEL.VSSM.SSM_CONV,
#             ssm_conv_bias=config.MODEL.VSSM.SSM_CONV_BIAS,
#             ssm_drop_rate=config.MODEL.VSSM.SSM_DROP_RATE,
#             ssm_init=config.MODEL.VSSM.SSM_INIT,
#             forward_type=config.MODEL.VSSM.SSM_FORWARDTYPE,
#             # ===================
#             mlp_ratio=config.MODEL.VSSM.MLP_RATIO,
#             mlp_act_layer=config.MODEL.VSSM.MLP_ACT_LAYER,
#             mlp_drop_rate=config.MODEL.VSSM.MLP_DROP_RATE,
#             # ===================
#             drop_path_rate=config.MODEL.DROP_PATH_RATE,
#             patch_norm=config.MODEL.VSSM.PATCH_NORM,
#             norm_layer=config.MODEL.VSSM.NORM_LAYER,
#             downsample_version=config.MODEL.VSSM.DOWNSAMPLE,
#             patchembed_version=config.MODEL.VSSM.PATCHEMBED,
#             gmlp=config.MODEL.VSSM.GMLP,
#             use_checkpoint=config.TRAIN.USE_CHECKPOINT,
#             # ===================
#             posembed=config.MODEL.VSSM.POSEMBED,)
#             # imgsize=config.DATA.IMG_SIZE,)
#     position_embedding = build_position_encoding(args)
#     backbone.num_channels = 768
#     return backbone


