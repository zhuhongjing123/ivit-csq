from .quantized_vit import Q_VisionTransformer
from .utils import create_workload, QuantizeInitializer
from ...utils.vit_configs import *


def get_vit(name,
            data_name,
            batch_size,
            image_shape=(3, 224, 224),
            dtype="int8",
            data_layout="NCHW",
            kernel_layout="OIHW",
            debug_unit=None):

    if data_layout == 'NCHW':
        data_shape = (batch_size,) + image_shape
    elif data_layout == 'NHWC':
        data_shape = (batch_size, image_shape[1], image_shape[2], image_shape[0])
    elif data_layout == 'HWCN':
        data_shape = (image_shape[1], image_shape[2], image_shape[0], batch_size)
    elif data_layout == 'HWNC':
        data_shape = (image_shape[1], image_shape[2], batch_size, image_shape[0])
    else:
        raise RuntimeError("Unsupported data layout {}".format(data_layout))

    if name == 'testing':
        config = get_testing()
    elif name == 'I-ViT-B_16':
        config = get_ivit_b16_config()
    elif name == 'I-ViT-B_32':
        config = get_ivit_b32_config()
    elif name == 'I-ViT-L_16':
        config = get_ivit_l16_config()
    elif name == 'I-ViT-L_32':
        config = get_ivit_l32_config()
    else:
        raise RuntimeError("Unsupported model {}".format(name))

    if 'cifar' in data_name:
        num_class = 10
    elif 'coco' in data_name:
        num_class = 80
    elif 'nus_wide' in data_name:
        num_class = 81
    elif 'imagenet100' in data_name:
        num_class = 100
    elif 'imagenet' in data_name:
        num_class = 1000
    else:
        raise RuntimeError("Unsupported dataset {}".format(data_name))

    return Q_VisionTransformer(
                            data_shape=data_shape,
                            dtype=dtype,
                            patch_size=config.patches.size[0],
                            num_patches=224//config.patches.size[0],
                            in_chans=3,
                            num_classes=num_class,
                            embed_dim=config.hidden_size,
                            depth=config.transformer.num_layers,
                            num_heads=config.transformer.num_heads,
                            mlp_ratio=4)


def get_workload(name,
                 batch_size=1,
                 image_shape=(3, 224, 224),
                 dtype="int8",
                 data_layout="NCHW",
                 kernel_layout="OIHW",
                 debug_unit=None):
    
    if batch_size != 1:
        raise RuntimeError("The released project only supports batch_size = 1.")

    net = get_vit(
                name,
                batch_size,
                image_shape=image_shape,
                dtype=dtype,
                data_layout=data_layout,
                kernel_layout=kernel_layout,
                debug_unit=debug_unit)

    return create_workload(net, QuantizeInitializer())
