from pytest import param
import torch
import numpy as np
import argparse
import os

from models.layers import QConfig, QuantizeContext


def save_params(model, depth, save_path):
    # weight and bias (conv and dense)
    params = {}
    for (key, tensor) in model.items():
        if 'weight_integer' in key:
            print(key)
            params[key] = tensor.cpu().numpy().astype('int8')
        if 'bias_integer' in key:
            print(key)
            params[key] = tensor.cpu().numpy().astype('int32')

    renamed_params = {}
    renamed_params['embed_conv_weight'] = params['patch_embed.proj.weight_integer']
    renamed_params['embed_conv_bias'] = params['patch_embed.proj.bias_integer'].reshape(1, -1, 1, 1)

    for i in range(depth):
        for key in ['weight_integer', 'bias_integer']:
            old_name = 'transformer.encoder.layer.%d.attn.qkv.' % i + key
            new_name = 'block_%d_attn_qkv_' % i + key[:-8]
            renamed_params[new_name] = params[old_name]

            old_name = 'transformer.encoder.layer.%d.attn.proj.' % i + key
            new_name = 'block_%d_attn_proj_' % i + key[:-8]
            renamed_params[new_name] = params[old_name]

            old_name = 'transformer.encoder.layer.%d.mlp.fc1.' % i + key
            new_name = 'block_%d_mlp_fc1_' % i + key[:-8]
            renamed_params[new_name] = params[old_name]

            old_name = 'transformer.encoder.layer.%d.mlp.fc2.' % i + key
            new_name = 'block_%d_mlp_fc2_' % i + key[:-8]
            renamed_params[new_name] = params[old_name]

    renamed_params['hashlayer_fc1_weight'] = params['hashlayer.fc1.weight_integer']
    renamed_params['hashlayer_fc1_bias'] = params['hashlayer.fc1.bias_integer']
    renamed_params['hashlayer_fc2_weight'] = params['hashlayer.fc2.weight_integer']
    renamed_params['hashlayer_fc2_bias'] = params['hashlayer.fc2.bias_integer']

    # blocks norm
    for i in range(depth):
        for key in ['bias_integer']:
            old_name = 'transformer.encoder.layer.%d.norm1.' % i + key
            new_name = 'block_%d_norm1_' % i + key[:-8]
            renamed_params[new_name] = model[old_name].cpu().numpy().astype('int32')

            old_name = 'transformer.encoder.layer.%d.norm2.' % i + key
            new_name = 'block_%d_norm2_' % i + key[:-8]
            renamed_params[new_name] = model[old_name].cpu().numpy().astype('int32')

    # after blocks norm
    renamed_params['norm_bias'] = model['norm.bias_integer'].cpu().numpy().astype('int32')

    # other params
    renamed_params['cls_token_weight'] = model['patch_embed.cls_token'].cpu().numpy()
    renamed_params['pos_embed_weight'] = model['patch_embed.pos_embeddings'].cpu().numpy()

    np.save(os.path.join(save_path, 'params.npy'), renamed_params)


def load_qconfig(model, depth):
    params = {}
    for (key, tensor) in model.items():
        if 'scaling_factor' in key:
            tensor_np = tensor.cpu().numpy().reshape((-1))
            params[key] = tensor_np
        if "act_scaling_factor" in key and np.ndim(tensor_np) == 1:
            tensor_np = tensor_np[0]
            params[key] = tensor_np

    # Embed
    QuantizeContext.qconfig_dict['qconfig_pos'] = QConfig(output_scale=params['qact_pos.act_scaling_factor'])
    QuantizeContext.qconfig_dict['qconfig_addpos'] = QConfig(input_scale=params['patch_embed.qact.act_scaling_factor'], input_dtype='int16', output_scale=params['qact1.act_scaling_factor'])
    conv_input_scale = params['qact_input.act_scaling_factor']
    conv_kernel_scale = params['patch_embed.proj.conv_scaling_factor']
    conv_output_scale = conv_input_scale * conv_kernel_scale
    QuantizeContext.qconfig_dict['qconfig_embed_conv'] = QConfig(input_scale=conv_input_scale, kernel_scale=conv_kernel_scale, output_scale=conv_output_scale)

    # blocks
    for i in range(depth):
        input_scale = params['qact1.act_scaling_factor'] if i == 0 else params['transformer.encoder.layer.%d.qact4.act_scaling_factor' % (i-1)]
        output_scale = params['transformer.encoder.layer.%d.norm1.norm_scaling_factor' % i]
        QuantizeContext.qconfig_dict['block_%d_qconfig_norm1' % i] = QConfig(input_scale=input_scale, output_scale=output_scale)

        input_scale = params['transformer.encoder.layer.%d.qact1.act_scaling_factor' % i]
        kernel_scale = params['transformer.encoder.layer.%d.attn.qkv.fc_scaling_factor' % i]
        output_scale = input_scale * kernel_scale
        QuantizeContext.qconfig_dict['block_%d_qconfig_qkv' % i] = QConfig(input_scale=input_scale, kernel_scale=kernel_scale, output_scale=output_scale)

        input_scale = params['transformer.encoder.layer.%d.attn.qact1.act_scaling_factor' % i]
        output_scale = params['transformer.encoder.layer.%d.attn.matmul_1.act_scaling_factor' % i]
        QuantizeContext.qconfig_dict['block_%d_qconfig_matmul_1' % i] = QConfig(input_scale=input_scale, output_scale=output_scale)

        input_scale = params['transformer.encoder.layer.%d.attn.qact_attn1.act_scaling_factor' % i]
        output_scale = params['transformer.encoder.layer.%d.attn.int_softmax.act_scaling_factor' % i]
        QuantizeContext.qconfig_dict['block_%d_qconfig_softmax' % i] = QConfig(input_scale=input_scale, output_scale=output_scale)

        input_scale = params['transformer.encoder.layer.%d.attn.int_softmax.act_scaling_factor' % i]
        output_scale = params['transformer.encoder.layer.%d.attn.matmul_2.act_scaling_factor' % i]
        QuantizeContext.qconfig_dict['block_%d_qconfig_matmul_2' % i] = QConfig(input_scale=input_scale, output_scale=output_scale)

        input_scale = params['transformer.encoder.layer.%d.attn.qact2.act_scaling_factor' % i]
        kernel_scale = params['transformer.encoder.layer.%d.attn.proj.fc_scaling_factor' % i]
        output_scale = input_scale * kernel_scale
        QuantizeContext.qconfig_dict['block_%d_qconfig_proj' % i] = QConfig(input_scale=input_scale, kernel_scale=kernel_scale, output_scale=output_scale)

        input_scale = params['transformer.encoder.layer.%d.attn.qact3.act_scaling_factor' % i]
        output_scale = params['transformer.encoder.layer.%d.qact2.act_scaling_factor' % i]
        QuantizeContext.qconfig_dict['block_%d_qconfig_add1' % i] = QConfig(input_scale=input_scale, input_dtype='int16', output_scale=output_scale)

        input_scale = params['transformer.encoder.layer.%d.qact2.act_scaling_factor' % i]
        output_scale = params['transformer.encoder.layer.%d.norm2.norm_scaling_factor' % i]
        QuantizeContext.qconfig_dict['block_%d_qconfig_norm2' % i] = QConfig(input_scale=input_scale, output_scale=output_scale)

        input_scale = params['transformer.encoder.layer.%d.qact3.act_scaling_factor' % i]
        kernel_scale = params['transformer.encoder.layer.%d.mlp.fc1.fc_scaling_factor' % i]
        output_scale = input_scale * kernel_scale
        QuantizeContext.qconfig_dict['block_%d_qconfig_fc1' % i] = QConfig(input_scale=input_scale, kernel_scale=kernel_scale, output_scale=output_scale)

        input_scale = params['transformer.encoder.layer.%d.mlp.qact1.act_scaling_factor' % i]
        output_scale = params['transformer.encoder.layer.%d.mlp.IntGELU.act_scaling_factor' % i]
        QuantizeContext.qconfig_dict['block_%d_qconfig_gelu' % i] = QConfig(input_scale=input_scale, output_scale=output_scale, input_dtype='int8')

        input_scale = params['transformer.encoder.layer.%d.mlp.qact_gelu.act_scaling_factor' % i]
        kernel_scale = params['transformer.encoder.layer.%d.mlp.fc2.fc_scaling_factor' % i]
        output_scale = input_scale * kernel_scale
        QuantizeContext.qconfig_dict['block_%d_qconfig_fc2' % i] = QConfig(input_scale=input_scale, kernel_scale=kernel_scale, output_scale=output_scale)

        input_scale = params['transformer.encoder.layer.%d.mlp.qact2.act_scaling_factor' % i]
        output_scale = params['transformer.encoder.layer.%d.qact4.act_scaling_factor' % i]
        QuantizeContext.qconfig_dict['block_%d_qconfig_add2' % i] = QConfig(input_scale=input_scale, input_dtype='int16', output_scale=output_scale)

    # norm after blocks , input_scale from for(fainal)
    output_scale = params['transformer.encoder.norm.norm_scaling_factor']
    QuantizeContext.qconfig_dict['qconfig_norm'] = QConfig(input_scale=input_scale, output_scale=output_scale)

    # hash layer
    input_scale = params['hashlayer.qact_input.act_scaling_factor']
    kernel_scale = params['hashlayer.fc1.fc_scaling_factor']
    output_scale = input_scale * kernel_scale
    QuantizeContext.qconfig_dict['hashlayer_qconfig_fc1'] = QConfig(input_scale=input_scale, kernel_scale=kernel_scale, output_scale=output_scale)

    input_scale = params['hashlayer.qact1.act_scaling_factor']
    output_scale = params['hashlayer.IntGELU.act_scaling_factor']
    QuantizeContext.qconfig_dict['hashlayer_qconfig_gelu'] = QConfig(input_scale=input_scale, output_scale=output_scale, input_dtype='int8')

    input_scale = params['hashlayer.qact_gelu.act_scaling_factor']
    kernel_scale = params['hashlayer.fc2.fc_scaling_factor']
    output_scale = input_scale * kernel_scale
    QuantizeContext.qconfig_dict['hashlayer_qconfig_fc2'] = QConfig(input_scale=input_scale, kernel_scale=kernel_scale, output_scale=output_scale)

    input_scale = params['hashlayer.qact2.act_scaling_factor']
    output_scale = params['hashlayer.IntTanh.act_scaling_factor']
    QuantizeContext.qconfig_dict['hashlayer_qconfig_IntTanh'] = QConfig(input_scale=input_scale, output_scale=output_scale, input_dtype='int16')


if __name__ == '__main__':
    # parser = argparse.ArgumentParser(description='I-ViT convert model', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # parser.add_argument('--model-path', default='/path/to/checkpoint.pth.tar', help='saved checkpoint path in QAT (checkpoint.pth.tar)')
    # parser.add_argument('--params-path', default='/path/to/params', help='Saved parameters directory')
    # parser.add_argument('--depth', default=12, help='Depth of ViT')
    # args = parser.parse_args()
    # model = torch.load(args.model_path)
    # save_params(model, args.depth, args.params_path)

    model_path = "/path/to/checkpoint.pth.tar"
    depth = 12
    params_path = "/path/to/params"
    model = torch.load(model_path)

    save_params(model, depth, params_path)
