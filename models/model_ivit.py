import torch
import copy
import torch.nn as nn
from quantization_utils import *
from quantization_utils.layers_quant import trunc_normal_
from quantization_utils.quant_modules import QuantLinear, QuantAct, QuantConv2d, IntGELU, IntTanh, Int_mean


class IPatchEmbedding(nn.Module):
    def __init__(self, config, img_size=224, in_channels=3, norm_layer=None):
        super().__init__()
        self.patch_size = config.patches.size[0]
        assert img_size % self.patch_size == 0, "Image size must be divisible by patch size."
        self.img_size = img_size
        self.num_patches = (img_size // self.patch_size) ** 2
        self.embed_dim = config.hidden_size
        self.proj = QuantConv2d(in_channels, self.embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.pos_embeddings = nn.Parameter(torch.zeros(1, self.num_patches + 1, self.embed_dim))
        self.pos_embeddings_quant = QuantAct(16)
        self.pos_drop = nn.Dropout(p=config.transformer.dropout_rate)
        self.qact = QuantAct(16)

        self.norm_layer = norm_layer
        if self.norm_layer:
            self.qact_before_norm = QuantAct()
            self.norm = norm_layer(self.embed_dim)

    def forward(self, x, act_scaling_factor):
        x, act_scaling_factor = self.proj(x, act_scaling_factor)  # (B, n_patch, e_dim)
        x = x.flatten(2).transpose(1, 2)
        if self.norm_layer:
            x, act_scaling_factor = self.qact_before_norm(x, act_scaling_factor)
            x, act_scaling_factor = self.norm(x, act_scaling_factor)
        x, act_scaling_factor = self.qact(x, act_scaling_factor)
        batch_size = x.size(0)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)            # (batch_size, 1, embed_dim)
        x = torch.cat((cls_tokens, x), dim=1)            # (batch_size, num_patches + 1, embed_dim)
        x_pos, act_scaling_factor_pos = self.pos_embeddings_quant(self.pos_embeddings)
        x, act_scaling_factor = self.qact(x, act_scaling_factor, x_pos, act_scaling_factor_pos)
        x = self.pos_drop(x)

        return x, act_scaling_factor


class IAttention(nn.Module):
    def __init__(self, config):
        super(IAttention, self).__init__()
        self.num_heads = config.transformer.num_heads
        self.head_dim = int(config.hidden_size / self.num_heads)
        self.all_head_size = self.num_heads * self.head_dim

        self.qkv = QuantLinear(config.hidden_size, config.hidden_size * 3, bias=False)
        self.qact1 = QuantAct()
        self.matmul_1 = QuantMatMul()
        self.scale = self.head_dim ** -0.5
        self.qact_attn1 = QuantAct()
        self.int_softmax = IntSoftmax(16)
        self.attn_drop = nn.Dropout(config.transformer.attention_dropout_rate)
        self.qact2 = QuantAct()
        self.proj = QuantLinear(config.hidden_size, config.hidden_size)
        self.qact3 = QuantAct(16)
        self.proj_drop = nn.Dropout(config.transformer.dropout_rate)

    def forward(self, x, act_scaling_factor):
        batch_s, seq_l, all_head_d = x.shape
        x, act_scaling_factor = self.qkv(x, act_scaling_factor)
        x, act_scaling_factor_1 = self.qact1(x, act_scaling_factor)
        qkv = x.reshape(batch_s, seq_l, 3, self.num_heads, all_head_d // self.num_heads).permute(2, 0, 3, 1, 4)
        # (batch_size, seq_len, 3, num_heads, head_dim) --------> (3, batch_size, num_heads, seq_len, head_dim)
        q, k, v = (qkv[0], qkv[1], qkv[2])                   # q,k,v:(batch_size, num_heads, seq_len, head_dim)
        attn, act_scaling_factor = self.matmul_1(q, act_scaling_factor_1, k.transpose(-2, -1), act_scaling_factor_1)
        attn = attn * self.scale  # / math.sqrt(self.attention_head_size)
        act_scaling_factor = act_scaling_factor * self.scale
        attn, act_scaling_factor = self.qact_attn1(attn, act_scaling_factor)
        attn, act_scaling_factor = self.int_softmax(attn, act_scaling_factor)

        attn = self.attn_drop(attn)
        x, act_scaling_factor = self.matmul_2(attn, act_scaling_factor, v, act_scaling_factor_1)
        x = x.transpose(1, 2).reshape(batch_s, seq_l, all_head_d)

        x, act_scaling_factor = self.qact2(x, act_scaling_factor)
        x, act_scaling_factor = self.proj(x, act_scaling_factor)
        x, act_scaling_factor = self.qact3(x, act_scaling_factor)
        x = self.proj_drop(x)

        return x, act_scaling_factor


class IMlp(nn.Module):
    def __init__(self, config):
        super(IMlp, self).__init__()
        self.fc1 = QuantLinear(config.hidden_size, config.transformer.mlp_dim)
        self.qact1 = QuantAct()
        self.IntGELU = IntGELU()
        self.qact_gelu = QuantAct()
        self.fc2 = QuantLinear(config.transformer.mlp_dim, config.hidden_size)
        self.qact2 = QuantAct(16)
        self.drop = nn.Dropout(config.transformer.dropout_rate)

    def forward(self, x, act_scaling_factor):
        x, act_scaling_factor = self.fc1(x, act_scaling_factor)
        x, act_scaling_factor = self.qact1(x, act_scaling_factor)
        x, act_scaling_factor = self.IntGELU(x, act_scaling_factor)
        x, act_scaling_factor = self.qact_gelu(x, act_scaling_factor)
        x = self.drop(x)

        x, act_scaling_factor = self.fc2(x, act_scaling_factor)
        x, act_scaling_factor = self.qact2(x, act_scaling_factor)
        x = self.drop(x)

        #     x, act_scaling_factor = self.fc1(x, act_scaling_factor)
        #     x, act_scaling_factor = self.qact_gelu(x, act_scaling_factor)
        #     x, act_scaling_factor = self.act(x, act_scaling_factor)
        #     x, act_scaling_factor = self.qact1(x, act_scaling_factor)
        #     x = self.drop(x)
        #     x, act_scaling_factor = self.fc2(x, act_scaling_factor)
        #     x, act_scaling_factor = self.qact2(x, act_scaling_factor)
        #     x = self.drop(x)
        #     return x, act_scaling_factor

        return x, act_scaling_factor


class IBlock(nn.Module):
    # IEmbedding  ----> ( IAttention --> IntLayerNorm --> IMlp )
    def __init__(self, config):
        super(IBlock, self).__init__()
        self.norm1 = IntLayerNorm(normalized_shape=config.hidden_size)
        self.qact1 = QuantAct()
        self.attn = IAttention(config)
        self.qact2 = QuantAct(16)
        self.norm2 = IntLayerNorm(normalized_shape=config.hidden_size)
        self.qact3 = QuantAct()
        self.mlp = IMlp(config)
        self.qact4 = QuantAct(16)

    def forward(self, x_1, act_scaling_factor_1):
        x, act_scaling_factor = self.norm1(x_1, act_scaling_factor_1)
        x, act_scaling_factor = self.qact1(x, act_scaling_factor)
        x, act_scaling_factor = self.attn(x, act_scaling_factor)
        x_2, act_scaling_factor_2 = self.qact2(x, act_scaling_factor, x_1, act_scaling_factor_1)  # x = x + res

        x, act_scaling_factor = self.norm2(x_2, act_scaling_factor_2)
        x, act_scaling_factor = self.qact3(x, act_scaling_factor)
        x, act_scaling_factor = self.mlp(x, act_scaling_factor)
        x, act_scaling_factor = self.qact4(x, act_scaling_factor, x_2, act_scaling_factor_2)

        return x, act_scaling_factor

    # def load_from(self, weights, n_block):
    # 在后面def vit_base_patch16_224(pretrained=False, **kwargs)里有加载权重，所以这里应该不用对齐


class IEncoder(nn.Module):
    # IEmbedding  ---->  ( IBlock_s  ---->  IntLayerNorm )
    def __init__(self, config):
        super(IEncoder, self).__init__()
        self.layer = nn.ModuleList()
        self.norm = IntLayerNorm(normalized_shape=config.hidden_size)
        for _ in range(config.transformer.num_layers):
            layer = IBlock(config)
            self.layer.append(copy.deepcopy(layer))

    def forward(self, x, act_scaling_factor):
        for layer_block in self.layer:
            x, act_scaling_factor = layer_block(x, act_scaling_factor)
        x, act_scaling_factor = self.norm(x, act_scaling_factor)

        return x, act_scaling_factor


class ITransformer(nn.Module):
    # IEmbedding  ---->  ITransformer  ---->  Hash or Class
    def __init__(self, config):
        super(ITransformer, self).__init__()
        self.encoder = IEncoder(config)

    def forward(self, x, act_scaling_factor):
        x, act_scaling_factor = self.encoder(x, act_scaling_factor)
        return x, act_scaling_factor


class HashLayer(nn.Module):
    def __init__(self, config, hash_bit=64):
        super(HashLayer, self).__init__()

        self.drop_before_hash = nn.Dropout(config.transformer.dropout_rate)
        self.qact_input = QuantAct()
        self.fc1 = QuantLinear(config.hidden_size, config.transformer.mlp_dim)
        self.qact1 = QuantAct()
        self.IntGELU = IntGELU()
        self.qact_gelu = QuantAct()
        self.fc2 = QuantLinear(config.transformer.mlp_dim, hash_bit)
        self.qact2 = QuantAct(16)
        self.IntTanh = IntTanh()

        self.hash = nn.ModuleList([
            self.qact_input,
            self.fc1,
            self.qact1,
            self.IntGELU,
            self.qact_gelu,
            self.fc2,
            self.qact2,
            self.IntTanh,
        ])

    def forward(self, x, act_scaling_factor):
        x = self.drop_before_hash(x)
        for layer in self.hash:
            x, act_scaling_factor = layer(x, act_scaling_factor)  # # [batch_size, hash_bit]
        return x, act_scaling_factor


class IVisionTransformer(nn.Module):
    def __init__(
            self,
            config,
            img_size=224,
            num_classes=1000,
            hash_bit=64,
            use_cls_only=True,
            ):
        super(IVisionTransformer, self).__init__()
        self.num_classes = num_classes
        self.use_cls_only = use_cls_only
        self.qact_input = QuantAct()
        self.qact = QuantAct()
        self.patch_embed = IPatchEmbedding(config, img_size=img_size)
        self.transformer = ITransformer(config)

        self.hashlayer = HashLayer(config, hash_bit=hash_bit)

        self.apply(self._init_weights)  # init all modules wight

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, IntLayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        x, act_scaling_factor = self.qact_input(x)
        x, act_scaling_factor = self.patch_embed(x, act_scaling_factor)     # [batch_size, num_patches + 1, hidden_size]
        x, act_scaling_factor = self.transformer(x, act_scaling_factor)     # [batch_size, num_patches + 1, hidden_size]

        if self.use_cls_only:  # Use the CLS token for hash code generation
            y = x[:, 0]                                                     # cls token [batch_size, hidden_size]
        else:                  # Use all tokens for hash code generation
            # Aggregate all tokens (e.g., by mean pooling)
            y, act_scaling_factor = Int_mean(x, act_scaling_factor, dim=1)  # [batch_size, hidden_size]

        y, act_scaling_factor = self.hashlayer(y, act_scaling_factor)

        hashcode = y * act_scaling_factor

        return hashcode


# def vit_base_patch16_224(pretrained=False, **kwargs):
#     model = VisionTransformer(
#         patch_size=16,
#         embed_dim=768,
#         depth=12,
#         num_heads=12,
#         mlp_ratio=4,
#         qkv_bias=True,
#         norm_layer=partial(IntLayerNorm, eps=1e-6),
#         **kwargs
#     )
#     if pretrained:
#         url = "https://storage.googleapis.com/vit_models/augreg/" + \
#             "B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0--imagenet2012-steps_20k-lr_0.01-res_224.npz"
#
#         load_weights_from_npz(model, url, check_hash=True)
#     return model


# def test():
#     from utils.vit_configs import VIT_CONFIGS
#     from thop import profile, clever_format
#     from timeit import timeit
#
#     config = VIT_CONFIGS['I-ViT-B_16']
#     net = IVisionTransformer(config, hash_bit=16).cuda()
#
#     x = torch.randn(1, 3, 224, 224).cuda()
#     xi, factor_i = net.qact_input(x)
#     xp, factor_p = net.patch_embed(xi, factor_i)
#     xt, factor_t = net.transformer(xp, factor_p)
#
#     num = sum(layer.numel() for layer in net.parameters())
#     print(f'{num:,}')                                                       # 86,574,864
#
#     macs, params = profile(net, inputs=(x, ))
#     print(clever_format([macs, params], "%.3f"))                # ('0.000B', '0.000B')
#
#     N = 1
#     print("Single time:", 1000 * timeit(lambda: net(x), number=N) / N)              # 431
#     print("QuantAct", 1000 * timeit(lambda: net.qact_input(x), number=1))    # 0.468
#     print("PatchEmbedding", 1000 * timeit(lambda: net.patch_embed(xi, factor_i), number=1))   # 4.623
#     print("Transformer", 1000 * timeit(lambda: net.transformer(xp, factor_p), number=1))  # 402.313
#     print("HashLayer", 1000 * timeit(lambda: net.hashlayer(xt[:, 0], factor_t), number=1))       # 9.619
#
#
# if __name__ == '__main__':
#     test()
