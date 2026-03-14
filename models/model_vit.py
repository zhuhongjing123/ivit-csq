import torch
import math
import copy
import logging
import torch.nn as nn
from os.path import join as pjoin
from torch.nn import Dropout, Linear, LayerNorm


logger = logging.getLogger(__name__)

ATTENTION_Q = "MultiHeadDotProductAttention_1/query"
ATTENTION_K = "MultiHeadDotProductAttention_1/key"
ATTENTION_V = "MultiHeadDotProductAttention_1/value"
ATTENTION_OUT = "MultiHeadDotProductAttention_1/out"
FC_0 = "MlpBlock_3/Dense_0"
FC_1 = "MlpBlock_3/Dense_1"
ATTENTION_NORM = "LayerNorm_0"
MLP_NORM = "LayerNorm_2"


def np2th(weights, conv=False):
    """Convert HWIO (TensorFlow) to OIHW (PyTorch)."""
    if conv:
        weights = weights.transpose([3, 2, 0, 1])  # 调整卷积权重维度
    return torch.from_numpy(weights)


class PatchEmbedding(nn.Module):
    def __init__(self, config, img_size=224, in_channels=3):
        super().__init__()
        self.patch_size = config.patches.size[0]
        assert img_size % self.patch_size == 0, "Image size must be divisible by patch size."
        self.num_patches = (img_size // self.patch_size) ** 2
        self.embed_dim = config.hidden_size
        self.projection = nn.Conv2d(in_channels, self.embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.position_embeddings = nn.Parameter(torch.zeros(1, self.num_patches + 1, self.embed_dim))
        self.dropout = nn.Dropout(config.transformer.dropout_rate)

    def forward(self, x):
        x = self.projection(x).flatten(2).transpose(1, 2)  # [batch_size, num_patches, embed_dim]
        batch_size = x.size(0)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        embeddings = x + self.position_embeddings
        embeddings = self.dropout(embeddings)
        return embeddings


class Attention(nn.Module):
    def __init__(self, config):
        super(Attention, self).__init__()
        self.num_attention_heads = config.transformer.num_heads
        self.attention_head_size = int(config.hidden_size / self.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)

        self.out = nn.Linear(config.hidden_size, config.hidden_size)
        self.attn_dropout = nn.Dropout(config.transformer.attention_dropout_rate)
        self.proj_dropout = nn.Dropout(config.transformer.dropout_rate)
        self.softmax = nn.Softmax(dim=-1)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states):
        mixed_query_layer = self.query(hidden_states)              # hidden_states: (batch_size, seq_len, hidden_size)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)  # (batch_size, num_heads, sequence_length, head_dim)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_probs = self.softmax(attention_scores)
        attention_probs = self.attn_dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        attention_output = self.out(context_layer)
        attention_output = self.proj_dropout(attention_output)

        return attention_output


class Mlp(nn.Module):
    def __init__(self, config):
        super(Mlp, self).__init__()
        self.fc1 = Linear(config.hidden_size, config.transformer.mlp_dim)
        self.act_fn = torch.nn.functional.gelu
        self.dropout = Dropout(config.transformer.dropout_rate)
        self.fc2 = Linear(config.transformer.mlp_dim, config.hidden_size)
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.normal_(self.fc2.bias, std=1e-6)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act_fn(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    def __init__(self, config):
        super(Block, self).__init__()
        self.hidden_size = config.hidden_size
        self.attention_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.ffn_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.ffn = Mlp(config)
        self.attn = Attention(config)

    def forward(self, r):
        x = self.attention_norm(r)
        x = self.attn(x)
        x = x + r

        r_2 = x
        x = self.ffn_norm(x)
        x = self.ffn(x)
        x = x + r_2
        return x

    def load_from(self, weights, n_block):  # weight 接收 pre train 文件
        ROOT = f"Transformer/encoderblock_{n_block}"
        with torch.no_grad():
            query_weight = np2th(weights[pjoin(ROOT, ATTENTION_Q, "kernel")]).view(self.hidden_size,
                                                                                   self.hidden_size).t()
            key_weight = np2th(weights[pjoin(ROOT, ATTENTION_K, "kernel")]).view(self.hidden_size, self.hidden_size).t()
            value_weight = np2th(weights[pjoin(ROOT, ATTENTION_V, "kernel")]).view(self.hidden_size,
                                                                                   self.hidden_size).t()
            out_weight = np2th(weights[pjoin(ROOT, ATTENTION_OUT, "kernel")]).view(self.hidden_size,
                                                                                   self.hidden_size).t()

            query_bias = np2th(weights[pjoin(ROOT, ATTENTION_Q, "bias")]).view(-1)
            key_bias = np2th(weights[pjoin(ROOT, ATTENTION_K, "bias")]).view(-1)
            value_bias = np2th(weights[pjoin(ROOT, ATTENTION_V, "bias")]).view(-1)
            out_bias = np2th(weights[pjoin(ROOT, ATTENTION_OUT, "bias")]).view(-1)

            self.attn.query.weight.copy_(query_weight)
            self.attn.key.weight.copy_(key_weight)
            self.attn.value.weight.copy_(value_weight)
            self.attn.out.weight.copy_(out_weight)
            self.attn.query.bias.copy_(query_bias)
            self.attn.key.bias.copy_(key_bias)
            self.attn.value.bias.copy_(value_bias)
            self.attn.out.bias.copy_(out_bias)

            mlp_weight_0 = np2th(weights[pjoin(ROOT, FC_0, "kernel")]).t()
            mlp_weight_1 = np2th(weights[pjoin(ROOT, FC_1, "kernel")]).t()
            mlp_bias_0 = np2th(weights[pjoin(ROOT, FC_0, "bias")]).t()
            mlp_bias_1 = np2th(weights[pjoin(ROOT, FC_1, "bias")]).t()

            self.ffn.fc1.weight.copy_(mlp_weight_0)
            self.ffn.fc2.weight.copy_(mlp_weight_1)
            self.ffn.fc1.bias.copy_(mlp_bias_0)
            self.ffn.fc2.bias.copy_(mlp_bias_1)

            self.attention_norm.weight.copy_(np2th(weights[pjoin(ROOT, ATTENTION_NORM, "scale")]))
            self.attention_norm.bias.copy_(np2th(weights[pjoin(ROOT, ATTENTION_NORM, "bias")]))
            self.ffn_norm.weight.copy_(np2th(weights[pjoin(ROOT, MLP_NORM, "scale")]))
            self.ffn_norm.bias.copy_(np2th(weights[pjoin(ROOT, MLP_NORM, "bias")]))


class Encoder(nn.Module):
    def __init__(self, config):
        super(Encoder, self).__init__()
        self.layer = nn.ModuleList()
        self.encoder_norm = LayerNorm(config.hidden_size, eps=1e-6)

        for _ in range(config.transformer.num_layers):
            layer = Block(config)
            self.layer.append(copy.deepcopy(layer))

    def forward(self, hidden_states):
        for layer_block in self.layer:
            hidden_states = layer_block(hidden_states)
        encoded = self.encoder_norm(hidden_states)

        return encoded


class Transformer(nn.Module):
    def __init__(self, config):
        super(Transformer, self).__init__()
        self.encoder = Encoder(config)

    def forward(self, input_ids):
        encoded = self.encoder(input_ids)
        return encoded


class VisionTransformer(nn.Module):
    def __init__(self, config, img_size=224, num_classes=1000, hash_bit=64, use_cls_only=True):
        super(VisionTransformer, self).__init__()
        self.num_classes = num_classes
        self.use_cls_only = use_cls_only

        self.patch_embed = PatchEmbedding(config, img_size=img_size)
        self.transformer = Transformer(config)

        self.hash = nn.Sequential(
            nn.Dropout(config.transformer.dropout_rate),
            nn.Linear(config.hidden_size, config.transformer.mlp_dim),
            nn.GELU(),
            nn.Linear(config.transformer.mlp_dim, hash_bit),
            nn.Tanh(),
        )

    def _init_weights(self):
        """已经删掉了分类这个功能，只初始化哈希层的权重"""
        for layer in self.hash:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, mode='fan_out')
                nn.init.normal_(layer.bias, std=1e-6)

    def forward(self, x):
        x = self.patch_embed(x)                                       # [batch_size, num_patches + 1, hidden_size]
        x = self.transformer(x)                                       # [batch_size, num_patches + 1, hidden_size]
        print(x.shape)

        if self.use_cls_only:
            # Use only the CLS token for hash code generation
            cls_token_output = x[:, 0]                                # [batch_size, hidden_size]
            hash_code = self.hash(cls_token_output)                   # [batch_size, hash_bit]
        else:
            # Use all tokens for hash code generation
            all_tokens = x                                            # [batch_size, num_patches + 1, hidden_size]
            # Aggregate all tokens (e.g., by mean pooling)
            aggregated_output = torch.mean(all_tokens, dim=1)         # [batch_size, hidden_size]
            print(aggregated_output.shape)
            hash_code = self.hash(aggregated_output)                  # [batch_size, hash_bit]

        return hash_code

    def load_from(self, weights):
        with torch.no_grad():
            self.patch_embed.projection.weight.copy_(np2th(weights["embedding/kernel"], conv=True))
            self.patch_embed.projection.bias.copy_(np2th(weights["embedding/bias"]))
            self.patch_embed.cls_token.copy_(np2th(weights["cls"]))
            self.patch_embed.position_embeddings.copy_(np2th(weights["Transformer/posembed_input/pos_embedding"]))

            for i, layer in enumerate(self.transformer.encoder.layer):
                layer.load_from(weights, n_block=i)


# def test():
#     from utils.vit_configs import VIT_CONFIGS
#     from thop import profile, clever_format
#     from timeit import timeit
#
#     config = VIT_CONFIGS['I-ViT-B_16']
#     net = VisionTransformer(config, hash_bit=16).cuda()
#
#     x = torch.randn(1, 3, 224, 224).cuda()
#     xp = net.patch_embed(x)
#     xt = net.transformer(xp)
#
#     num = sum(layer.numel() for layer in net.parameters())
#     print(f'{num:,}')  # 86,602,512
#
#     macs, params = profile(net, inputs=(x,))
#     print(clever_format([macs, params], "%.3f"))  # ('16.880G', '86.450M')
#
#     N = 1
#     print("Single time:", 1000 * timeit(lambda: net(x), number=N) / N)  # 14.923
#     print("PatchEmbedding", 1000 * timeit(lambda: net.patch_embed(x), number=1))  # 0.208
#     print("Transformer", 1000 * timeit(lambda: net.transformer(xp), number=1))      # 6.919
#     print("HashLayer", 1000 * timeit(lambda: net.hash_layer(xt[:, 0]), number=1))   # 0.151
#
#
# if __name__ == '__main__':
#     test()
