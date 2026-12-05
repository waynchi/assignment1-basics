import torch
import torch.nn.functional as F

from einops import rearrange, einsum


class Linear(torch.nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.device = device
        self.dtype = dtype

        self.weight = torch.nn.Parameter(
            torch.randn(out_features, in_features).to(dtype=dtype, device=device)
        )
        std_dev = (2 / (in_features + out_features)) ** 0.5
        torch.nn.init.trunc_normal_(self.weight, 0, std_dev, -3 * std_dev, 3 * std_dev)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # return Wx
        return einsum(
            self.weight,
            x,
            "out_dim in_dim, ... in_dim -> ... out_dim",
        )


class Embedding(torch.nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.device = device
        self.dtype = dtype

        self.weight = torch.nn.Parameter(
            torch.randn(num_embeddings, embedding_dim).to(dtype=dtype, device=device)
        )
        torch.nn.init.trunc_normal_(self.weight, 0, 1, -3, 3)

    def forward(self, token_ids: torch.Tensor):
        return self.weight[token_ids]


class RMSNorm(torch.nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.device = device
        self.dtype = dtype

        self.weight = torch.nn.Parameter(
            torch.ones(d_model).to(dtype=dtype, device=device)
        )

    def forward(self, x: torch.Tensor):
        in_dtype = x.dtype
        x = x.to(dtype=torch.float32, device=self.device)

        sum_x = einsum(x**2, "... d_model -> ...")
        denom = ((sum_x / self.d_model) + self.eps) ** 0.5

        result = einsum(x, 1 / denom, "... d_model, ... -> ... d_model")
        result = einsum(result, self.weight, "... d_model, d_model -> ... d_model")
        return result.to(in_dtype)


class SwiGLU(torch.nn.Module):
    def __init__(self, d_ff, d_model, device=None, dtype=None):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor):
        silu = self.w1.forward(x) * torch.sigmoid(self.w1.forward(x))
        inner = einsum(silu, self.w3(x), "... d_ff, ... d_ff -> ... d_ff")
        return self.w2.forward(inner)


class RoPE(torch.nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.device = device

        denom = 1 / (theta ** (torch.arange(0, d_k / 2, 1) * 2 / d_k))
        positions = torch.arange(0, self.max_seq_len)
        angles = einsum(positions, denom, "len, pairs -> len pairs")

        cos = torch.cos(angles).to(device=device)
        sines = torch.sin(angles).to(device=device)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sines", sines, persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        x_pairs = rearrange(
            x, "... seq_len (d_k_2 pair) ->  ... seq_len d_k_2 pair", pair=2
        )

        x_1 = x_pairs[..., 0]
        x_2 = x_pairs[..., 1]

        rotation_cos = self.cos[token_positions]
        rotation_sin = self.sines[token_positions]

        first = einsum(
            x_1,
            rotation_cos,
            "... seq_len d_k_2, ... seq_len d_k_2 -> ... seq_len d_k_2",
        ) - einsum(
            x_2,
            rotation_sin,
            "... seq_len d_k_2, ... seq_len d_k_2 -> ... seq_len d_k_2",
        )
        second = einsum(
            x_1,
            rotation_sin,
            "... seq_len d_k_2, ... seq_len d_k_2 -> ... seq_len d_k_2",
        ) + einsum(
            x_2,
            rotation_cos,
            "... seq_len d_k_2, ... seq_len d_k_2 -> ... seq_len d_k_2",
        )

        return rearrange(
            torch.stack([first, second], dim=-1),
            "... seq_len d_k_2 pair -> ... seq_len (d_k_2 pair)",
        )


def softmax(x: torch.Tensor, dim_i: int):
    max_dim = torch.max(x, dim=dim_i, keepdim=True)[0]
    numerator = torch.exp(x - max_dim)
    denom = torch.sum(torch.exp(x - max_dim), dim=dim_i, keepdim=True)
    return numerator / denom


def scaled_dot_product_attention(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor = None,
):
    d_k = queries.shape[-1]
    pre_softmax = (
        einsum(
            queries,
            keys,
            "... seq_len_q d_k, ... seq_len_k d_k -> ... seq_len_q seq_len_k",
        )
        / d_k**0.5
    )

    if mask is not None:
        pre_softmax = pre_softmax.masked_fill(~mask.bool(), -torch.inf)

        #  [mask == False] = -torch.inf

    return einsum(
        softmax(pre_softmax, -1),
        values,
        "... seq_len_q seq_len_k, ... seq_len_k d_v -> ... seq_len_q d_v",
    )


class MultiHeadAttention(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        theta: int,
        max_seq_len: int,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.num_heads = num_heads
        d_k = int(d_model / num_heads)
        d_v = d_k

        # number of heads * d_k x d_model
        self.q_proj = Linear(d_model, num_heads * d_k, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, num_heads * d_k, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, num_heads * d_v, device=device, dtype=dtype)
        self.output_proj = Linear(num_heads * d_v, d_model, device=device, dtype=dtype)
        self.rope = RoPE(theta, d_k, max_seq_len)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor):
        seq_len = x.shape[-2]
        mask = torch.tril(torch.ones(seq_len, seq_len))
        attn = scaled_dot_product_attention(
            self.rope(
                rearrange(
                    self.q_proj.forward(x),
                    "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k",
                    num_heads=self.num_heads,
                ),
                token_positions,
            ),
            self.rope(
                rearrange(
                    self.k_proj.forward(x),
                    "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k",
                    num_heads=self.num_heads,
                ),
                token_positions,
            ),
            rearrange(
                self.v_proj.forward(x),
                "... seq_len (num_heads d_v) -> ... num_heads seq_len d_v",
                num_heads=self.num_heads,
            ),
            mask,
        )
        return self.output_proj.forward(
            rearrange(attn, "... num_heads seq_len d_v -> ... seq_len (num_heads d_v)")
        )


class TransformerBlock(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        theta: int,
        max_seq_len: int,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.attn = MultiHeadAttention(
            d_model, num_heads, theta, max_seq_len, device=device, dtype=dtype
        )
        self.ffn = SwiGLU(d_ff, d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor):
        result = self.ln1.forward(x)
        token_positions = torch.arange(x.shape[-2]).expand(x.shape[:-1])
        result = x + self.attn.forward(result, token_positions)
        mid_result = result
        result = self.ln2.forward(result)
        result = mid_result + self.ffn.forward(result)
        return result


class Transformer(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        theta: int,
        vocab_size: int,
        context_length: int,
        num_layers: int,
        device=None,
        dtype=None,
    ):
        super().__init__()
        # Embed
        self.token_embeddings = Embedding(
            vocab_size, d_model, device=device, dtype=dtype
        )
        # Transformer Block
        self.layers = torch.nn.ModuleList(
            [
                TransformerBlock(
                    d_model,
                    num_heads,
                    d_ff,
                    theta,
                    context_length,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(num_layers)
            ]
        )
        # RMS Norm
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        # Linear
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor):
        result = self.token_embeddings.forward(x)
        for layer in self.layers:
            result = layer.forward(result)

        result = self.ln_final(result)
        result = self.lm_head(result)
        return result
