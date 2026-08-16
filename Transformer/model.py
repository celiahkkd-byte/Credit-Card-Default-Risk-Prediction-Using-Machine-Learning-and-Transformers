import torch
import torch.nn as nn


# ===== Custom Transformer Components =====
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, return_attn=False):
        B, N, C = x.shape

        q = self.q_proj(x).reshape(B, N, self.num_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).reshape(B, N, self.num_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).reshape(B, N, self.num_heads, self.d_head).transpose(1, 2)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_head ** 0.5)
        attn_weights = attn_scores.softmax(dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).reshape(B, N, C)
        out = self.out_proj(attn_output)

        if return_attn:
            return out, attn_weights
        return out


class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, return_attn=False):
        if return_attn:
            attn_out, attn_weights = self.self_attn(self.ln1(x), return_attn=True)
        else:
            attn_out = self.self_attn(self.ln1(x))
            attn_weights = None

        x = x + self.dropout(attn_out)
        ffn_out = self.ffn(self.ln2(x))
        x = x + self.dropout(ffn_out)

        if return_attn:
            return x, attn_weights
        return x


class FTTransformer(nn.Module):
    def __init__(
        self,
        vocab_sizes,
        num_cont,
        d_model=64,
        num_heads=4,
        num_layers=1,
        d_ff=128,
        dropout=0.1,
        use_cls=True,
        use_type_embedding=False,
        cont_projection='linear',
    ):
        super().__init__()
        self.use_cls = use_cls
        self.use_type_embedding = use_type_embedding
        self.d_model = d_model
        self.cont_projection = cont_projection

        num_cat = len(vocab_sizes)
        num_tokens = num_cat + num_cont

        # Categorical embeddings
        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(num_embeddings=vs, embedding_dim=d_model)
            for vs in vocab_sizes.values()
        ])

        # Continuous projections
        if cont_projection == 'linear':
            self.cont_projections = nn.ModuleList([
                nn.Linear(1, d_model) for _ in range(num_cont)
            ])
        elif cont_projection == 'mlp':
            self.cont_projections = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(1, d_model),
                    nn.GELU(),
                    nn.Linear(d_model, d_model),
                )
                for _ in range(num_cont)
            ])
        else:
            raise ValueError(
                f"Unknown cont_projection: {cont_projection}. "
                "Choose from ['linear', 'mlp']"
            )

        # Column embedding
        self.column_embedding = nn.Embedding(num_tokens, d_model)

        # Type embedding
        if use_type_embedding:
            self.type_embedding = nn.Embedding(2, d_model)
            type_ids = [0] * num_cat + [1] * num_cont
            self.register_buffer("type_ids", torch.tensor(type_ids, dtype=torch.long))

        self.embed_dropout = nn.Dropout(dropout)

        # CLS token
        if use_cls:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.normal_(self.cls_token, std=0.02)

        # Transformer encoder
        self.transformer_encoder = nn.ModuleList([
            TransformerEncoderBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

        # Final norm + classifier
        self.ln = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, x_cat, x_cont, return_attn=False):
        batch_size = x_cat.size(0)
        token_list = []

        # categorical features
        for i, emb in enumerate(self.cat_embeddings):
            token_list.append(emb(x_cat[:, i]))

        # continuous features
        for i, proj in enumerate(self.cont_projections):
            val = x_cont[:, i].unsqueeze(1)
            token_list.append(proj(val))

        tokens = torch.stack(token_list, dim=1)

        # add column embedding
        num_tokens = tokens.size(1)
        col_ids = torch.arange(num_tokens, device=tokens.device)
        tokens = tokens + self.column_embedding(col_ids)

        # add type embedding
        if self.use_type_embedding:
            tokens = tokens + self.type_embedding(self.type_ids)

        tokens = self.embed_dropout(tokens)

        # prepend CLS
        if self.use_cls:
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)
            tokens = torch.cat([cls_tokens, tokens], dim=1)

        attn_weights = [] if return_attn else None
        out = tokens

        for layer in self.transformer_encoder:
            if return_attn:
                out, attn = layer(out, return_attn=True)
                attn_weights.append(attn)
            else:
                out = layer(out)

        if self.use_cls:
            representation = out[:, 0, :]
        else:
            representation = out.mean(dim=1)

        representation = self.ln(representation)
        logits = self.classifier(representation).squeeze(-1)

        if return_attn:
            return logits, attn_weights
        return logits


def build_model(
    variant,
    vocab_sizes,
    num_cont,
    d_model=64,
    num_heads=4,
    d_ff=128,
    dropout=0.1,
    num_layers_override=None,
    cont_projection='linear',
):
    configs = {
        'B1-1': dict(num_layers=1, use_cls=False, use_type_embedding=False, cont_projection='linear'),
        'B1-2': dict(num_layers=1, use_cls=True, use_type_embedding=False, cont_projection='linear'),
        'B1-3': dict(num_layers=2, use_cls=True, use_type_embedding=False, cont_projection='linear'),
        'B1-4': dict(num_layers=2, use_cls=True, use_type_embedding=True, cont_projection='linear'),
        'B1-5': dict(num_layers=2, use_cls=True, use_type_embedding=True, cont_projection='mlp'),
        'B1-6': dict(num_layers=1, use_cls=True, use_type_embedding=True, cont_projection='mlp'), 
        }  

    if variant not in configs:
        raise ValueError(f"Unknown variant: {variant}. Choose from {list(configs.keys())}")

    cfg = configs[variant]
    num_layers = num_layers_override if num_layers_override is not None else cfg['num_layers']

    return FTTransformer(
        vocab_sizes=vocab_sizes,
        num_cont=num_cont,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        d_ff=d_ff,
        dropout=dropout,
        use_cls=cfg['use_cls'],
        use_type_embedding=cfg['use_type_embedding'],
        cont_projection=cfg['cont_projection'],
    )