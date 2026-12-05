import math
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_IDX = 0
MAX_LENGTH = 64


# Original notebook cell 1
class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()

        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)

        self.fc_out = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):

        batch_size = query.shape[0]

        Q = self.query(query)
        K = self.key(key)
        V = self.value(value)

        # Split into multiple attention heads
        Q = Q.view(
            batch_size, -1, self.num_heads, self.head_dim
        ).transpose(1, 2)

        K = K.view(
            batch_size, -1, self.num_heads, self.head_dim
        ).transpose(1, 2)

        V = V.view(
            batch_size, -1, self.num_heads, self.head_dim
        ).transpose(1, 2)

        # Scaled dot-product attention
        scores = torch.matmul(
            Q, K.transpose(-2, -1)
        ) / math.sqrt(self.head_dim)

        if mask is not None:
            scores = scores.masked_fill(
                mask == 0, float("-inf")
            )

        attention = torch.softmax(scores, dim=-1)

        attention = self.dropout(attention)

        output = torch.matmul(attention, V)

        # Combine attention heads
        output = output.transpose(1, 2).contiguous()

        output = output.view(
            batch_size, -1, self.d_model
        )

        output = self.fc_out(output)

        return output

# Original notebook cell 3
class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()

        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)

        self.fc_out = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):

        batch_size = query.shape[0]

        Q = self.query(query)
        K = self.key(key)
        V = self.value(value)

        # Split into multiple attention heads
        Q = Q.view(
            batch_size, -1, self.num_heads, self.head_dim
        ).transpose(1, 2)

        K = K.view(
            batch_size, -1, self.num_heads, self.head_dim
        ).transpose(1, 2)

        V = V.view(
            batch_size, -1, self.num_heads, self.head_dim
        ).transpose(1, 2)

        # Scaled dot-product attention
        scores = torch.matmul(
            Q, K.transpose(-2, -1)
        ) / math.sqrt(self.head_dim)

        if mask is not None:
            scores = scores.masked_fill(
                mask == 0, float("-inf")
            )

        attention = torch.softmax(scores, dim=-1)

        attention = self.dropout(attention)

        output = torch.matmul(attention, V)

        # Combine attention heads
        output = output.transpose(1, 2).contiguous()

        output = output.view(
            batch_size, -1, self.d_model
        )

        output = self.fc_out(output)

        return output

# Original notebook cell 4
class FeedForward(nn.Module):

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()

        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        x = self.linear1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)

        return x

# Original notebook cell 5
class EncoderLayer(nn.Module):

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()

        self.self_attention = MultiHeadAttention(
            d_model, num_heads, dropout
        )

        self.feed_forward = FeedForward(
            d_model, d_ff, dropout
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):

        # Multi-Head Self-Attention
        attention_output = self.self_attention(
            x, x, x, src_mask
        )

        # Residual connection and Layer Normalization
        x = self.norm1(
            x + self.dropout(attention_output)
        )

        # Feed-Forward Network
        ff_output = self.feed_forward(x)

        # Residual connection and Layer Normalization
        x = self.norm2(
            x + self.dropout(ff_output)
        )

        return x

# Original notebook cell 6
class DecoderLayer(nn.Module):

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()

        self.self_attention = MultiHeadAttention(
            d_model, num_heads, dropout
        )

        self.cross_attention = MultiHeadAttention(
            d_model, num_heads, dropout
        )

        self.feed_forward = FeedForward(
            d_model, d_ff, dropout
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x,
        encoder_output,
        tgt_mask=None,
        src_mask=None
    ):

        # Masked self-attention
        attention_output = self.self_attention(
            x, x, x, tgt_mask
        )

        x = self.norm1(
            x + self.dropout(attention_output)
        )

        # Encoder-decoder cross-attention
        cross_output = self.cross_attention(
            x,
            encoder_output,
            encoder_output,
            src_mask
        )

        x = self.norm2(
            x + self.dropout(cross_output)
        )

        # Feed-forward network
        ff_output = self.feed_forward(x)

        x = self.norm3(
            x + self.dropout(ff_output)
        )

        return x

# Original notebook cell 7
class Transformer(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model,
        num_heads,
        d_ff,
        num_layers,
        dropout=0.1
    ):
        super().__init__()

        self.encoder = TransformerEncoder(
            vocab_size, d_model, num_heads,
            d_ff, num_layers, dropout
        )

        self.decoder = TransformerDecoder(
            vocab_size, d_model, num_heads,
            d_ff, num_layers, dropout
        )

        self.output_layer = nn.Linear(d_model, vocab_size)

    def forward(self, src, tgt):
        src_mask = create_padding_mask(src)
        tgt_mask = create_decoder_mask(tgt)

        encoder_output = self.encoder(src, src_mask)

        decoder_output = self.decoder(
            tgt,
            encoder_output,
            tgt_mask,
            src_mask
        )

        logits = self.output_layer(decoder_output)

        return logits

# Original notebook cell 8
class TransformerDecoder(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model,
        num_heads,
        d_ff,
        num_layers,
        dropout=0.1
    ):
        super().__init__()

        self.d_model = d_model

        # Target token embedding
        self.embedding = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=PAD_IDX
        )

        # Positional encoding
        self.positional_encoding = PositionalEncoding(
            d_model,
            max_len=MAX_LENGTH,
            dropout=dropout
        )

        # Stack decoder layers
        self.layers = nn.ModuleList([
            DecoderLayer(
                d_model,
                num_heads,
                d_ff,
                dropout
            )
            for _ in range(num_layers)
        ])

    def forward(
        self,
        tgt,
        encoder_output,
        tgt_mask=None,
        src_mask=None
    ):

        # Convert target token IDs into embeddings
        x = self.embedding(tgt) * math.sqrt(self.d_model)

        # Add positional information
        x = self.positional_encoding(x)

        # Pass through decoder layers
        for layer in self.layers:

            x = layer(
                x,
                encoder_output,
                tgt_mask,
                src_mask
            )

        return x

# Original notebook cell 9
class TransformerEncoder(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model,
        num_heads,
        d_ff,
        num_layers,
        dropout=0.1
    ):
        super().__init__()

        self.d_model = d_model

        # Token embedding
        self.embedding = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=PAD_IDX
        )

        # Positional encoding
        self.positional_encoding = PositionalEncoding(
            d_model,
            max_len=MAX_LENGTH,
            dropout=dropout
        )

        # Stack encoder layers
        self.layers = nn.ModuleList([
            EncoderLayer(
                d_model,
                num_heads,
                d_ff,
                dropout
            )
            for _ in range(num_layers)
        ])

    def forward(self, src, src_mask=None):

        # Convert token IDs into embeddings
        x = self.embedding(src) * math.sqrt(self.d_model)

        # Add positional information
        x = self.positional_encoding(x)

        # Pass through encoder layers
        for layer in self.layers:
            x = layer(x, src_mask)

        return x

# Original notebook cell 10
class TransformerDecoder(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model,
        num_heads,
        d_ff,
        num_layers,
        dropout=0.1
    ):
        super().__init__()

        self.d_model = d_model

        # Target token embedding
        self.embedding = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=PAD_IDX
        )

        # Positional encoding
        self.positional_encoding = PositionalEncoding(
            d_model,
            max_len=MAX_LENGTH,
            dropout=dropout
        )

        # Stack decoder layers
        self.layers = nn.ModuleList([
            DecoderLayer(
                d_model,
                num_heads,
                d_ff,
                dropout
            )
            for _ in range(num_layers)
        ])

    def forward(
        self,
        tgt,
        encoder_output,
        tgt_mask=None,
        src_mask=None
    ):

        # Convert target token IDs into embeddings
        x = self.embedding(tgt) * math.sqrt(self.d_model)

        # Add positional information
        x = self.positional_encoding(x)

        # Pass through decoder layers
        for layer in self.layers:

            x = layer(
                x,
                encoder_output,
                tgt_mask,
                src_mask
            )

        return x

# Original notebook cell 11
class Transformer(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model,
        num_heads,
        d_ff,
        num_layers,
        dropout=0.1
    ):
        super().__init__()

        self.encoder = TransformerEncoder(
            vocab_size, d_model, num_heads,
            d_ff, num_layers, dropout
        )

        self.decoder = TransformerDecoder(
            vocab_size, d_model, num_heads,
            d_ff, num_layers, dropout
        )

        self.output_layer = nn.Linear(d_model, vocab_size)

    def forward(self, src, tgt):
        src_mask = create_padding_mask(src)
        tgt_mask = create_decoder_mask(tgt)

        encoder_output = self.encoder(src, src_mask)

        decoder_output = self.decoder(
            tgt,
            encoder_output,
            tgt_mask,
            src_mask
        )

        logits = self.output_layer(decoder_output)

        return logits

# Original notebook cell 13
class LinformerAttention(nn.Module):

    def __init__(
        self,
        d_model,
        num_heads,
        max_len=64,
        k=32,
        dropout=0.1
    ):
        super().__init__()

        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.k = k

        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)

        self.E = nn.Linear(max_len, k, bias=False)
        self.F = nn.Linear(max_len, k, bias=False)

        self.fc_out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):

        batch_size, query_len, _ = query.shape
        key_len = key.shape[1]

        Q = self.query(query)
        K = self.key(key)
        V = self.value(value)

        Q = Q.view(
            batch_size, query_len,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        K = K.view(
            batch_size, key_len,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        V = V.view(
            batch_size, key_len,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        # Project keys and values along the sequence dimension
        K = self.E(K.transpose(-2, -1)).transpose(-2, -1)
        V = self.F(V.transpose(-2, -1)).transpose(-2, -1)

        scores = torch.matmul(
            Q, K.transpose(-2, -1)
        ) / math.sqrt(self.head_dim)

        attention = torch.softmax(scores, dim=-1)
        attention = self.dropout(attention)

        output = torch.matmul(attention, V)

        output = output.transpose(1, 2).contiguous()

        output = output.view(
            batch_size, query_len, self.d_model
        )

        return self.fc_out(output)

# Original notebook cell 14
class LinformerTransformer(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model,
        num_heads,
        d_ff,
        num_layers,
        max_len=64,
        k=32,
        dropout=0.1
    ):
        super().__init__()

        self.encoder = LinformerEncoder(
            vocab_size,
            d_model,
            num_heads,
            d_ff,
            num_layers,
            max_len,
            k,
            dropout
        )

        self.decoder = TransformerDecoder(
            vocab_size,
            d_model,
            num_heads,
            d_ff,
            num_layers,
            dropout
        )

        self.output_layer = nn.Linear(
            d_model, vocab_size
        )

    def forward(self, src, tgt):

        src_mask = create_padding_mask(src)
        tgt_mask = create_decoder_mask(tgt)

        encoder_output = self.encoder(
            src, src_mask
        )

        decoder_output = self.decoder(
            tgt,
            encoder_output,
            tgt_mask,
            src_mask
        )

        logits = self.output_layer(decoder_output)

        return logits

# Original notebook cell 15
class GatedFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()

        self.linear_gate = nn.Linear(d_model, d_ff)
        self.linear_value = nn.Linear(d_model, d_ff)
        self.linear_out = nn.Linear(d_ff, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        gate = torch.sigmoid(self.linear_gate(x))
        value = self.linear_value(x)

        x = gate * value
        x = self.dropout(x)
        x = self.linear_out(x)

        return x

# Original notebook cell 16
class GatedEncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()

        self.self_attention = MultiHeadAttention(
            d_model, num_heads, dropout
        )

        self.feed_forward = GatedFeedForward(
            d_model, d_ff, dropout
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):

        attention_output = self.self_attention(
            x, x, x, src_mask
        )

        x = self.norm1(x + self.dropout(attention_output))

        ff_output = self.feed_forward(x)

        x = self.norm2(x + self.dropout(ff_output))

        return x

# Original notebook cell 17
class GatedDecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()

        self.self_attention = MultiHeadAttention(
            d_model, num_heads, dropout
        )

        self.cross_attention = MultiHeadAttention(
            d_model, num_heads, dropout
        )

        self.feed_forward = GatedFeedForward(
            d_model, d_ff, dropout
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, encoder_output, tgt_mask=None, src_mask=None):

        attention_output = self.self_attention(
            x, x, x, tgt_mask
        )
        x = self.norm1(x + self.dropout(attention_output))

        cross_output = self.cross_attention(
            x, encoder_output, encoder_output, src_mask
        )
        x = self.norm2(x + self.dropout(cross_output))

        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))

        return x

# Original notebook cell 19
class GatedEncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()

        self.self_attention = MultiHeadAttention(
            d_model, num_heads, dropout
        )

        self.feed_forward = GatedFeedForward(
            d_model, d_ff, dropout
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):

        attention_output = self.self_attention(
            x, x, x, src_mask
        )

        x = self.norm1(x + self.dropout(attention_output))

        ff_output = self.feed_forward(x)

        x = self.norm2(x + self.dropout(ff_output))

        return x

# Original notebook cell 21
class GatedTransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads,
                 d_ff, num_layers, dropout=0.1):
        super().__init__()

        self.d_model = d_model

        self.embedding = nn.Embedding(
            vocab_size, d_model, padding_idx=PAD_IDX
        )

        self.positional_encoding = PositionalEncoding(
            d_model, max_len=MAX_LENGTH, dropout=dropout
        )

        self.layers = nn.ModuleList([
            GatedEncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, src, src_mask=None):

        x = self.embedding(src) * math.sqrt(self.d_model)
        x = self.positional_encoding(x)

        for layer in self.layers:
            x = layer(x, src_mask)

        return x

# Original notebook cell 22
class GatedTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads,
                 d_ff, num_layers, dropout=0.1):
        super().__init__()

        self.encoder = GatedTransformerEncoder(
            vocab_size, d_model, num_heads,
            d_ff, num_layers, dropout
        )

        self.decoder = GatedTransformerDecoder(
            vocab_size, d_model, num_heads,
            d_ff, num_layers, dropout
        )

        self.output_layer = nn.Linear(d_model, vocab_size)

    def forward(self, src, tgt):

        src_mask = create_padding_mask(src)
        tgt_mask = create_decoder_mask(tgt)

        encoder_output = self.encoder(src, src_mask)

        decoder_output = self.decoder(
            tgt,
            encoder_output,
            tgt_mask,
            src_mask
        )

        return self.output_layer(decoder_output)

# Original notebook cell 23
class PreLNTransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads,
                 d_ff, num_layers, dropout=0.1):
        super().__init__()

        self.d_model = d_model

        self.embedding = nn.Embedding(
            vocab_size, d_model, padding_idx=PAD_IDX
        )

        self.positional_encoding = PositionalEncoding(
            d_model, max_len=MAX_LENGTH, dropout=dropout
        )

        self.layers = nn.ModuleList([
            PreLNEncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, src, src_mask=None):

        x = self.embedding(src) * math.sqrt(self.d_model)
        x = self.positional_encoding(x)

        for layer in self.layers:
            x = layer(x, src_mask)

        x = self.final_norm(x)

        return x

# Original notebook cell 24
class PreLNTransformerDecoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads,
                 d_ff, num_layers, dropout=0.1):
        super().__init__()

        self.d_model = d_model

        self.embedding = nn.Embedding(
            vocab_size, d_model, padding_idx=PAD_IDX
        )

        self.positional_encoding = PositionalEncoding(
            d_model, max_len=MAX_LENGTH, dropout=dropout
        )

        self.layers = nn.ModuleList([
            PreLNDecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, tgt, encoder_output,
                tgt_mask=None, src_mask=None):

        x = self.embedding(tgt) * math.sqrt(self.d_model)
        x = self.positional_encoding(x)

        for layer in self.layers:
            x = layer(x, encoder_output, tgt_mask, src_mask)

        x = self.final_norm(x)

        return x

# Original notebook cell 25
class PreLNTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads,
                 d_ff, num_layers, dropout=0.1):
        super().__init__()

        self.encoder = PreLNTransformerEncoder(
            vocab_size, d_model, num_heads,
            d_ff, num_layers, dropout
        )

        self.decoder = PreLNTransformerDecoder(
            vocab_size, d_model, num_heads,
            d_ff, num_layers, dropout
        )

        self.output_layer = nn.Linear(d_model, vocab_size)

    def forward(self, src, tgt):

        src_mask = create_padding_mask(src)
        tgt_mask = create_decoder_mask(tgt)

        encoder_output = self.encoder(src, src_mask)

        decoder_output = self.decoder(
            tgt,
            encoder_output,
            tgt_mask,
            src_mask
        )

        return self.output_layer(decoder_output)

# Original notebook cell 26
class LinformerAttention(nn.Module):

    def __init__(
        self,
        d_model,
        num_heads,
        max_len=64,
        k=32,
        dropout=0.1
    ):
        super().__init__()

        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.k = k

        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)

        self.E = nn.Linear(max_len, k, bias=False)
        self.F = nn.Linear(max_len, k, bias=False)

        self.fc_out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):

        batch_size, query_len, _ = query.shape
        key_len = key.shape[1]

        Q = self.query(query)
        K = self.key(key)
        V = self.value(value)

        Q = Q.view(
            batch_size, query_len,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        K = K.view(
            batch_size, key_len,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        V = V.view(
            batch_size, key_len,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        # Project keys and values along the sequence dimension
        K = self.E(K.transpose(-2, -1)).transpose(-2, -1)
        V = self.F(V.transpose(-2, -1)).transpose(-2, -1)

        scores = torch.matmul(
            Q, K.transpose(-2, -1)
        ) / math.sqrt(self.head_dim)

        attention = torch.softmax(scores, dim=-1)
        attention = self.dropout(attention)

        output = torch.matmul(attention, V)

        output = output.transpose(1, 2).contiguous()

        output = output.view(
            batch_size, query_len, self.d_model
        )

        return self.fc_out(output)

# Original notebook cell 27
class GatedFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()

        self.linear_gate = nn.Linear(d_model, d_ff)
        self.linear_value = nn.Linear(d_model, d_ff)
        self.linear_out = nn.Linear(d_ff, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        gate = torch.sigmoid(self.linear_gate(x))
        value = self.linear_value(x)

        x = gate * value
        x = self.dropout(x)
        x = self.linear_out(x)

        return x

# Original notebook cell 28
class ImprovedEncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff,
                 max_len=64, k=32, dropout=0.1):
        super().__init__()

        self.self_attention = LinformerAttention(
            d_model, num_heads, max_len, k, dropout
        )

        self.feed_forward = GatedFeedForward(
            d_model, d_ff, dropout
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):

        # Pre-LN before Linformer attention
        normalized_x = self.norm1(x)

        attention_output = self.self_attention(
            normalized_x,
            normalized_x,
            normalized_x,
            src_mask
        )

        x = x + self.dropout(attention_output)

        # Pre-LN before gated feed-forward network
        normalized_x = self.norm2(x)

        ff_output = self.feed_forward(normalized_x)

        x = x + self.dropout(ff_output)

        return x

# Original notebook cell 30
class ImprovedTransformerEncoder(nn.Module):
    def __init__(self, num_layers, d_model, num_heads, d_ff, dropout, k):
        super().__init__()

        self.layers = nn.ModuleList([
            ImprovedEncoderLayer(d_model, num_heads, d_ff, dropout, k)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)

        return self.norm(x)

# Original notebook cell 31
class ImprovedTransformerDecoder(nn.Module):
    def __init__(self, num_layers, d_model, num_heads, d_ff, dropout):
        super().__init__()

        self.layers = nn.ModuleList([
            ImprovedDecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)

        return self.norm(x)

# Original notebook cell 37
class ImprovedDecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()

        self.self_attention = MultiHeadAttention(
            d_model, num_heads, dropout
        )

        self.cross_attention = MultiHeadAttention(
            d_model, num_heads, dropout
        )

        self.feed_forward = GatedFeedForward(
            d_model, d_ff, dropout
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):

        # Pre-LN masked self-attention
        norm_x = self.norm1(x)
        attention_output = self.self_attention(
            norm_x, norm_x, norm_x, tgt_mask
        )
        x = x + self.dropout(attention_output)

        # Pre-LN cross-attention
        norm_x = self.norm2(x)
        attention_output = self.cross_attention(
            norm_x, encoder_output, encoder_output, src_mask
        )
        x = x + self.dropout(attention_output)

        # Pre-LN gated feed-forward
        norm_x = self.norm3(x)
        ff_output = self.feed_forward(norm_x)
        x = x + self.dropout(ff_output)

        return x


print("ImprovedDecoderLayer created successfully!")

# Original notebook cell 41
class ImprovedTransformer(nn.Module):
    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        d_model=256,
        num_heads=8,
        d_ff=512,
        num_layers=3,
        dropout=0.1,
        max_len=64,
        k=32
    ):
        super().__init__()

        self.encoder_embedding = nn.Embedding(
            src_vocab_size, d_model
        )
        self.decoder_embedding = nn.Embedding(
            tgt_vocab_size, d_model
        )

        self.positional_encoding = PositionalEncoding(
            d_model, max_len, dropout
        )

        self.encoder = ImprovedTransformerEncoder(
            num_layers, d_model, num_heads,
            d_ff, dropout, k
        )

        self.decoder = ImprovedTransformerDecoder(
            num_layers, d_model, num_heads,
            d_ff, dropout
        )

        self.output_layer = nn.Linear(d_model, tgt_vocab_size)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):

        src_embedded = self.positional_encoding(
            self.encoder_embedding(src)
        )

        tgt_embedded = self.positional_encoding(
            self.decoder_embedding(tgt)
        )

        encoder_output = self.encoder(src_embedded, src_mask)

        decoder_output = self.decoder(
            tgt_embedded,
            encoder_output,
            src_mask,
            tgt_mask
        )

        return self.output_layer(decoder_output)


print("ImprovedTransformer created successfully!")

# Original notebook cell 43
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()

        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)

        position = torch.arange(
            0, max_len, dtype=torch.float
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


print("PositionalEncoding restored successfully!")

# Original notebook cell 45
class ImprovedTransformerEncoder(nn.Module):
    def __init__(self, num_layers, d_model, num_heads,
                 d_ff, dropout, k, max_len=64):
        super().__init__()

        self.layers = nn.ModuleList([
            ImprovedEncoderLayer(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                max_len=max_len,
                k=k,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)

        return self.norm(x)


print("ImprovedTransformerEncoder corrected successfully!")

# Original notebook cell 71
class LinformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff,
                 num_layers, max_len=64, k=32, dropout=0.1):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(
            d_model, max_len, dropout
        )

        self.layers = nn.ModuleList([
            nn.ModuleList([
                LinformerAttention(
                    d_model, num_heads, max_len, k, dropout
                ),
                FeedForward(d_model, d_ff, dropout)
            ])
            for _ in range(num_layers)
        ])

        self.norms = nn.ModuleList([
            nn.LayerNorm(d_model) for _ in range(num_layers * 2)
        ])

    def forward(self, src):
        x = self.embedding(src)
        x = self.positional_encoding(x)

        for i, (attention, feed_forward) in enumerate(self.layers):
            residual = x
            x = self.norms[2*i](x)
            x = residual + attention(x, x, x)

            residual = x
            x = self.norms[2*i+1](x)
            x = residual + feed_forward(x)

        return x


class LinformerDecoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff,
                 num_layers, dropout=0.1):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(
            d_model, MAX_LENGTH, dropout
        )

        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, tgt, encoder_output):
        x = self.embedding(tgt)
        x = self.positional_encoding(x)

        for layer in self.layers:
            x = layer(x, encoder_output)

        return x

# Original notebook cell 74
class GatedTransformerDecoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff,
                 num_layers, dropout=0.1):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(
            d_model, MAX_LENGTH, dropout
        )

        self.layers = nn.ModuleList([
            GatedDecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        self.output_norm = nn.LayerNorm(d_model)

    def forward(self, tgt, encoder_output):
        x = self.embedding(tgt)
        x = self.positional_encoding(x)

        for layer in self.layers:
            x = layer(x, encoder_output)

        return self.output_norm(x)

# Original notebook cell 78
class PreLNEncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()

        self.self_attention = MultiHeadAttention(
            d_model, num_heads, dropout
        )
        self.feed_forward = FeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        norm_x = self.norm1(x)
        attention = self.self_attention(norm_x, norm_x, norm_x)
        x = x + self.dropout(attention)

        norm_x = self.norm2(x)
        ff_output = self.feed_forward(norm_x)
        x = x + self.dropout(ff_output)

        return x


class PreLNDecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()

        self.self_attention = MultiHeadAttention(
            d_model, num_heads, dropout
        )
        self.cross_attention = MultiHeadAttention(
            d_model, num_heads, dropout
        )
        self.feed_forward = FeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, encoder_output):
        norm_x = self.norm1(x)
        attention = self.self_attention(norm_x, norm_x, norm_x)
        x = x + self.dropout(attention)

        norm_x = self.norm2(x)
        attention = self.cross_attention(
            norm_x, encoder_output, encoder_output
        )
        x = x + self.dropout(attention)

        norm_x = self.norm3(x)
        ff_output = self.feed_forward(norm_x)
        x = x + self.dropout(ff_output)

        return x

# Original notebook cell 80
def create_padding_mask(seq):
    return (seq != PAD_IDX).unsqueeze(1).unsqueeze(2)

# Original notebook cell 81
def create_padding_mask(seq):
    return (seq != PAD_IDX).unsqueeze(1).unsqueeze(2)

# Original notebook cell 83
def create_decoder_mask(seq):
    batch_size, seq_len = seq.size()

    padding_mask = create_padding_mask(seq)

    causal_mask = torch.tril(
        torch.ones(
            (seq_len, seq_len),
            device=seq.device
        )
    ).bool()

    causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)

    return padding_mask & causal_mask

# Original notebook cell 84
def create_decoder_mask(seq):
    batch_size, seq_len = seq.size()

    padding_mask = create_padding_mask(seq)

    causal_mask = torch.tril(
        torch.ones(
            (seq_len, seq_len),
            device=seq.device
        )
    ).bool()

    causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)

    return padding_mask & causal_mask

# Original notebook cell 86
# 1. Update LinformerEncoder
def linformer_encoder_forward(self, src, src_mask=None):
    x = self.embedding(src)
    x = self.positional_encoding(x)

    for i, (attention, feed_forward) in enumerate(self.layers):
        residual = x
        x = self.norms[2*i](x)
        x = residual + attention(x, x, x)

        residual = x
        x = self.norms[2*i+1](x)
        x = residual + feed_forward(x)

    return x

LinformerEncoder.forward = linformer_encoder_forward


# 2. Update GatedTransformerDecoder
def gated_decoder_forward(self, tgt, encoder_output,
                           src_mask=None, tgt_mask=None):
    x = self.embedding(tgt)
    x = self.positional_encoding(x)

    for layer in self.layers:
        x = layer(x, encoder_output)

    return self.output_norm(x)

GatedTransformerDecoder.forward = gated_decoder_forward


# 3. Update PreLNEncoderLayer
def preln_encoder_forward(self, x, mask=None):
    norm_x = self.norm1(x)
    attention = self.self_attention(norm_x, norm_x, norm_x, mask)
    x = x + self.dropout(attention)

    norm_x = self.norm2(x)
    ff_output = self.feed_forward(norm_x)
    x = x + self.dropout(ff_output)

    return x

PreLNEncoderLayer.forward = preln_encoder_forward

print("Three forward methods updated successfully.")

# Original notebook cell 88
def preln_decoder_forward(self, x, encoder_output,
                          src_mask=None, tgt_mask=None):

    norm_x = self.norm1(x)

    attention = self.self_attention(
        norm_x, norm_x, norm_x, tgt_mask
    )
    x = x + self.dropout(attention)

    norm_x = self.norm2(x)

    attention = self.cross_attention(
        norm_x, encoder_output, encoder_output, src_mask
    )
    x = x + self.dropout(attention)

    norm_x = self.norm3(x)

    ff_output = self.feed_forward(norm_x)
    x = x + self.dropout(ff_output)

    return x


PreLNDecoderLayer.forward = preln_decoder_forward

print("PreLNDecoderLayer updated successfully.")

# Original notebook cell 92
def corrected_preln_decoder_forward(
    self, tgt, encoder_output, tgt_mask=None, src_mask=None
):
    x = self.embedding(tgt)
    x = self.positional_encoding(x)

    for layer in self.layers:
        x = layer(
            x,
            encoder_output,
            src_mask=src_mask,
            tgt_mask=tgt_mask
        )

    return self.final_norm(x)


PreLNTransformerDecoder.forward = corrected_preln_decoder_forward

print("Pre-LN decoder mask handling corrected.")

# Original notebook cell 98
# Fix Linformer encoder mask handling
def linformer_encoder_forward(self, src, src_mask=None):
    x = self.embedding(src)
    x = self.positional_encoding(x)

    for i, (attention, feed_forward) in enumerate(self.layers):
        residual = x
        x = self.norms[2*i](x)

        x = residual + attention(
            x, x, x, src_mask
        )

        residual = x
        x = self.norms[2*i+1](x)
        x = residual + feed_forward(x)

    return x


LinformerEncoder.forward = linformer_encoder_forward


# Fix Gated decoder mask handling
def gated_decoder_forward(
    self, tgt, encoder_output, src_mask=None, tgt_mask=None
):
    x = self.embedding(tgt)
    x = self.positional_encoding(x)

    for layer in self.layers:
        x = layer(
            x,
            encoder_output,
            tgt_mask=tgt_mask,
            src_mask=src_mask
        )

    return self.output_norm(x)


GatedTransformerDecoder.forward = gated_decoder_forward

print("Linformer and Gated mask handling updated.")

# Original notebook cell 101
def gated_decoder_forward(
    self, tgt, encoder_output, tgt_mask=None, src_mask=None
):
    x = self.embedding(tgt)
    x = self.positional_encoding(x)

    for layer in self.layers:
        x = layer(
            x,
            encoder_output,
            tgt_mask=tgt_mask,
            src_mask=src_mask
        )

    return self.output_norm(x)


GatedTransformerDecoder.forward = gated_decoder_forward

print("Gated decoder mask order corrected.")
