import torch
import torch.nn as nn
import math

############################################
#          Componentes del Transformer     #
############################################

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # Calcula el factor de escala: equivale a 1/(10000^(2i/d_model))
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)  # para índices pares
        pe[:, 1::2] = torch.cos(position * div_term)  # para índices impares
        self.register_buffer('pe', pe.unsqueeze(0))  # Buffer no entrenable

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Suma la codificación posicional a los embeddings y aplica dropout.
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model debe ser divisible por num_heads"
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # Proyecciones para Q, K, V (estos pesos se entrenan)
        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)
        # Proyección final para combinar las cabezas
        self.Wo = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor = None):
        batch_size = q.size(0)
        # Proyección lineal y división en "num_heads"
        Q = self.Wq(q).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.Wk(k).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.Wv(v).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Producto punto, escalado y aplicación de softmax
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        # Se multiplica la atención por V y se reorganiza para concatenar las cabezas
        context = torch.matmul(attn, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
        return self.Wo(context)

class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),  # Proyección a espacio de mayor dimensión
            nn.ReLU(),                 # Activación no lineal
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),  # Regresa a la dimensión original
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None):
        x = self.norm1(x + self.attn(x, x, x, mask))
        x = self.norm2(x + self.ffn(x))
        return x

class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
    def forward(self, x: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor, tgt_mask: torch.Tensor):
        x = self.norm1(x + self.self_attn(x, x, x, tgt_mask))
        x = self.norm2(x + self.cross_attn(x, memory, memory, src_mask))
        x = self.norm3(x + self.ffn(x))
        return x

############################################
#          Clase Transformer Integrada     #
############################################

class Transformer(nn.Module):
    def __init__(self, src_vocab: dict, tgt_vocab: dict, d_model: int = 512, 
                 num_heads: int = 8, num_layers: int = 6, d_ff: int = 2048, 
                 max_seq_len: int = 5000, dropout: float = 0.1, pad_idx: int = 0):
        super().__init__()
        self.pad_idx = pad_idx
        
        src_vocab_size = len(src_vocab)
        tgt_vocab_size = len(tgt_vocab)

        # Embeddings (estos vectores se actualizan durante el entrenamiento)
        self.src_embed = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # Pilas de capas del encoder y decoder.
        self.encoder_layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.decoder_layers = nn.ModuleList([DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        
        # Capa final para proyectar la salida al espacio del vocabulario destino.
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        
        # Vocabulario: convierte palabras a índices y viceversa.
        self.vocab = src_vocab
        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        
    def forward(self, src: torch.Tensor, tgt: torch.Tensor, src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None):
        src = self.pos_enc(self.src_embed(src))
        tgt = self.pos_enc(self.tgt_embed(tgt))
        for layer in self.encoder_layers:
            src = layer(src, src_mask)
        memory = src
        for layer in self.decoder_layers:
            tgt = layer(tgt, memory, src_mask, tgt_mask)
        return self.fc_out(tgt)
    
    ############################################
    #     Métodos para Preprocesamiento       #
    ############################################
    
    def encode_sentence(self, sentence):
        """Convierte una lista de palabras en una secuencia de índices, añadiendo tokens <sos> y <eos>."""
        return [self.vocab['<sos>']] + [self.vocab[word] for word in sentence] + [self.vocab['<eos>']]
    
    def pad_sequences(self, sequences):
        """Paddear: rellenar secuencias para que todas tengan la misma longitud usando el token <pad>."""
        max_len = max(len(seq) for seq in sequences)
        padded = []
        for seq in sequences:
            # Si la secuencia es más corta que max_len, se le añaden tokens <pad>
            padded_seq = seq + [self.pad_idx] * (max_len - len(seq))
            padded.append(padded_seq)
        return torch.tensor(padded, dtype=torch.long)
    
    def prepare_data(self, data):
        """
        Recibe data como lista de pares ([palabras_src], [palabras_tgt]) y retorna
        tensores para la secuencia fuente y destino, ya paddeados.
        """
        src_encoded = [self.encode_sentence(pair[0]) for pair in data]
        tgt_encoded = [self.encode_sentence(pair[1]) for pair in data]
        src_tensor = self.pad_sequences(src_encoded)
        tgt_tensor = self.pad_sequences(tgt_encoded)
        return src_tensor, tgt_tensor
    
    ############################################
    #         Métodos de Entrenamiento         #
    ############################################
    
    def create_masks(self, src: torch.Tensor, tgt: torch.Tensor):
        # Máscara para la secuencia fuente (ignora posiciones de padding)
        src_mask = (src != self.pad_idx).unsqueeze(1).unsqueeze(2)
        # Para la secuencia destino: máscara de padding y look-ahead (máscara triangular inferior)
        tgt_pad_mask = (tgt != self.pad_idx).unsqueeze(1).unsqueeze(3)
        tgt_len = tgt.size(1)
        tgt_sub_mask = torch.tril(torch.ones(tgt_len, tgt_len, dtype=torch.bool, device=tgt.device))
        tgt_mask = tgt_pad_mask & tgt_sub_mask
        return src_mask, tgt_mask
    
    def train_model(self, data, num_epochs=50, lr=0.001, device=None):
        """
        Entrena el modelo con la data dada (lista de pares de oraciones).
        Internamente se convierte la data a tensores y se hace el ciclo de entrenamiento.
        """
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(device)
        
        src_batch, tgt_batch = self.prepare_data(data)
        src_batch = src_batch.to(device)
        tgt_batch = tgt_batch.to(device)
        
        criterion = nn.CrossEntropyLoss(ignore_index=self.pad_idx)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        
        self.train()
        for epoch in range(num_epochs):
            # En el decoder, la entrada es la secuencia sin el último token; la etiqueta es sin el primer token.
            src_mask, tgt_mask = self.create_masks(src_batch, tgt_batch[:, :-1])
            outputs = self.forward(src_batch, tgt_batch[:, :-1], src_mask, tgt_mask)
            loss = criterion(outputs.view(-1, outputs.size(-1)), tgt_batch[:, 1:].contiguous().view(-1))
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
    
    ############################################
    #           Método de Inferencia           #
    ############################################
    
    def predict(self, sentence, max_len=10, device=None):
        """
        Genera una secuencia dada una oración de entrada (lista de palabras).
        """
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.eval()
        with torch.no_grad():
            src = torch.tensor([self.encode_sentence(sentence)], dtype=torch.long).to(device)
            src_mask = (src != self.pad_idx).unsqueeze(1).unsqueeze(2)
            tgt = torch.tensor([[self.vocab['<sos>']]], dtype=torch.long).to(device)
            for _ in range(max_len):
                tgt_mask = torch.tril(torch.ones(tgt.size(1), tgt.size(1), dtype=torch.bool, device=device)).unsqueeze(0)
                output = self.forward(src, tgt, src_mask, tgt_mask)
                next_token = output.argmax(dim=-1)[:, -1].unsqueeze(1)
                tgt = torch.cat([tgt, next_token], dim=1)
                if next_token.item() == self.vocab['<eos>']:
                    break
            result_tokens = [self.inv_vocab[token.item()] for token in tgt.squeeze()]
            return ' '.join(result_tokens)

############################################
#              Ejemplo de Uso              #
############################################

if __name__ == "__main__":
    # Data simple: lista de pares ([oración fuente], [oración destino])
    data = [
        (["hola"], ["mundo"]),
        (["hello"], ["world"])
    ]
    
    vocab = {
            '<pad>': 0, '<sos>': 1, '<eos>': 2,
            'hola': 3, 'mundo': 4, 'hello': 5, 'world': 6
        }
    
    # Inicialización del modelo con vocabulario de 7 tokens (incluye <pad>, <sos> y <eos>)
    model = Transformer(
        src_vocab=vocab,
        tgt_vocab=vocab,
        d_model=64,      # Dimensión reducida para entrenamiento rápido
        num_heads=4,
        num_layers=2,
        d_ff=256,
        dropout=0.1,
        pad_idx=0
    )
    
    # Entrenamiento
    model.train_model(data, num_epochs=50, lr=0.001)
    
    # Resultado
    output_sentence = model.predict(['hola'])
    print("Predicción:", output_sentence)
