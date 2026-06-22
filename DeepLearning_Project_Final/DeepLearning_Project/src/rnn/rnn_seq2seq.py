import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import time
import os

def get_device():
    if torch.cuda.is_available(): return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")

class RNNLanguageModel(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size):
        super(RNNLanguageModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.RNN(embed_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)
    
    def forward(self, x, hidden=None):
        x = self.embedding(x)
        out, hidden = self.rnn(x, hidden)
        out = self.fc(out)
        return out, hidden

class LSTMLanguageModel(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size):
        super(LSTMLanguageModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)
    
    def forward(self, x, hidden=None):
        x = self.embedding(x)
        out, hidden = self.lstm(x, hidden)
        out = self.fc(out)
        return out, hidden

class GRULanguageModel(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size):
        super(GRULanguageModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.gru = nn.GRU(embed_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)
    
    def forward(self, x, hidden=None):
        x = self.embedding(x)
        out, hidden = self.gru(x, hidden)
        out = self.fc(out)
        return out, hidden

# Simplified Seq2Seq for demonstration
class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hid_dim):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim, hid_dim)
        
    def forward(self, src):
        embedded = self.embedding(src)
        outputs, hidden = self.rnn(embedded)
        return hidden

class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hid_dim):
        super().__init__()
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim, hid_dim)
        self.fc_out = nn.Linear(hid_dim, output_dim)
        
    def forward(self, input, hidden):
        input = input.unsqueeze(0)
        embedded = self.embedding(input)
        output, hidden = self.rnn(embedded, hidden)
        prediction = self.fc_out(output.squeeze(0))
        return prediction, hidden

def run_rnn_part():
    device = get_device()
    vocab_size = 100
    embed_size = 32
    hidden_size = 64
    
    # Dummy data for demonstration
    src = torch.randint(0, vocab_size, (32, 10)).to(device)
    
    # RNN
    rnn_model = RNNLanguageModel(vocab_size, embed_size, hidden_size).to(device)
    out, _ = rnn_model(src)
    print(f"RNN Output shape: {out.shape}")
    
    # LSTM
    lstm_model = LSTMLanguageModel(vocab_size, embed_size, hidden_size).to(device)
    out, _ = lstm_model(src)
    print(f"LSTM Output shape: {out.shape}")
    
    # GRU
    gru_model = GRULanguageModel(vocab_size, embed_size, hidden_size).to(device)
    out, _ = gru_model(src)
    print(f"GRU Output shape: {out.shape}")
    
    # Seq2Seq
    enc = Encoder(vocab_size, embed_size, hidden_size).to(device)
    dec = Decoder(vocab_size, embed_size, hidden_size).to(device)
    
    # Save models
    torch.save(rnn_model.state_dict(), 'DeepLearning_Project/models/rnn_model.pth')
    torch.save(lstm_model.state_dict(), 'DeepLearning_Project/models/lstm_model.pth')
    torch.save(gru_model.state_dict(), 'DeepLearning_Project/models/gru_model.pth')
    
    print("Part III completed successfully.")

if __name__ == "__main__":
    run_rnn_part()
