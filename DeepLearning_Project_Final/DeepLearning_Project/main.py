import os
import sys
from src.mlp.mlp_tabular import run_part1
from src.cnn.cnn_vision import train_cnn
from src.rnn.rnn_seq2seq import run_rnn_part

def main():
    print("=== Projet de Fin de Module Deep Learning ===")
    
    print("\n--- Partie I : MLP pour données tabulaires ---")
    run_part1()
    
    print("\n--- Partie II : CNN et vision par ordinateur ---")
    train_cnn()
    
    print("\n--- Partie III : RNN, LSTM, GRU et Seq2Seq ---")
    run_rnn_part()
    
    print("\n=== Projet terminé avec succès ===")

if __name__ == "__main__":
    main()
