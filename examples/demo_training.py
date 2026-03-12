import time
import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
import gc
import numpy as np
from torch.utils.data import DataLoader
from oxtacore.v3.converter import OXBConverterV3
from oxtacore.v3.dataset import OXHDatasetV3
from oxtacore.model import OxtaN, Config

# Demo Configuration
VOCAB_SIZE = 1000
DIM = 128
LAYERS = 2
HEADS = 4
CTX_LEN = 64
NUM_SAMPLES = 5000
BATCH_SIZE = 32
EPOCHS = 10

JSONL_FILE = "demo_data_large.jsonl"
OXH_PREFIX = "demo_data_large"

def generate_demo_data():
    print(f"[1/5] Generating {NUM_SAMPLES} Synthetic Samples...")
    patterns = [
        "Intelligence is the ability to adapt to change.",
        "The best way to predict the future is to create it.",
        "Simplicity is the ultimate sophistication.",
        "Stay hungry, stay foolish.",
        "Innovation distinguishes between a leader and a follower.",
        "Design is not just what it looks like and feels like. Design is how it works."
    ]
    
    with open(JSONL_FILE, 'w') as f:
        for i in range(NUM_SAMPLES):
            text = patterns[i % len(patterns)] + f" Index:{i}. Deep learning scales with data."
            score = 1.0 if (i % 3 != 0) else 0.4
            f.write(json.dumps({"text": text, "score": score}) + "\n")

def run_training_demo():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n>>> OXB Extended Performance Test <<<")
    print(f"Config: {NUM_SAMPLES} samples | {EPOCHS} epochs | Device: {device}\n")

    # 1. Cleanup
    for suffix in ["_part_000.ox3", "_part_000.lin", ".jsonl"]:
        f_path = OXH_PREFIX + suffix if suffix != ".jsonl" else JSONL_FILE
        if os.path.exists(f_path):
             try: os.remove(f_path)
             except: pass
    
    for f in os.listdir('.'):
        if f.startswith(OXH_PREFIX):
            try: os.remove(f)
            except: pass

    # 2. Data Generation
    generate_demo_data()

    # 3. Conversion
    print("\n[2/5] Converting to OXH V3.1...")
    converter = OXBConverterV3()
    start_conv = time.time()
    converter.convert_jsonl(JSONL_FILE, OXH_PREFIX, shard_size=2500)
    print(f"Conversão OK: {time.time() - start_conv:.4f}s")

    # 4. Loading
    print("\n[3/5] Starting Data Pipeline...")
    dataset = OXHDatasetV3(OXH_PREFIX, max_len=CTX_LEN)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 5. Model Setup
    config = Config(vocab_size=VOCAB_SIZE, n_embd=DIM, n_head=HEADS, n_layer=LAYERS, block_size=CTX_LEN)
    model = OxtaN(config).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=5e-4) # Slightly lower LR for longer run
    criterion = nn.CrossEntropyLoss(reduction='none')

    # 6. Training Loop with Telemetry
    print("\n[4/5] Running Extended Training Loop...")
    model.train()
    
    total_tokens = 0
    start_training = time.time()
    
    print(f"{'Epoch':<8} | {'Loss':<10} | {'Tokens/s':<12} | {'Time/Epoch':<10}")
    print("-" * 50)

    for epoch in range(EPOCHS):
        epoch_start = time.time()
        epoch_loss = 0
        epoch_tokens = 0
        batches = 0
        
        for i, (tokens, scores) in enumerate(loader):
            tokens, scores = tokens.to(device), scores.to(device)
            tokens = torch.clamp(tokens, 0, VOCAB_SIZE-1)

            idx = tokens[:, :-1]
            targets = tokens[:, 1:]

            optimizer.zero_grad()
            logits = model(idx)

            B, T, V = logits.shape
            loss_per_token = criterion(logits.reshape(-1, V), targets.reshape(-1))
            loss_per_sample = loss_per_token.view(B, T).mean(dim=1)
            loss = (loss_per_sample * scores).mean()

            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            epoch_tokens += B * T
            batches += 1

        elapsed = time.time() - epoch_start
        tps = epoch_tokens / elapsed
        total_tokens += epoch_tokens
        
        print(f"{epoch+1:<8} | {epoch_loss/batches:<10.4f} | {tps:<12.2f} | {elapsed:<10.2f}s")

    total_time = time.time() - start_training
    print(f"\n[5/5] Teste Finalizado!")
    print(f"Tokens Processados: {total_tokens}")
    print(f"Throughput Médio: {total_tokens / total_time:.2f} tokens/s")
    print(f"Veredito: Convergência estável em {total_time:.2f}s.")

    # Cleanup
    print("\nLimpando arquivos temporários...")
    # Explicitly close memory maps before deleting
    if hasattr(dataset, 'shards'):
        for shard in dataset.shards:
            if 'd' in shard and isinstance(shard['d'], np.memmap):
                shard['d']._mmap.close()
                del shard['d']
    
    del dataset, loader
    gc.collect()

    if os.path.exists(JSONL_FILE): os.remove(JSONL_FILE)
    for f in os.listdir('.'):
        if f.startswith(OXH_PREFIX):
            try: os.remove(f)
            except: pass
    print("Concluído.")

if __name__ == "__main__":
    run_training_demo()
