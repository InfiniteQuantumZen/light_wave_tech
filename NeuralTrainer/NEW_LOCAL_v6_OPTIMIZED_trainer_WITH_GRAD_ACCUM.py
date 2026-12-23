# 2026-11-12 FIXED VERSION
# Training code worked as it should but resuming didn't as expected.
# By using Gemini 4 Hydrogen, then issues are now fixed.

# conda create -n llm-trainer python=3.9.12
# conda activate llm-trainer
# conda install pytorch torchvision torchaudio pytorch-cuda=12.4 -c pytorch -c nvidia
# python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
#_____________________________________________________________________________________

# python NEW_LOCAL_v6_OPTIMIZED_trainer_WITH_GRAD_ACCUM.py --input_file FINAL_TRAINING_dataset_0-120k.txt --epochs 100 --batch_size 512 --embed_size 1024 --seq_length 1024 --patch_size 16 --resume model_v5_058.pth --checkpoint model_v5_continued.pth --checkpoint_interval 1 --val_split 0.1 --val_every 1 --early_stop 10 --seed 123 --grad_accum 2

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import random_split
import argparse
import os
import math
import time
import random
import numpy as np

# Enable TF32 for massive speedup on modern GPUs
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

def get_clean_state_dict(model):
    return model._orig_mod.state_dict() if hasattr(model, '_orig_mod') else model.state_dict()

def strip_orig_mod_prefix(state_dict):
    return {
        (k[len('_orig_mod.'):] if k.startswith('_orig_mod.') else k): v
        for k, v in state_dict.items()
    }

class EarlyStopping:
    def __init__(self, patience=7, delta=0.0, path='best_model.pth', best=None, counter=0):
        self.patience = patience
        self.delta = delta
        self.path = path
        self.best = best
        self.counter = counter
        self.early_stop = False

    def __call__(self, val_loss, model, optimizer, scheduler, scaler, epoch, mean, std):
        if self.best is None or val_loss < self.best - self.delta:
            self.best = val_loss
            self.counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': get_clean_state_dict(model),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'best_val': self.best,
                'early_stop_best': self.best,
                'early_stop_counter': self.counter,
                'mean': mean,
                'std': std,
                'val_loss': val_loss,
            }, self.path)
            print(f"  >>> New best model saved (val loss {val_loss:.4f})")
        else:
            self.counter += 1
            print(f"  EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True

def evaluate(model, val_loader, criterion, device):
    model.eval()
    total_val = 0.0
    total_iterations = len(val_loader)
    val_start = time.time()
    with torch.no_grad():
        for i, (inputs, targets) in enumerate(val_loader):
            iters_done = i + 1
            elapsed_time = time.time() - val_start
            eta_seconds = int((total_iterations - iters_done) * (elapsed_time / iters_done))
            m, s = divmod(eta_seconds, 60)
            h, m = divmod(m, 60)
            eta_str = f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"
            print(f"Val Iteration: {iters_done}/{total_iterations} | Val ETA: {eta_str}", end='\r', flush=True)

            inputs, targets = inputs.to(device), targets.to(device)
            with torch.autocast(device_type='cuda', dtype=torch.float16):            
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            total_val += loss.item()
    print()
    return total_val / len(val_loader)

class PatchedContinuousDataset(Dataset):
    def __init__(self, text, seq_length, patch_size):
        self.seq_length = seq_length
        self.patch_size = patch_size
        print(f"PatchedDataset: seq_length: {seq_length} | patch_size: {patch_size}")

        numbers = [float(num.strip()) for num in text.split(',') if num.strip().isdigit()]
        
        self.mean = np.mean(numbers)
        self.std = np.std(numbers)
        
        normalized_numbers = [(x - self.mean) / self.std for x in numbers]
        self.data = torch.tensor(normalized_numbers, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        # We need enough room to shift the target by a full patch_size
        return len(self.data) - self.seq_length - self.patch_size + 1

    def __getitem__(self, idx):
        # Target is now shifted by a FULL PATCH, not just 1 item!
        inputs = self.data[idx : idx + self.seq_length]
        targets = self.data[idx + self.patch_size : idx + self.seq_length + self.patch_size]
        return inputs, targets

class PatchedContinuousTransformer(nn.Module):
    def __init__(self, patch_size=16, embed_size=256, num_heads=8, num_layers=8):
        super().__init__()
        self.patch_size = patch_size
        self.embed_size = embed_size
        print(f"PatchedTransformer: patch_size: {patch_size} | embed_size: {embed_size} | num_heads: {num_heads} | num_layers: {num_layers}")
        
        # Project an entire patch of floats into embedding space
        self.input_proj = nn.Linear(patch_size, embed_size)

        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_size, nhead=num_heads, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Output predicts the entire next patch!
        self.fc = nn.Linear(embed_size, patch_size)
        self.dropout = nn.Dropout(0.1)

    def _get_positional_encoding(self, num_patches, d_model, device):
        position = torch.arange(0, num_patches, dtype=torch.float, device=device).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float, device=device) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(num_patches, d_model, device=device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)

    def generate_mask(self, num_patches, device):
        # The mask operates on patches now, not individual tokens!
        return torch.triu(torch.ones(num_patches, num_patches, device=device) * float('-inf'), diagonal=1)

    def forward(self, x):
        batch_size, seq_len, _ = x.size() 
        
        if seq_len % self.patch_size != 0:
            raise ValueError(f"Sequence length ({seq_len}) must be divisible by patch_size ({self.patch_size})")
            
        num_patches = seq_len // self.patch_size
        
        # 1. Reshape sequence into patches
        x = x.view(batch_size, num_patches, self.patch_size)
        
        # 2. Forward pass (Notice how much less compute this uses!)
        x = self.input_proj(x)
        pe = self._get_positional_encoding(num_patches, self.embed_size, x.device)
        x = x + pe
        x = self.dropout(x)
        
        tgt_mask = self.generate_mask(num_patches, x.device)
        out = self.transformer(x, mask=tgt_mask, is_causal=True)
        
        # 3. Output prediction for the next patches
        out = self.fc(out) # Shape: [batch, num_patches, patch_size]
        
        # 4. Reshape back to flat sequence for easy loss calculation
        out = out.view(batch_size, seq_len, 1)
        return out

def generate_patched(model, seed_nums, mean, std, patch_size, length=200, temperature=1.0, device='cpu'):
    model.eval()
    seed_norm = [(float(n) - mean) / std for n in seed_nums]
    
    # Ensure seed is a multiple of patch_size by padding with the mean (0.0 in norm)
    while len(seed_norm) % patch_size != 0:
        seed_norm.insert(0, 0.0)
        
    input_seq = torch.tensor(seed_norm, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(-1)

    # We now loop fewer times, generating `patch_size` items at a time
    num_iterations = math.ceil(length / patch_size)
    
    with torch.no_grad():
        for _ in range(num_iterations):
            # Only feed the last `seq_length` items to avoid VRAM explosion
            # (Assuming seq_length was passed or hardcoded as 1024, adjust as needed)
            max_context = 1024 # Match your training seq_length
            context = input_seq[:, -max_context:, :]

            output = model(context)
            
            # Grab the last output PATCH (not just 1 item)
            next_patch = output[:, -patch_size:, :]
            
            if temperature > 0.0:
                noise = torch.randn_like(next_patch) * (temperature * 0.1)
                next_patch = next_patch + noise

            # Append the whole patch to the sequence
            input_seq = torch.cat((input_seq, next_patch), dim=1)

    generated_norm = input_seq.squeeze().cpu().tolist()
    # Strip away the initial seed to only return generated text
    generated_norm = generated_norm[len(seed_norm):len(seed_norm)+length]

    generated = [abs(int(round((val * std) + mean))) for val in generated_norm]
    return ', '.join(map(str, generated))

def train(raw_model, train_loader, val_loader, criterion, device, epochs,
          checkpoint_path, resume_path=None, checkpoint_interval=5,
          mean=0.0, std=1.0, val_every=1, early_stop_patience=None,
          base_lr=3e-4, verify_resume=True, grad_accum=1):

    start_epoch = 0
    best_val = float('inf')
    early_stop_best = None
    early_stop_counter = 0
    ckpt = None

    load_path = resume_path if resume_path is not None else checkpoint_path
    if load_path and os.path.exists(load_path):
        print(f"Loading checkpoint from: {load_path}")
        ckpt = torch.load(load_path, map_location=device, weights_only=False)

        # 1. Load into UNCOMPILED raw_model with strict=True so silent key mismatches are impossible
        clean_weights = strip_orig_mod_prefix(ckpt['model_state_dict'])
        raw_model.load_state_dict(clean_weights, strict=True)

        start_epoch = ckpt['epoch'] + 1
        if ckpt.get('best_val') is not None:
            best_val = ckpt['best_val']
        elif ckpt.get('val_loss') is not None:
            best_val = ckpt['val_loss']

        early_stop_best = ckpt.get('early_stop_best', ckpt.get('val_loss', None))
        early_stop_counter = ckpt.get('early_stop_counter', 0)

        # Warn if dataset normalization drifted
        if 'mean' in ckpt and 'std' in ckpt:
            if not (math.isclose(ckpt['mean'], mean, rel_tol=1e-5) and math.isclose(ckpt['std'], std, rel_tol=1e-5)):
                print(f"  [WARNING] Dataset mean/std changed! ckpt=({ckpt['mean']:.4f}, {ckpt['std']:.4f}) vs current=({mean:.4f}, {std:.4f})")

        print(f"  >>> Weights loaded cleanly (strict=True). Resuming at epoch {start_epoch + 1}/{epochs}.")
    else:
        print("Starting training from scratch")

    # 2. Compile AFTER loading weights into raw_model
    #model = torch.compile(raw_model)
    model = raw_model

    # 3. Create optimizer, scheduler, scaler AFTER compiling (or before, parameters are shared)
    optimizer = optim.AdamW(model.parameters(), lr=base_lr, fused=True)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler('cuda')

    if ckpt is not None:
        if 'optimizer_state_dict' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if 'scheduler_state_dict' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
            print(f"  >>> Restored LR schedule. Current LR: {scheduler.get_last_lr()[0]:.6e}")
        if 'scaler_state_dict' in ckpt:
            scaler.load_state_dict(ckpt['scaler_state_dict'])

        # 4. Optional instant sanity check: verify val_loss matches checkpoint before training 1 epoch
        if verify_resume:
            print("Running pre-training validation sanity check on loaded weights...")
            init_val = evaluate(model, val_loader, criterion, device)
            saved_val = ckpt.get('val_loss')
            print(f"  Sanity Check Val Loss: {init_val:.4f} (Checkpoint recorded: {saved_val})")

    early_stopper = None
    if early_stop_patience is not None:
        early_stopper = EarlyStopping(
            patience=early_stop_patience,
            path=checkpoint_path.replace('.pth', '_best.pth'),
            best=early_stop_best,
            counter=early_stop_counter,
        )

    for epoch in range(start_epoch, epochs):
        start = time.time()
        model.train()
        total_train = 0.0
        total_iterations = len(train_loader)

        optimizer.zero_grad(set_to_none=True)
        for i, (inputs, targets) in enumerate(train_loader):
            iters_done = i + 1
            if iters_done % 25 == 0 or iters_done == total_iterations:
                elapsed_time = time.time() - start
                eta_seconds = int((total_iterations - iters_done) * (elapsed_time / iters_done))
                m, s = divmod(eta_seconds, 60)
                h, m = divmod(m, 60)
                eta_str = f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"
                print(f"Iteration: {iters_done}/{total_iterations} | ETA for Epoch: {eta_str}", end='\r', flush=True)

            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)

            with torch.autocast(device_type='cuda', dtype=torch.float16):
                outputs = model(inputs)
                loss = criterion(outputs, targets)

            # Scale loss accurately even if the final group is smaller than grad_accum
            rem = total_iterations % grad_accum
            is_last_group = rem != 0 and iters_done > (total_iterations - rem)
            denom = rem if is_last_group else grad_accum

            scaler.scale(loss / denom).backward()
            total_train += loss.item()

            if iters_done % grad_accum == 0 or iters_done == total_iterations:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        avg_train = total_train / len(train_loader)
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        val_loss = None
        if (epoch + 1) % val_every == 0 or (epoch + 1) == epochs:
            val_loss = evaluate(model, val_loader, criterion, device)

        print()
        if val_loss is not None:
            print(f"  Validation MSE Loss: {val_loss:.4f}")
            if val_loss < best_val:
                best_val = val_loss
                print(f"  *** NEW BEST VAL LOSS: {val_loss:.4f} ***")

        epoch_time = time.time() - start
        print(f"Epoch {epoch+1} took {epoch_time:.1f}s")

        log_line = f"Epoch {epoch+1}/{epochs} | Train loss: {avg_train:.4f}"
        if val_loss is not None:
            log_line += f" | Val loss: {val_loss:.4f}"
        log_line += f" | LR: {current_lr:.6e}"
        print(log_line)

        if (epoch + 1) % checkpoint_interval == 0 or (epoch + 1) == epochs:
            torch.save({
                'epoch': epoch,
                'model_state_dict': get_clean_state_dict(model),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'best_val': best_val,
                'early_stop_best': early_stopper.best if early_stopper else best_val,
                'early_stop_counter': early_stopper.counter if early_stopper else 0,
                'mean': mean,
                'std': std,
                'val_loss': val_loss,
            }, checkpoint_path)
            print(f"  Checkpoint saved (epoch {epoch+1}) -> {checkpoint_path}")

        if early_stopper is not None and val_loss is not None:
            early_stopper(val_loss, model, optimizer, scheduler, scaler, epoch, mean, std)
            if early_stopper.early_stop:
                print("Early stopping triggered!")
                break

def main():
    parser = argparse.ArgumentParser(description="Patched Continuous Transformer")
    parser.add_argument('--input_file', type=str, help="Path to the input text file")
    parser.add_argument('--checkpoint', type=str, default='model_checkpoint.pth')
    parser.add_argument('--resume', type=str, default=None, help="Optional checkpoint path to resume from without overwriting it")
    parser.add_argument('--seq_length', type=int, default=256, help="Total sequence length (must be multiple of patch_size)")
    parser.add_argument('--embed_size', type=int, default=256, help="Embedding dimension size")
    parser.add_argument('--patch_size', type=int, default=16, help="Number of steps in a patch")
    parser.add_argument('--batch_size', type=int, default=256, help="Batch size")
    parser.add_argument('--epochs', type=int, default=100, help="Number of epochs")
    parser.add_argument('--lr', type=float, default=3e-4, help="Base learning rate")
    parser.add_argument('--checkpoint_interval', type=int, default=2)
    parser.add_argument('--inference', action='store_true')
    parser.add_argument('--length', type=int, default=200, help="Integers to generate")
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--val_split', type=float, default=0.1)
    parser.add_argument('--val_every', type=int, default=1)
    parser.add_argument('--early_stop', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--grad_accum', type=int, default=1)

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if args.inference:
        if not os.path.exists(args.checkpoint):
            raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        mean, std = checkpoint['mean'], checkpoint['std']

        model = PatchedContinuousTransformer(
            patch_size=args.patch_size,
            embed_size=args.embed_size,
            num_heads=8,
            num_layers=8
        ).to(device)
        model.load_state_dict(strip_orig_mod_prefix(checkpoint['model_state_dict']), strict=True)

        # Generate a seed equivalent to one full patch
        seed_nums = [random.randint(1, 5000) for _ in range(args.patch_size)]
        print(f"SEED: {seed_nums}")

        generated_text = generate_patched(
            model=model,
            seed_nums=seed_nums,
            mean=mean,
            std=std,
            patch_size=args.patch_size,
            length=args.length,
            temperature=args.temperature,
            device=device
        )
        print(f"Generated sequence:\n{generated_text}")

    else:
        if not args.input_file:
            parser.error("--input_file is required for training.")
        if args.resume is not None and not os.path.exists(args.resume):
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")

        with open(args.input_file, 'r', encoding='utf-8') as f:
            text = f.read()

        full_dataset = PatchedContinuousDataset(text, args.seq_length, args.patch_size)

        val_size = int(len(full_dataset) * args.val_split)
        train_size = len(full_dataset) - val_size
        train_dataset, val_dataset = random_split(
            full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(args.seed)
        )

        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=4, persistent_workers=True,  pin_memory=True)
        val_loader   = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, persistent_workers=True, pin_memory=True)

        # Do NOT call torch.compile() or create optimizer here; train() does both in the safe order
        model = PatchedContinuousTransformer(
            patch_size=args.patch_size,
            embed_size=args.embed_size,
            num_heads=8,
            num_layers=8
        ).to(device)

        criterion = nn.MSELoss()

        train(
            raw_model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            epochs=args.epochs,
            checkpoint_path=args.checkpoint,
            resume_path=args.resume,
            checkpoint_interval=args.checkpoint_interval,
            mean=full_dataset.mean,
            std=full_dataset.std,
            val_every=args.val_every,
            early_stop_patience=args.early_stop,
            base_lr=args.lr,
            grad_accum=args.grad_accum
        )


if __name__ == "__main__":
    main()