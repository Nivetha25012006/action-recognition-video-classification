import os
import time
import logging
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
import config
from dataset import ActionRecognitionDataset
from model import ActionRecognitionModel
from utils import (
    plot_learning_curves, 
    plot_confusion_matrix, 
    plot_roc_curve, 
    generate_classification_report
)

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(config.OUTPUTS_DIR, "training.log"), mode="w"),
        logging.StreamHandler()
    ]
)

class Trainer:
    def __init__(self):
        self.device = config.DEVICE
        logging.info(f"Using device: {self.device}")
        
        # Load Dataset loaders
        logging.info("Loading datasets...")
        self.train_dataset = ActionRecognitionDataset(split="train", use_features=True)
        self.val_dataset = ActionRecognitionDataset(split="validation", use_features=True)
        self.test_dataset = ActionRecognitionDataset(split="test", use_features=True)
        
        # CPU-optimized num_workers (0 on Windows standard, but we use 2 if safe)
        num_workers = 0 if os.name == 'nt' else 4
        
        self.train_loader = DataLoader(
            self.train_dataset, 
            batch_size=config.BATCH_SIZE, 
            shuffle=True, 
            num_workers=num_workers,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        self.val_loader = DataLoader(
            self.val_dataset, 
            batch_size=config.BATCH_SIZE, 
            shuffle=False, 
            num_workers=num_workers
        )
        self.test_loader = DataLoader(
            self.test_dataset, 
            batch_size=config.BATCH_SIZE, 
            shuffle=False, 
            num_workers=num_workers
        )
        
        logging.info(f"Dataset summary:")
        logging.info(f"  Train samples: {len(self.train_dataset)}")
        logging.info(f"  Val samples: {len(self.val_dataset)}")
        logging.info(f"  Test samples: {len(self.test_dataset)}")
        
        if len(self.train_dataset) == 0:
            raise ValueError("Train dataset is empty. Run preprocessing.py first!")

        # Initialize model
        self.model = ActionRecognitionModel(num_classes=config.NUM_CLASSES)
        self.model.to(self.device)
        
        # Loss and Optimizer
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), 
            lr=config.LEARNING_RATE, 
            weight_decay=config.WEIGHT_DECAY
        )
        
        # LR Scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, 
            mode='min', 
            factor=0.5, 
            patience=2
        )
        
        # Mixed Precision Setup
        self.use_amp = self.device.type == 'cuda'
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None
        if self.use_amp:
            logging.info("Mixed precision training enabled on GPU.")
            
        # Tensorboard summary writer
        self.writer = SummaryWriter(log_dir=config.LOGS_DIR)
        
        # Best model path
        self.best_model_path = os.path.join(config.MODELS_DIR, "best_model.pth")
        
    def train_epoch(self, epoch: int) -> tuple[float, float]:
        """Trains the model for one epoch."""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        # Progress bar
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{config.EPOCHS} [Train]")
        for frames, labels in pbar:
            frames, labels = frames.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass with AMP autocast if GPU is active
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    logits = self.model(frames)
                    loss = self.criterion(logits, labels)
                # Backward pass & Optimizer step
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits = self.model(frames)
                loss = self.criterion(logits, labels)
                loss.backward()
                self.optimizer.step()
                
            # Stats
            running_loss += loss.item() * frames.size(0)
            _, predicted = torch.max(logits, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            
            pbar.set_postfix(loss=loss.item(), acc=correct/total)
            
        epoch_loss = running_loss / len(self.train_dataset)
        epoch_acc = correct / total
        return epoch_loss, epoch_acc

    def validate(self) -> tuple[float, float]:
        """Evaluates the model on the validation set."""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for frames, labels in self.val_loader:
                frames, labels = frames.to(self.device), labels.to(self.device)
                logits = self.model(frames)
                loss = self.criterion(logits, labels)
                
                running_loss += loss.item() * frames.size(0)
                _, predicted = torch.max(logits, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
                
        val_loss = running_loss / len(self.val_dataset)
        val_acc = correct / total
        return val_loss, val_acc

    def run(self) -> None:
        """Runs the entire training, validation, and early stopping flow."""
        train_losses, val_losses = [], []
        train_accs, val_accs = [], []
        
        best_val_loss = float('inf')
        epochs_no_improve = 0
        
        start_time = time.time()
        logging.info("Starting training loop...")
        
        for epoch in range(1, config.EPOCHS + 1):
            epoch_start = time.time()
            
            # Train and validate
            train_loss, train_acc = self.train_epoch(epoch)
            val_loss, val_acc = self.validate()
            
            epoch_time = time.time() - epoch_start
            
            # Log history
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            train_accs.append(train_acc)
            val_accs.append(val_acc)
            
            # TensorBoard logging
            self.writer.add_scalar("Loss/Train", train_loss, epoch)
            self.writer.add_scalar("Loss/Val", val_loss, epoch)
            self.writer.add_scalar("Accuracy/Train", train_acc, epoch)
            self.writer.add_scalar("Accuracy/Val", val_acc, epoch)
            
            # Scheduler Step
            self.scheduler.step(val_loss)
            
            # Print epoch summary
            elapsed = time.time() - start_time
            avg_epoch_time = elapsed / epoch
            remaining_epochs = config.EPOCHS - epoch
            eta = avg_epoch_time * remaining_epochs
            
            logging.info(
                f"Epoch {epoch}/{config.EPOCHS} - "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f} | "
                f"Duration: {epoch_time:.1f}s | "
                f"ETA: {int(eta // 60)}m {int(eta % 60)}s"
            )
            
            # Save Checkpoint if best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), self.best_model_path)
                logging.info(f"--> Saved new best model checkpoint to {self.best_model_path}")
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= config.EARLY_STOPPING_PATIENCE:
                    logging.info(f"Early stopping triggered. Validation loss has not improved for {config.EARLY_STOPPING_PATIENCE} epochs.")
                    break
                    
        self.writer.close()
        total_time = time.time() - start_time
        logging.info(f"Training completed in {int(total_time // 60)}m {int(total_time % 60)}s")
        
        # Plot curves
        plot_learning_curves(train_losses, val_losses, train_accs, val_accs)
        
        # Run final evaluation on test set
        self.evaluate_test_set()

    def evaluate_test_set(self) -> None:
        """Evaluates the best checkpoint on the unseen test set."""
        logging.info("Running evaluation on the test set...")
        
        # Load the best model weights
        if not os.path.exists(self.best_model_path):
            logging.error(f"Cannot run evaluation: best checkpoint {self.best_model_path} not found.")
            return
            
        self.model.load_state_dict(torch.load(self.best_model_path, map_location=self.device, weights_only=True))
        self.model.eval()
        
        y_true = []
        y_pred = []
        y_scores = []
        
        with torch.no_grad():
            for frames, labels in tqdm(self.test_loader, desc="Testing Model"):
                frames = frames.to(self.device)
                
                # Extract predictions and probabilities
                logits = self.model(frames)
                probs = torch.softmax(logits, dim=-1)
                
                _, predicted = torch.max(logits, 1)
                
                y_true.extend(labels.numpy())
                y_pred.extend(predicted.cpu().numpy())
                y_scores.extend(probs.cpu().numpy())
                
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        y_scores = np.array(y_scores)
        
        # Generate classification reports and plots
        generate_classification_report(y_true, y_pred, config.CLASSES)
        plot_confusion_matrix(y_true, y_pred, config.CLASSES)
        plot_roc_curve(y_true, y_scores, config.CLASSES)
        
        logging.info("Final testing evaluation completed successfully.")

if __name__ == "__main__":
    trainer = Trainer()
    trainer.run()
