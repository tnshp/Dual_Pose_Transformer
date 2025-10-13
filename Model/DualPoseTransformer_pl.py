import torch
import torch.nn as nn
import pytorch_lightning as pl
from Model.DualPoseTransformer import DualPoseTransformer
from typing import Optional, Tuple
import datetime
import os
from sklearn.metrics import precision_score, recall_score, f1_score

class DualPoseTransformerLightning(pl.LightningModule):
    """
    PyTorch Lightning module for dual output transformer that properly handles both mice labels.
    This fixes the NaN issue caused by training on only one mouse's labels while seeing both.
    """

    def __init__(self, config: dict):
        super().__init__()
        self.save_hyperparameters(config)

        # Create a unique folder for each run based on date and time
        run_timestamp = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        self.run_checkpoint_dir = os.path.join(config['checkpoint_dir'], run_timestamp)
        os.makedirs(self.run_checkpoint_dir, exist_ok=True)

        # Save hyperparameters to the folder
        with open(os.path.join(self.run_checkpoint_dir, 'hyperparameters.json'), 'w') as f:
            import json
            json.dump(config, f, indent=4)

        # Core transformer model
        self.transformer = DualPoseTransformer(config)

        # Loss function
        self.criterion = nn.CrossEntropyLoss(label_smoothing=config['label_smoothing'])

        # Storage for validation outputs
        self.validation_step_outputs = []
        self.test_step_outputs = []

    def forward(self, mouse_seqs):
        """Forward pass through the dual transformer, using first two mice from MultiMiceDatasetLazy."""
        return self.transformer(mouse_seqs)

    def training_step(self, batch, batch_idx):
        mouse_seqs, labels = batch[0], batch[1]

        mouse1_seq = mouse_seqs[0]
        mouse2_seq = mouse_seqs[1]

        # Check for NaN in inputs (prevent NaN issues)
        if torch.isnan(mouse1_seq).any() or torch.isnan(mouse2_seq).any():
            print(f"❌ NaN detected in training inputs at batch {batch_idx}")
            return None

        # Forward pass
        outputs = self.forward(mouse_seqs)

        if self.hparams.label_strategy == 'dual_output':
            mouse1_logits, mouse2_logits = outputs
            mouse1_labels, mouse2_labels = labels[:, 0], labels[:, 1]

            # Check for NaN in outputs
            if torch.isnan(mouse1_logits).any() or torch.isnan(mouse2_logits).any():
                print(f"❌ NaN detected in model outputs at batch {batch_idx}")
                return None

            # Calculate separate losses
            loss1 = self.criterion(mouse1_logits, mouse1_labels)
            loss2 = self.criterion(mouse2_logits, mouse2_labels)
            loss = (loss1 + loss2) / 2  # Average loss

            # Calculate accuracies
            pred1 = torch.argmax(mouse1_logits, dim=1)
            pred2 = torch.argmax(mouse2_logits, dim=1)
            acc1 = (pred1 == mouse1_labels).float().mean()
            acc2 = (pred2 == mouse2_labels).float().mean()
            acc = (acc1 + acc2) / 2  # Average accuracy

            # Additional logging for dual output
            self.log('train_loss1', loss1, on_step=True, on_epoch=True)
            self.log('train_loss2', loss2, on_step=True, on_epoch=True)
            self.log('train_acc1', acc1, on_step=True, on_epoch=True)
            self.log('train_acc2', acc2, on_step=True, on_epoch=True)

        else:
            logits = outputs

            # Check for NaN in outputs
            if torch.isnan(logits).any():
                print(f"❌ NaN detected in model outputs at batch {batch_idx}")
                return None

            loss = self.criterion(logits, labels)

            preds = torch.argmax(logits, dim=1)
            acc = (preds == labels).float().mean()

        # Check for NaN in loss
        if torch.isnan(loss):
            print(f"❌ NaN detected in loss at batch {batch_idx}")
            return None

        # Add debugging checks for NaN values in loss
        if torch.isnan(loss):
            print(f"NaN detected in loss at batch {batch_idx}")
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train_acc', acc, on_step=True, on_epoch=True, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        mouse_seqs, labels = batch[0], batch[1]

        mouse1_seq = mouse_seqs[0]
        mouse2_seq = mouse_seqs[1]

        outputs = self.forward(mouse_seqs)

        if self.hparams.label_strategy == 'dual_output':
            mouse1_logits, mouse2_logits = outputs
            mouse1_labels, mouse2_labels = labels[:, 0], labels[:, 1]

            loss1 = self.criterion(mouse1_logits, mouse1_labels)
            loss2 = self.criterion(mouse2_logits, mouse2_labels)
            loss = (loss1 + loss2) / 2

            pred1 = torch.argmax(mouse1_logits, dim=1)
            pred2 = torch.argmax(mouse2_logits, dim=1)
            acc1 = (pred1 == mouse1_labels).float().mean()
            acc2 = (pred2 == mouse2_labels).float().mean()
            acc = (acc1 + acc2) / 2

            # Store both predictions for epoch-end metrics
            outputs_dict = {
                'val_loss': loss,
                'val_acc': acc,
                'preds1': pred1.cpu(),
                'preds2': pred2.cpu(),
                'targets1': mouse1_labels.cpu(),
                'targets2': mouse2_labels.cpu()
            }
        else:
            logits = outputs
            loss = self.criterion(logits, labels)

            preds = torch.argmax(logits, dim=1)
            acc = (preds == labels).float().mean()

            outputs_dict = {
                'val_loss': loss,
                'val_acc': acc,
                'preds': preds.cpu(),
                'targets': labels.cpu()
            }

        self.validation_step_outputs.append(outputs_dict)
        return outputs_dict

    def on_validation_epoch_end(self):
        """Validation epoch end - PyTorch Lightning v2.0+ compatible."""
        if not self.validation_step_outputs:
            return

        # Compute average metrics
        avg_loss = torch.stack([x['val_loss'] for x in self.validation_step_outputs]).mean()
        avg_acc = torch.stack([x['val_acc'] for x in self.validation_step_outputs]).mean()

        # Log metrics
        self.log('val_loss', avg_loss, prog_bar=True, sync_dist=True)
        self.log('val_acc', avg_acc, prog_bar=True, sync_dist=True)

        # Additional metrics for dual output
        if self.hparams.label_strategy == 'dual_output':
            all_preds1 = torch.cat([x['preds1'] for x in self.validation_step_outputs])
            all_preds2 = torch.cat([x['preds2'] for x in self.validation_step_outputs])
            all_targets1 = torch.cat([x['targets1'] for x in self.validation_step_outputs])
            all_targets2 = torch.cat([x['targets2'] for x in self.validation_step_outputs])

            acc1 = (all_preds1 == all_targets1).float().mean()
            acc2 = (all_preds2 == all_targets2).float().mean()

            precision1 = precision_score(all_targets1.cpu(), all_preds1.cpu(), average='weighted', zero_division=0)
            recall1 = recall_score(all_targets1.cpu(), all_preds1.cpu(), average='weighted', zero_division=0)
            f1_1 = f1_score(all_targets1.cpu(), all_preds1.cpu(), average='weighted', zero_division=0)

            precision2 = precision_score(all_targets2.cpu(), all_preds2.cpu(), average='weighted', zero_division=0)
            recall2 = recall_score(all_targets2.cpu(), all_preds2.cpu(), average='weighted', zero_division=0)
            f1_2 = f1_score(all_targets2.cpu(), all_preds2.cpu(), average='weighted', zero_division=0)

            self.log('val_acc_mouse1', acc1, prog_bar=True, sync_dist=True)
            self.log('val_acc_mouse2', acc2, prog_bar=True, sync_dist=True)
            self.log('val_precision_mouse1', precision1, prog_bar=False, sync_dist=True)
            self.log('val_recall_mouse1', recall1, prog_bar=False, sync_dist=True)
            self.log('val_f1_mouse1', f1_1, prog_bar=False, sync_dist=True)
            self.log('val_precision_mouse2', precision2, prog_bar=False, sync_dist=True)
            self.log('val_recall_mouse2', recall2, prog_bar=False, sync_dist=True)
            self.log('val_f1_mouse2', f1_2, prog_bar=False, sync_dist=True)

            print(f"Validation Accuracy Mouse 1: {acc1:.4f}, F1 Score Mouse 1: {f1_1:.4f}")
            print(f"Validation Accuracy Mouse 2: {acc2:.4f}, F1 Score Mouse 2: {f1_2:.4f}")

        else:
            all_preds = torch.cat([x['preds'] for x in self.validation_step_outputs])
            all_targets = torch.cat([x['targets'] for x in self.validation_step_outputs])

            precision = precision_score(all_targets.cpu(), all_preds.cpu(), average='weighted', zero_division=0)
            recall = recall_score(all_targets.cpu(), all_preds.cpu(), average='weighted', zero_division=0)
            f1 = f1_score(all_targets.cpu(), all_preds.cpu(), average='weighted', zero_division=0)

            self.log('val_precision', precision, prog_bar=False, sync_dist=True)
            self.log('val_recall', recall, prog_bar=False, sync_dist=True)
            self.log('val_f1', f1, prog_bar=False, sync_dist=True)

            print(f"Validation Accuracy: {avg_acc:.4f}, F1 Score: {f1:.4f}")

        # Clear outputs
        self.validation_step_outputs.clear()

    def configure_optimizers(self):
        """Configure optimizer with NaN-safe settings."""
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
            eps=1e-8,
            betas=(0.9, 0.95)  # More stable betas
        )

        def lr_lambda(step):
            if step < self.hparams.warmup_steps:
                return step / self.hparams.warmup_steps
            else:
                total_steps = self.trainer.estimated_stepping_batches
                progress = (step - self.hparams.warmup_steps) / (total_steps - self.hparams.warmup_steps)
                return 0.5 * (1 + torch.cos(torch.tensor(3.14159 * min(progress, 1.0))))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'step'
            }
        }

    def on_before_optimizer_step(self, optimizer):
        """Check gradients before optimizer step to prevent NaN."""
        # Check gradients before optimizer step to prevent NaN
        for name, param in self.named_parameters():
            if param.grad is not None and torch.isnan(param.grad).any():
                print(f"NaN detected in gradients of parameter: {name}")
                # Zero out NaN gradients
                param.grad = torch.nan_to_num(param.grad, nan=0.0, posinf=0.0, neginf=0.0)

    def test_step(self, batch, batch_idx):
        mouse_seqs, labels = batch[0], batch[1]

        mouse1_seq = mouse_seqs[0]
        mouse2_seq = mouse_seqs[1]

        outputs = self.forward(mouse_seqs)

        if self.hparams.label_strategy == 'dual_output':
            mouse1_logits, mouse2_logits = outputs
            mouse1_labels, mouse2_labels = labels[:, 0], labels[:, 1]

            loss1 = self.criterion(mouse1_logits, mouse1_labels)
            loss2 = self.criterion(mouse2_logits, mouse2_labels)
            loss = (loss1 + loss2) / 2

            pred1 = torch.argmax(mouse1_logits, dim=1)
            pred2 = torch.argmax(mouse2_logits, dim=1)
            acc1 = (pred1 == mouse1_labels).float().mean()
            acc2 = (pred2 == mouse2_labels).float().mean()
            acc = (acc1 + acc2) / 2

            outputs_dict = {
                'test_loss': loss,
                'test_acc': acc,
                'preds1': pred1.cpu(),
                'preds2': pred2.cpu(),
                'targets1': mouse1_labels.cpu(),
                'targets2': mouse2_labels.cpu()
            }
        else:
            logits = outputs
            loss = self.criterion(logits, labels)

            preds = torch.argmax(logits, dim=1)
            acc = (preds == labels).float().mean()

            outputs_dict = {
                'test_loss': loss,
                'test_acc': acc,
                'preds': preds.cpu(),
                'targets': labels.cpu()
            }

        self.log('test_loss', outputs_dict['test_loss'], prog_bar=True, sync_dist=True)
        self.log('test_acc', outputs_dict['test_acc'], prog_bar=True, sync_dist=True)
        return outputs_dict

    def train_model(model, train_loader, val_loader, config):
        """
        Train the model using the provided data loaders.

        Args:
            model: The model to train.
            train_loader: DataLoader for the training data.
            val_loader: DataLoader for the validation data.
            config: Configuration dictionary with training parameters.

        Returns:
            The trained model.
        """
        # Initialize PyTorch Lightning trainer
        trainer = pl.Trainer(
            max_epochs=config['max_epochs'],
            gpus=config['gpus'],
            precision=config['precision'],
            callbacks=[
                pl.callbacks.ModelCheckpoint(
                    dirpath=model.run_checkpoint_dir,
                    filename='best-checkpoint',
                    monitor='val_loss',
                    mode='min',
                    save_top_k=1
                ),
                pl.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=config['early_stopping_patience'],
                    mode='min',
                    verbose=True
                )
            ],
            logger=pl.loggers.TensorBoardLogger(
                save_dir=os.path.join(model.run_checkpoint_dir, 'logs'),
                name='lightning_logs',
                version=1
            )
        )

        # Use only train and validation loaders (test split is used as validation)
        trainer.fit(model, train_loader, val_loader)

        # Test
        test_results = trainer.test(model, val_loader)  # Use validation loader for testing

        return model, test_results
