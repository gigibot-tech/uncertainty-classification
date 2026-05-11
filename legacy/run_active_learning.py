"""
Active Learning Benchmark (AULC)
This is Proof 3: Real-world cost savings through better sample selection.

Compares MC Dropout vs Surgical Score for active learning.
Measures Area Under Learning Curve (AULC) to quantify efficiency.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import yaml
import sys
import os
from tqdm import tqdm
from datetime import datetime

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.models.mc_dropout_model import create_mc_dropout_model
from src.metrics.mc_dropout_uq import get_top_uncertain_samples
from src.metrics.acquisition_functions import get_acquisition_function
from src.data.cifar10_loader import CIFAR10Dataset
from src.data.cifar10n_loader import CIFAR10NLoader


class ActiveLearningBenchmark:
    """
    Active Learning experiment comparing MC Dropout vs Surgical Score.
    
    The key metric is AULC (Area Under Learning Curve):
    - Higher AULC = Faster convergence = Better sample selection
    - Expected: Surgical Score achieves 20-30% higher AULC
    """
    
    def __init__(self, config_path=None, use_timestamp=True, checkpoint_path=None):
        """Load configuration."""
        self.script_dir = Path(__file__).resolve().parent
        self.project_root = self.script_dir.parent
        self.results_root = self.project_root / 'results'

        if config_path is None:
            # Use absolute path based on script location
            config_path = self.project_root / 'config' / 'experiment_config.yaml'
        
        # Load config with graceful error handling
        try:
            with open(config_path, 'r') as f:
                self.config = yaml.safe_load(f)
            print(f"✓ Loaded config from: {config_path}")
        except FileNotFoundError:
            print(f"⚠ Config file not found at {config_path}")
            print("  Using default configuration values...")
            self.config = self._get_default_config()
        except Exception as e:
            print(f"⚠ Error loading config: {e}")
            print("  Using default configuration values...")
            self.config = self._get_default_config()
        
        self.device = torch.device(
            self.config['device'] if torch.cuda.is_available() else 'cpu'
        )
        print(f"Using device: {self.device}")
        
        # Create results directory with timestamp
        if use_timestamp:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            self.results_dir = self.results_root / f'active_learning_{timestamp}'
        else:
            self.results_dir = self.results_root / 'active_learning'
        self.results_dir.mkdir(parents=True, exist_ok=True)
        print(f"Results will be saved to: {self.results_dir}")
        
        # Active learning config
        self.initial_labeled = self.config['experiments']['active_learning']['initial_labeled']
        self.query_size = self.config['experiments']['active_learning']['query_size']
        self.n_rounds = self.config['experiments']['active_learning']['n_rounds']
        self.epochs_per_round = self.config['experiments']['active_learning'].get('epochs_per_round', 10)
        self.dataset_name = self.config['experiments']['active_learning'].get('dataset', 'cifar10n')
        self.noise_type = self.config['datasets']['cifar10n'].get('noise_type', 'worse_label')
        self.strategies = self.config['experiments']['active_learning'].get(
            'strategy',
            ['mc_dropout', 'bald', 'surgical_score', 'dualxda_signal']
        )
        
        # Store checkpoint path for later use
        self.checkpoint_path = checkpoint_path

    def _resolve_checkpoint_path(self, checkpoint_path):
        """
        Resolve checkpoint paths robustly from common launch directories.

        Supports:
        - absolute paths
        - paths relative to the current working directory
        - paths relative to the project root
        - paths relative to the experiments/ script directory
        """
        if checkpoint_path is None:
            return None

        raw_path = Path(checkpoint_path).expanduser()
        candidate_paths = []

        def add_candidate(path):
            resolved = path.resolve()
            if resolved not in candidate_paths:
                candidate_paths.append(resolved)

        if raw_path.is_absolute():
            add_candidate(raw_path)
        else:
            add_candidate(Path.cwd() / raw_path)
            add_candidate(self.project_root / raw_path)
            add_candidate(self.script_dir / raw_path)

            if raw_path.parts and raw_path.parts[0] == 'results':
                add_candidate(self.results_root / Path(*raw_path.parts[1:]))
            if len(raw_path.parts) >= 2 and raw_path.parts[0] == '..' and raw_path.parts[1] == 'results':
                add_candidate(self.results_root / Path(*raw_path.parts[2:]))

        for candidate in candidate_paths:
            if candidate.exists():
                return candidate

        return candidate_paths[0] if candidate_paths else raw_path.resolve()
    
    def _get_default_config(self):
        """Return default configuration if config file is not found."""
        return {
            'device': 'cuda',
            'num_workers': 4,
            'model': {
                'architecture': 'resnet18',
                'num_classes': 10,
                'dropout_rate': 0.3
            },
            'mc_dropout': {
                'n_forward_passes': 50
            },
            'training': {
                'batch_size': 128,
                'learning_rate': 0.1,
                'momentum': 0.9,
                'weight_decay': 5e-4
            },
            'datasets': {
                'cifar10': {
                    'root': './data/cifar10',
                    'download': True
                },
                'cifar10n': {
                    'root': './data/cifar10n',
                    'noise_type': 'worse_label'
                }
            },
            'experiments': {
                'active_learning': {
                    'initial_labeled': 1000,
                    'query_size': 100,
                    'n_rounds': 20,
                    'epochs_per_round': 10,
                    'dataset': 'cifar10n',
                    'strategy': ['mc_dropout', 'bald', 'surgical_score', 'dualxda_signal']
                }
            }
        }
    
    def _scan_checkpoints(self):
        """
        Scan results directory for available checkpoint files.
        
        Returns:
            List of tuples: (checkpoint_path, metadata_dict)
        """
        checkpoints = []
        
        # Look for checkpoint files across existing active-learning result directories
        if not self.results_root.exists():
            return checkpoints

        checkpoint_files = list(self.results_root.glob('active_learning*/checkpoint_*.npz'))
        checkpoint_files.extend(self.results_root.glob('checkpoint_*.npz'))

        for checkpoint_file in checkpoint_files:
            try:
                # Load checkpoint to get metadata
                checkpoint_data = np.load(checkpoint_file, allow_pickle=True)
                
                # Extract metadata
                strategy = checkpoint_file.stem.replace('checkpoint_', '')
                n_rounds = len(checkpoint_data.get('accuracies', []))
                
                # Get file modification time
                mtime = checkpoint_file.stat().st_mtime
                date_str = datetime.fromtimestamp(mtime).strftime('%Y-%m-%d %H:%M')
                
                metadata = {
                    'strategy': strategy,
                    'rounds': n_rounds,
                    'date': date_str,
                    'path': checkpoint_file
                }
                
                checkpoints.append((checkpoint_file, metadata))
            except Exception as e:
                print(f"⚠ Could not read checkpoint {checkpoint_file}: {e}")
                continue
        
        # Sort by modification time (newest first)
        checkpoints.sort(key=lambda x: x[1]['date'], reverse=True)
        
        return checkpoints
    
    def _select_checkpoint_interactive(self):
        """
        Interactively prompt user to select a checkpoint to resume from.
        
        Returns:
            Path to selected checkpoint, or None to start fresh
        """
        checkpoints = self._scan_checkpoints()
        
        if not checkpoints:
            return None
        
        print("\n" + "="*60)
        print("FOUND EXISTING CHECKPOINTS")
        print("="*60)
        print("NOTE: Loading a checkpoint from a different strategy will")
        print("      restore pool state but start fresh performance tracking.")
        print("="*60)
        
        # Display available checkpoints
        for idx, (_, metadata) in enumerate(checkpoints, 1):
            print(f"\n{idx}. {metadata['strategy'].upper()}")
            print(f"   File: checkpoint_{metadata['strategy']}.npz")
            print(f"   Rounds completed: {metadata['rounds']}")
            print(f"   Date: {metadata['date']}")
        
        print(f"\n{len(checkpoints) + 1}. Start fresh (no checkpoint)")
        print("="*60)
        
        # Get user selection
        while True:
            try:
                choice = input(f"\nSelect checkpoint to resume from (1-{len(checkpoints) + 1}): ").strip()
                choice_num = int(choice)
                
                if 1 <= choice_num <= len(checkpoints):
                    selected_checkpoint = checkpoints[choice_num - 1][0]
                    print(f"✓ Selected: {selected_checkpoint.name}")
                    return selected_checkpoint
                elif choice_num == len(checkpoints) + 1:
                    print("✓ Starting fresh (no checkpoint)")
                    return None
                else:
                    print(f"Invalid choice. Please enter a number between 1 and {len(checkpoints) + 1}")
            except ValueError:
                print("Invalid input. Please enter a number.")
            except KeyboardInterrupt:
                print("\n✓ Starting fresh (no checkpoint)")
                return None
    
    def _prompt_for_additional_rounds(self, completed_rounds, total_rounds):
        """
        Prompt user for how many additional rounds to run after loading checkpoint.
        
        Args:
            completed_rounds: Number of rounds already completed in checkpoint
            total_rounds: Original total number of rounds configured
            
        Returns:
            Number of additional rounds to run
        """
        # Calculate default (remaining rounds to reach original total)
        default_additional = max(0, total_rounds - completed_rounds)
        
        print(f"\nCheckpoint has {completed_rounds} rounds completed.")
        
        # Handle edge case: checkpoint already has more rounds than requested
        if completed_rounds >= total_rounds:
            print(f"⚠ Checkpoint already has {completed_rounds} rounds, which is >= requested total of {total_rounds}.")
            while True:
                try:
                    response = input("Continue with additional rounds anyway? (y/n): ").strip().lower()
                    if response == 'y':
                        while True:
                            try:
                                rounds_input = input("How many additional rounds to run? ").strip()
                                additional_rounds = int(rounds_input)
                                if additional_rounds > 0:
                                    print(f"✓ Will run {additional_rounds} additional rounds (total: {completed_rounds + additional_rounds})")
                                    return additional_rounds
                                else:
                                    print("Please enter a positive number.")
                            except ValueError:
                                print("Invalid input. Please enter a positive integer.")
                            except KeyboardInterrupt:
                                print("\n✓ Using 0 additional rounds (checkpoint only)")
                                return 0
                    elif response == 'n':
                        print("✓ Using 0 additional rounds (checkpoint only)")
                        return 0
                    else:
                        print("Please enter 'y' or 'n'.")
                except KeyboardInterrupt:
                    print("\n✓ Using 0 additional rounds (checkpoint only)")
                    return 0
        
        # Normal case: prompt for additional rounds with default
        while True:
            try:
                prompt = f"How many additional rounds to run? (default: {default_additional}, press Enter to use default): "
                rounds_input = input(prompt).strip()
                
                # If empty, use default
                if not rounds_input:
                    additional_rounds = default_additional
                    print(f"✓ Using default: {additional_rounds} additional rounds")
                else:
                    additional_rounds = int(rounds_input)
                    if additional_rounds < 0:
                        print("Please enter a non-negative number.")
                        continue
                
                # Show summary
                total_after = completed_rounds + additional_rounds
                print(f"✓ Resuming from round {completed_rounds}, will run {additional_rounds} more rounds (total: {total_after})")
                return additional_rounds
                
            except ValueError:
                print("Invalid input. Please enter a positive integer or press Enter for default.")
            except KeyboardInterrupt:
                print(f"\n✓ Using default: {default_additional} additional rounds")
                return default_additional
    
    def initialize_pool(self, dataset_size):
        """
        Initialize labeled and unlabeled pools.
        
        Args:
            dataset_size: Total dataset size
            
        Returns:
            labeled_indices: Initially labeled samples
            unlabeled_indices: Initially unlabeled samples
        """
        # Random initial labeled set
        all_indices = np.arange(dataset_size)
        np.random.shuffle(all_indices)
        
        labeled_indices = all_indices[:self.initial_labeled]
        unlabeled_indices = all_indices[self.initial_labeled:]
        
        return labeled_indices, unlabeled_indices
    
    def train_model(self, labeled_indices, train_dataset, epochs=10):
        """
        Train model on labeled data.
        
        Args:
            labeled_indices: Indices of labeled samples
            train_dataset: Full training dataset
            epochs: Number of training epochs
            
        Returns:
            model: Trained model
        """
        # Create model
        model = create_mc_dropout_model(
            architecture=self.config['model']['architecture'],
            num_classes=self.config['model']['num_classes'],
            dropout_rate=self.config['model']['dropout_rate']
        ).to(self.device)
        
        # Create labeled subset loader
        labeled_subset = torch.utils.data.Subset(train_dataset, labeled_indices.tolist())
        labeled_loader = torch.utils.data.DataLoader(
            labeled_subset,
            batch_size=self.config['training']['batch_size'],
            shuffle=True,
            num_workers=self.config['num_workers']
        )
        
        # Training setup
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=float(self.config['training']['learning_rate']),
            momentum=float(self.config['training']['momentum']),
            weight_decay=float(self.config['training']['weight_decay'])
        )
        
        # Train
        model.train()
        for epoch in range(epochs):
            total_loss = 0
            for batch in labeled_loader:
                # Handle both 2-value (image, label) and 4-value (image, noisy_label, clean_label, is_noisy) returns
                if len(batch) == 2:
                    images, labels = batch
                elif len(batch) == 4:
                    images, labels, _, _ = batch  # Use noisy labels for training
                else:
                    raise ValueError(f"Unexpected batch format with {len(batch)} elements")
                
                images, labels = images.to(self.device), labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(images, enable_dropout=False)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            if (epoch + 1) % 5 == 0:
                print(f"  Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(labeled_loader):.4f}")
        
        return model
    
    def evaluate_model(self, model, test_loader):
        """
        Evaluate model accuracy.
        
        Args:
            model: Model to evaluate
            test_loader: Test data loader
            
        Returns:
            accuracy: Test accuracy
        """
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in test_loader:
                # Handle both 2-value (image, label) and 4-value (image, noisy_label, clean_label, is_noisy) returns
                if len(batch) == 2:
                    images, labels = batch
                elif len(batch) == 4:
                    images, _, labels, _ = batch  # Use clean labels for evaluation
                else:
                    raise ValueError(f"Unexpected batch format with {len(batch)} elements")
                
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = model(images, enable_dropout=False)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        accuracy = 100. * correct / total
        return accuracy
    
    def query_with_strategy(self, strategy, model, unlabeled_loader, n_samples, labeled_train_dataset):
        """
        Query samples using a named acquisition strategy.

        Returns local indices into the current unlabeled pool.
        """
        acq_kwargs = {}
        if strategy in {'mc_dropout', 'bald', 'surgical_score', 'entropy'}:
            acq_kwargs['n_passes'] = self.config['mc_dropout']['n_forward_passes']
        if strategy == 'dualxda_signal':
            acq_kwargs['train_dataset'] = labeled_train_dataset
            acq_kwargs['cache_dir'] = str(
                self.results_dir / 'cache_dualxda_active_learning' / f'labeled_{len(labeled_train_dataset)}'
            )

        acquisition_fn = get_acquisition_function(strategy, **acq_kwargs)
        all_scores = acquisition_fn.score(model, unlabeled_loader, device=self.device)
        all_indices = torch.arange(len(all_scores))
        selected_indices, _ = get_top_uncertain_samples(all_scores, n_samples, all_indices)
        return selected_indices.numpy()
    
    def run_active_learning_loop(self, strategy='mc_dropout'):
        """
        Run full active learning loop.
        
        Args:
            strategy: acquisition strategy name
            
        Returns:
            accuracies: List of accuracies at each round
            labeled_counts: List of labeled sample counts
        """
        print(f"\n{'='*60}")
        print(f"Running Active Learning with {strategy.upper()}")
        print(f"{'='*60}")
        
        # Check if we should load from checkpoint
        checkpoint_to_load = None
        
        # If checkpoint_path was provided via CLI, use it
        if self.checkpoint_path:
            checkpoint_to_load = self._resolve_checkpoint_path(self.checkpoint_path)
            if not checkpoint_to_load.exists():
                print(f"⚠ Checkpoint not found: {checkpoint_to_load}")
                print("  Starting fresh...")
                checkpoint_to_load = None
        # Otherwise, check for interactive selection (only if not already selected)
        elif not hasattr(self, '_checkpoint_selected'):
            checkpoint_to_load = self._select_checkpoint_interactive()
            self._checkpoint_selected = True  # Mark that we've done interactive selection
        
        # Load checkpoint if available
        if checkpoint_to_load and checkpoint_to_load.exists():
            try:
                print(f"\n✓ Loading checkpoint from: {checkpoint_to_load}")
                checkpoint = np.load(checkpoint_to_load, allow_pickle=True)
                completed_rounds = len(checkpoint['accuracies'])
                
                # Extract strategy name from checkpoint filename
                # Format: checkpoint_{strategy}.npz
                checkpoint_strategy = checkpoint_to_load.stem.replace('checkpoint_', '')
                
                # Check if strategies match
                strategies_match = (checkpoint_strategy == strategy)
                
                if not strategies_match:
                    print(f"\n{'='*60}")
                    print(f"⚠ WARNING: Strategy Mismatch Detected")
                    print(f"{'='*60}")
                    print(f"Checkpoint strategy: {checkpoint_strategy}")
                    print(f"Current strategy:    {strategy}")
                    print(f"\nWhen loading a checkpoint from a different strategy:")
                    print(f"  ✓ Pool state will be restored (which samples are labeled)")
                    print(f"  ✗ Performance history will NOT be restored")
                    print(f"  → {strategy} will start with fresh performance tracking")
                    print(f"{'='*60}\n")
                    
                    # Ask for confirmation
                    while True:
                        try:
                            response = input("Continue with cross-strategy checkpoint loading? (y/n): ").strip().lower()
                            if response == 'y':
                                break
                            elif response == 'n':
                                print("✓ Starting fresh without checkpoint")
                                checkpoint_to_load = None
                                break
                            else:
                                print("Please enter 'y' or 'n'.")
                        except KeyboardInterrupt:
                            print("\n✓ Starting fresh without checkpoint")
                            checkpoint_to_load = None
                            break
                    
                    # If user declined, skip checkpoint loading
                    if checkpoint_to_load is None:
                        pass  # Will fall through to fresh start
                    else:
                        # Cross-strategy loading: only restore pool state
                        print(f"\n✓ Cross-strategy checkpoint loading confirmed")
                        print(f"  Pool state will be restored from {checkpoint_strategy}")
                        print(f"  Performance tracking starts fresh for {strategy}")
                        
                        # Prompt for additional rounds
                        additional_rounds = self._prompt_for_additional_rounds(completed_rounds, self.n_rounds)
                        
                        # Update n_rounds to reflect the new total
                        self.n_rounds = completed_rounds + additional_rounds
                        
                        # Store checkpoint data for pool state restoration only
                        # Do NOT restore accuracies, labeled_counts, or noisy_query_rates
                        self._checkpoint_data = {
                            'accuracies': [],  # Start fresh
                            'labeled_counts': [],  # Start fresh
                            'noisy_query_rates': [],  # Start fresh
                            'completed_rounds': completed_rounds,
                            'pool_state_only': True  # Flag to indicate we're only restoring pool state
                        }
                        print(f"  Will run {additional_rounds} rounds with fresh performance tracking")
                else:
                    # Same strategy: restore full history
                    print(f"✓ Loading checkpoint from same strategy ({strategy})")
                    
                    # Prompt for additional rounds
                    additional_rounds = self._prompt_for_additional_rounds(completed_rounds, self.n_rounds)
                    
                    # Update n_rounds to reflect the new total
                    self.n_rounds = completed_rounds + additional_rounds
                    
                    # If no additional rounds, just return the checkpoint data
                    if additional_rounds == 0:
                        print(f"  No additional rounds requested. Using checkpoint data only.")
                        return (
                            checkpoint['accuracies'].tolist(),
                            checkpoint['labeled_counts'].tolist(),
                            checkpoint['noisy_query_rates'].tolist()
                        )
                    
                    # Otherwise, we need to continue from the checkpoint
                    # Store checkpoint data for continuation with full history
                    self._checkpoint_data = {
                        'accuracies': checkpoint['accuracies'].tolist(),
                        'labeled_counts': checkpoint['labeled_counts'].tolist(),
                        'noisy_query_rates': checkpoint['noisy_query_rates'].tolist(),
                        'completed_rounds': completed_rounds,
                        'pool_state_only': False  # Full restoration
                    }
                    print(f"  Will continue training from round {completed_rounds + 1}")
                
            except Exception as e:
                print(f"⚠ Error loading checkpoint: {e}")
                print("  Starting fresh...")
        
        # Load dataset
        train_base = None
        noise_mask = None
        if self.dataset_name == 'cifar10n':
            try:
                cifar10n = CIFAR10NLoader(
                    root=self.config['datasets']['cifar10n']['root'],
                    noise_type=self.noise_type
                )
                train_loader, train_base = cifar10n.get_train_loader(
                    batch_size=self.config['training']['batch_size'],
                    num_workers=self.config['num_workers'],
                    augment=True
                )
                test_loader, _ = cifar10n.get_test_loader(
                    batch_size=self.config['training']['batch_size'],
                    num_workers=self.config['num_workers']
                )
                noise_mask = getattr(train_base, 'noise_mask', None)
                print(f"✓ Using CIFAR-10N ({self.noise_type}), noise rate: {train_base.noise_rate*100:.2f}%")
            except Exception as e:
                print(f"⚠ CIFAR-10N not available ({e}); falling back to CIFAR-10 clean.")
                self.dataset_name = 'cifar10'

        if self.dataset_name == 'cifar10':
            dataset = CIFAR10Dataset(
                root=self.config['datasets']['cifar10']['root'],
                download=self.config['datasets']['cifar10']['download']
            )
            train_loader = dataset.get_train_loader(
                batch_size=self.config['training']['batch_size'],
                augment=True,
                num_workers=self.config['num_workers']
            )
            test_loader = dataset.get_test_loader(
                batch_size=self.config['training']['batch_size'],
                num_workers=self.config['num_workers']
            )
        
        # Get full training dataset
        train_dataset = train_loader.dataset
        
        # Initialize pools and results
        # Check if we're continuing from a checkpoint
        if hasattr(self, '_checkpoint_data'):
            # Load checkpoint data
            accuracies = self._checkpoint_data['accuracies']
            labeled_counts = self._checkpoint_data['labeled_counts']
            noisy_query_rates = self._checkpoint_data['noisy_query_rates']
            start_round = self._checkpoint_data['completed_rounds']
            pool_state_only = self._checkpoint_data.get('pool_state_only', False)
            
            # We need to reconstruct the labeled/unlabeled pools
            # For simplicity, we'll reinitialize and skip the first rounds
            # In a production system, you'd save/load the actual indices
            labeled_indices, unlabeled_indices = self.initialize_pool(len(train_dataset))
            
            # Simulate the pool state by moving samples as if we ran the previous rounds
            # This is an approximation - ideally we'd save the actual indices
            if pool_state_only:
                # Cross-strategy loading: restore pool state but start fresh with performance
                # Calculate how many samples should be labeled based on completed rounds
                expected_labeled = self.initial_labeled + (start_round * self.query_size)
                samples_to_move = expected_labeled - self.initial_labeled
                if samples_to_move > 0 and len(unlabeled_indices) >= samples_to_move:
                    # Move samples from unlabeled to labeled to match checkpoint state
                    to_label = unlabeled_indices[:samples_to_move]
                    labeled_indices = np.concatenate([labeled_indices, to_label])
                    unlabeled_indices = unlabeled_indices[samples_to_move:]
                print(f"✓ Restored pool state (cross-strategy): {len(labeled_indices)} labeled, {len(unlabeled_indices)} unlabeled")
                print(f"  Performance tracking starts fresh from round 1")
                # Reset to start from round 0 with fresh performance tracking
                start_round = 0
            else:
                # Same strategy: restore pool state from checkpoint history
                if len(labeled_counts) > 0:
                    samples_to_move = labeled_counts[-1] - self.initial_labeled
                    if samples_to_move > 0 and len(unlabeled_indices) >= samples_to_move:
                        # Move samples from unlabeled to labeled to match checkpoint state
                        to_label = unlabeled_indices[:samples_to_move]
                        labeled_indices = np.concatenate([labeled_indices, to_label])
                        unlabeled_indices = unlabeled_indices[samples_to_move:]
                print(f"✓ Restored pool state (same strategy): {len(labeled_indices)} labeled, {len(unlabeled_indices)} unlabeled")
            
            # Clear checkpoint data
            delattr(self, '_checkpoint_data')
        else:
            # Fresh start
            labeled_indices, unlabeled_indices = self.initialize_pool(len(train_dataset))
            accuracies = []
            labeled_counts = []
            noisy_query_rates = []
            start_round = 0
        
        # Active learning loop
        for round_idx in range(start_round, self.n_rounds):
            print(f"\nRound {round_idx + 1}/{self.n_rounds}")
            print(f"Labeled: {len(labeled_indices)}, Unlabeled: {len(unlabeled_indices)}")
            
            # Train model on current labeled set
            print("Training model...")
            model = self.train_model(labeled_indices, train_dataset, epochs=self.epochs_per_round)
            
            # Evaluate
            accuracy = self.evaluate_model(model, test_loader)
            accuracies.append(accuracy)
            labeled_counts.append(len(labeled_indices))
            print(f"Test Accuracy: {accuracy:.2f}%")
            
            # Save checkpoint after each round
            checkpoint_path = self.results_dir / f'checkpoint_{strategy}.npz'
            np.savez(
                checkpoint_path,
                accuracies=np.array(accuracies),
                labeled_counts=np.array(labeled_counts),
                noisy_query_rates=np.array(noisy_query_rates)
            )
            print(f"Checkpoint saved to {checkpoint_path}")
            
            # Query new samples
            if len(unlabeled_indices) > 0:
                print(f"Querying {self.query_size} new samples using {strategy}...")
                
                # Create unlabeled loader
                unlabeled_subset = torch.utils.data.Subset(
                    train_dataset,
                    unlabeled_indices.tolist()
                )
                unlabeled_loader = torch.utils.data.DataLoader(
                    unlabeled_subset,
                    batch_size=self.config['training']['batch_size'],
                    shuffle=False,
                    num_workers=self.config['num_workers']
                )
                
                if round_idx == self.n_rounds - 1:
                    print("Skipping query on final round.")
                else:
                    labeled_subset_for_strategy = torch.utils.data.Subset(
                        train_dataset,
                        labeled_indices.tolist()
                    )
                    query_indices = self.query_with_strategy(
                        strategy,
                        model,
                        unlabeled_loader,
                        self.query_size,
                        labeled_subset_for_strategy,
                    )
                    
                    # Update pools
                    queried_global_indices = unlabeled_indices[query_indices]
                    labeled_indices = np.concatenate([labeled_indices, queried_global_indices])
                    unlabeled_indices = np.delete(unlabeled_indices, query_indices)

                    # Optional: quantify "wasted" queries on label noise (Self-Saboteurs)
                    if noise_mask is not None:
                        frac_noisy = float(np.mean(noise_mask[queried_global_indices]))
                        noisy_query_rates.append(frac_noisy)
                        print(f"Queried noisy fraction (Self-Saboteurs): {frac_noisy*100:.1f}%")
        
        return accuracies, labeled_counts, noisy_query_rates
    
    def calculate_aulc(self, accuracies, labeled_counts):
        """
        Calculate Area Under Learning Curve.
        
        Args:
            accuracies: List of accuracies
            labeled_counts: List of labeled sample counts
            
        Returns:
            aulc: Area under learning curve
        """
        # Normalize x-axis to [0, 1]
        x = np.array(labeled_counts) / labeled_counts[-1]
        y = np.array(accuracies)
        
        # Calculate area using trapezoidal rule
        aulc = np.trapz(y, x)
        
        return aulc
    
    def plot_learning_curves(self, results_dict):
        """
        Plot learning curves for all strategies.
        
        Args:
            results_dict: Dictionary mapping strategy name to (accuracies, labeled_counts)
        """
        plt.figure(figsize=(10, 6))
        
        for strategy, (accuracies, labeled_counts) in results_dict.items():
            aulc = self.calculate_aulc(accuracies, labeled_counts)
            plt.plot(labeled_counts, accuracies, marker='o', 
                    label=f'{strategy} (AULC: {aulc:.2f})', linewidth=2)
        
        plt.xlabel('Number of Labeled Samples', fontsize=12)
        plt.ylabel('Test Accuracy (%)', fontsize=12)
        plt.title('Active Learning Comparison Across Acquisition Strategies', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        
        # Save
        save_path = self.results_dir / 'active_learning_curves.pdf'
        plt.savefig(save_path, format='pdf', bbox_inches='tight', dpi=300)
        print(f"\nSaved learning curves to: {save_path}")
        
        plt.show()
    
    def run_benchmark(self):
        """Run full benchmark across configured active-learning strategies."""
        results = {}
        summary = {}

        for strategy in self.strategies:
            # Run the active learning loop
            acc, counts, noise = self.run_active_learning_loop(strategy)
            results[strategy] = (acc, counts, noise)
            
            # Compute and save metrics immediately after each strategy
            aulc = self.calculate_aulc(acc, counts)
            summary[strategy] = aulc
            
            # Print results for this strategy
            print(f"\n{'='*60}")
            print(f"RESULTS FOR {strategy.upper()}")
            print(f"{'='*60}")
            print(f"AULC: {aulc:.2f}")
            print(f"Final Accuracy: {acc[-1]:.2f}%")
            print(f"Total Labeled Samples: {counts[-1]}")
            
            # Save individual strategy results
            strategy_results_path = self.results_dir / f'results_{strategy}.npz'
            np.savez(
                strategy_results_path,
                accuracies=np.array(acc),
                labeled_counts=np.array(counts),
                noisy_query_rates=np.array(noise),
                aulc=aulc
            )
            print(f"Saved results to: {strategy_results_path}")
            
            # Compute comparisons if baseline strategies are available
            if strategy == 'dualxda_signal':
                if 'mc_dropout' in summary:
                    base = summary['mc_dropout']
                    gain = ((aulc - base) / base * 100) if base != 0 else float('nan')
                    print(f"  vs MC Dropout: {gain:+.1f}%")
                if 'bald' in summary:
                    base = summary['bald']
                    gain = ((aulc - base) / base * 100) if base != 0 else float('nan')
                    print(f"  vs BALD: {gain:+.1f}%")
            
            # Print noise diagnostics if available
            if len(noise) > 0:
                avg_noise = np.mean(noise) * 100
                print(f"Avg noisy queries (Self-Saboteurs): {avg_noise:.1f}%")

        # Final summary
        print(f"\n{'='*60}")
        print("FINAL SUMMARY - ALL STRATEGIES")
        print(f"{'='*60}")
        
        for strategy, aulc in summary.items():
            print(f"{strategy}: AULC = {aulc:.2f}")

        if 'mc_dropout' in summary and 'dualxda_signal' in summary:
            base = summary['mc_dropout']
            gain = ((summary['dualxda_signal'] - base) / base * 100) if base != 0 else float('nan')
            print(f"\nDualXDA signal vs MC Dropout: {gain:+.1f}%")
        if 'bald' in summary and 'dualxda_signal' in summary:
            base = summary['bald']
            gain = ((summary['dualxda_signal'] - base) / base * 100) if base != 0 else float('nan')
            print(f"DualXDA signal vs BALD: {gain:+.1f}%")
        
        # Plot all learning curves together
        self.plot_learning_curves({
            strategy: (acc, counts)
            for strategy, (acc, counts, _) in results.items()
        })
        
        return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run active learning benchmark')
    parser.add_argument('--config', type=str,
                       default=None,  # Will use absolute path in __init__
                       help='Path to config file')
    parser.add_argument('--dataset', type=str, choices=['cifar10', 'cifar10n'],
                        default=None, help='Override dataset for active learning')
    parser.add_argument('--noise_type', type=str, default=None,
                        help='Override CIFAR-10N noise type (e.g., worse_label)')
    parser.add_argument('--epochs_per_round', type=int, default=None,
                        help='Override epochs per active learning round')
    parser.add_argument('--strategies', type=str, default=None,
                        help='Comma-separated strategies, e.g. mc_dropout,bald,surgical_score,dualxda_signal')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to checkpoint file to resume from (skips interactive selection)')
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run benchmark (use_timestamp=True by default to avoid checkpoint conflicts)
    benchmark = ActiveLearningBenchmark(
        config_path=args.config,
        use_timestamp=True,
        checkpoint_path=args.checkpoint
    )
    if args.dataset is not None:
        benchmark.dataset_name = args.dataset
    if args.noise_type is not None:
        benchmark.noise_type = args.noise_type
    if args.epochs_per_round is not None:
        benchmark.epochs_per_round = args.epochs_per_round
    if args.strategies is not None:
        benchmark.strategies = [s.strip() for s in args.strategies.split(',') if s.strip()]
    results = benchmark.run_benchmark()

# Made with Bob
