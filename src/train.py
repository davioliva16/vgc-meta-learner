


from preprocessor import load_processed_data, get_teams, encode_teams

from itertools import combinations
import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm
import random
import matplotlib.pyplot as plt


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def create_training_data(encoded_teams, vocab_size):

    num_permutations = 30  # 15 combinations * 2 (original + reversed)

    def split_combinations(team):
        """
        Given a team of 6, yield all (known_4, targets_2) splits.
        There are C(6,4) = 15 combinations.
        """
        indices = range(len(team))

        for known_idx in combinations(indices, 4):
            target_idx = tuple(i for i in indices if i not in known_idx)
            known = [team[i] for i in known_idx]
            targets = [team[i] for i in target_idx]
            random.shuffle(known)
            yield known, targets

    def one_hot(indices, size):
        vec = np.zeros(len(indices) * size, dtype=np.float32)
        for k, idx in enumerate(indices):
            vec[k * size + idx] = 1.0
        return vec

    X = np.zeros((len(encoded_teams) * num_permutations, 4 * vocab_size), dtype=np.float32)
    y = np.zeros((len(encoded_teams) * num_permutations, 2), dtype=np.int32)

    for i, team in enumerate(encoded_teams):
        for j, (known, targets) in enumerate(split_combinations(team)):
            encoded = one_hot(known, vocab_size)
            X[i * num_permutations + j * 2]     = encoded
            y[i * num_permutations + j * 2]     = targets
            X[i * num_permutations + j * 2 + 1] = encoded
            y[i * num_permutations + j * 2 + 1] = targets[::-1]  # reversed

    return X, y
    

def create_dataset(regulation = 'sv_reg_F'):

    teams = get_teams(regulation)

    processed_data = load_processed_data(regulation)
    vocab = processed_data['vocab']

    encoded_teams = encode_teams(teams, vocab)

    X, y = create_training_data(encoded_teams, len(vocab))

    print(f"X shape: {X.shape}, y shape: {y.shape}")

    return X, y


class TeamPredictor(nn.Module):
    def __init__(self, vocab_size, hidden_dim=512):
        super(TeamPredictor, self).__init__()
        self.fc1 = nn.Linear(4 * vocab_size, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim//2)

        self.net = nn.Sequential(
            self.fc1,
            nn.ReLU(),
            nn.Dropout(0.3),
            self.fc2,
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        self.head1 = nn.Linear(hidden_dim//2, vocab_size)
        self.head2 = nn.Linear(hidden_dim//2, vocab_size)

    def forward(self, x):
        x = self.net(x)

        return self.head1(x), self.head2(x)

class TeamDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def split_dataset(X, y):
    dataset = TeamDataset(X, y)
    test_size  = int(0.1 * len(dataset))
    val_size   = int(0.1 * len(dataset))
    train_size = len(dataset) - val_size - test_size
    train_set, val_set, test_set = random_split(
        dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    return train_set, val_set, test_set


def train_model(train_set, val_set, vocab_size, epochs=50, batch_size=256, lr=1e-3):
    g = torch.Generator()
    g.manual_seed(42)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, generator=g)
    val_loader   = DataLoader(val_set,   batch_size=batch_size)

    model = TeamPredictor(vocab_size)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    train_losses, val_losses = [], []

    epoch_bar = tqdm(range(1, epochs + 1), desc="Training", unit="epoch")
    for _ in epoch_bar:
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            out1, out2 = model(X_batch)
            loss = criterion(out1, y_batch[:, 0]) + criterion(out2, y_batch[:, 1])
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(X_batch)
        train_loss /= len(train_set)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                out1, out2 = model(X_batch)
                loss = criterion(out1, y_batch[:, 0]) + criterion(out2, y_batch[:, 1])
                val_loss += loss.item() * len(X_batch)
        val_loss /= len(val_set)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        epoch_bar.set_postfix(train=f"{train_loss:.4f}", val=f"{val_loss:.4f}")

    return model, train_losses, val_losses


def plot_losses(train_losses, val_losses, save_path):
    epochs = range(1, len(train_losses) + 1)
    plt.figure()
    plt.plot(epochs, train_losses, label="train")
    plt.plot(epochs, val_losses,   label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Saved loss plot to {save_path}")


def evaluate_usage_baseline(test_set, vocab, usage):
    """
    Sanity-check baseline: for each test sample, predict the 2 most-used species
    (by usage.json rate) that are not already in the known 4.

    Uses the same order-invariant scoring as evaluate().

    Returns:
        exact_pair_acc  — fraction of samples where both baseline picks are correct (as a set)
        any_correct_acc — fraction of samples where at least one baseline pick is correct
    """
    vocab_size = len(vocab)

    # Pre-sort all species indices by usage rate descending (computed once)
    usage_ranked = sorted(vocab.keys(), key=lambda s: usage.get(s, 0.0), reverse=True)
    usage_ranked_idx = [vocab[s] for s in usage_ranked]

    exact_correct = 0
    any_correct   = 0

    for i in range(len(test_set)):
        x, y = test_set[i]

        # Decode the 4 known indices from the flat one-hot vector
        known = {
            int(x[k * vocab_size : (k + 1) * vocab_size].argmax())
            for k in range(4)
        }

        # Pick the top 2 most-used species not already in the known 4
        picks = []
        for idx in usage_ranked_idx:
            if idx not in known:
                picks.append(idx)
            if len(picks) == 2:
                break

        predicted = set(picks)
        target    = {y[0].item(), y[1].item()}

        if predicted == target:
            exact_correct += 1
        if predicted & target:
            any_correct += 1

    total = len(test_set)
    return exact_correct / total, any_correct / total


def evaluate(model, test_set, batch_size=256):
    """
    Compute order-invariant pair accuracy on the test set.

    A sample is correct if the predicted {slug1, slug2} matches the target
    {slug1, slug2} as a set — flipped predictions are not penalised.

    Returns:
        exact_pair_acc  — fraction of samples where both picks are correct (as a set)
        any_correct_acc — fraction of samples where at least one pick is correct
    """
    loader = DataLoader(test_set, batch_size=batch_size)
    model.eval()

    exact_correct = 0
    any_correct   = 0
    total         = 0

    with torch.no_grad():
        for X_batch, y_batch in loader:
            out1, out2 = model(X_batch)
            pred1 = out1.argmax(dim=1)
            pred2 = out2.argmax(dim=1)

            for p1, p2, t1, t2 in zip(pred1, pred2, y_batch[:, 0], y_batch[:, 1]):
                predicted = {p1.item(), p2.item()}
                target    = {t1.item(), t2.item()}
                if predicted == target:
                    exact_correct += 1
                if predicted & target:
                    any_correct += 1
            total += len(X_batch)

    return exact_correct / total, any_correct / total


if __name__ == '__main__':
    set_seed(42)
    parser = argparse.ArgumentParser()
    parser.add_argument('--regulation', '-r', type=str, default='sv_reg_F')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()

    X, y = create_dataset(args.regulation)
    vocab_size = X.shape[1] // 4
    train_set, val_set, test_set = split_dataset(X, y)

    model, train_losses, val_losses = train_model(train_set, val_set, vocab_size,
                        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)

    os.makedirs(f"models/{args.regulation}", exist_ok=True)
    torch.save(model.state_dict(), f"models/{args.regulation}/v1.pt")
    print(f"Saved models/{args.regulation}/v1.pt")

    test_X = torch.stack([test_set[i][0] for i in range(len(test_set))])
    test_y = torch.stack([test_set[i][1] for i in range(len(test_set))])

    print(f"Saved models/{args.regulation}/test_set.pt  ({len(test_set)} samples)")

    plot_losses(train_losses, val_losses, f"models/{args.regulation}/loss.png")

    processed_data = load_processed_data(args.regulation)
    vocab = processed_data['vocab']
    usage = processed_data['usage']

    base_exact, base_any = evaluate_usage_baseline(test_set, vocab, usage)
    exact_acc,  any_acc  = evaluate(model, test_set)

    print(f"\n{'':30s} {'exact-pair':>10s}  {'any-correct':>11s}")
    print(f"{'Usage baseline':30s} {base_exact:>10.3%}  {base_any:>11.3%}")
    print(f"{'Model (v1)':30s} {exact_acc:>10.3%}  {any_acc:>11.3%}")





    