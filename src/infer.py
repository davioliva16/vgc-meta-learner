import argparse
import json
import torch
import numpy as np

from train import TeamPredictor


def load_model(regulation):
    with open(f"data/{regulation}/processed/vocab.json") as f:
        vocab = json.load(f)

    vocab_size = len(vocab)
    model = TeamPredictor(vocab_size)
    model.load_state_dict(torch.load(f"models/{regulation}/v1.pt", weights_only=True))
    model.eval()

    return model, vocab


def load_usage(regulation):
    with open(f"data/{regulation}/processed/usage.json") as f:
        usage = json.load(f)
    with open(f"data/{regulation}/processed/counts.json") as f:
        counts = json.load(f)
    return usage, counts


def one_hot(indices, vocab_size):
    vec = np.zeros(len(indices) * vocab_size, dtype=np.float32)
    for k, idx in enumerate(indices):
        vec[k * vocab_size + idx] = 1.0
    return vec


def apply_sauce(logits, usage, counts, idx_to_slug, sauce_level, max_penalty=3.0, min_usage_count=5):
    """Penalise high-usage species so lower-usage picks surface at higher sauce levels.
    Species with fewer than min_usage_count appearances are exempt from the penalty."""
    adjusted = logits.clone()
    for idx, slug in idx_to_slug.items():
        if counts.get(slug, 0) < min_usage_count:
            continue
        rate = usage.get(slug, 0.0)
        adjusted[idx] -= rate * max_penalty * sauce_level
    return adjusted


def predict(known_slugs, regulation, sauce_level=0.0, ban_list=None):
    """
    Given 4 known pokemon slugs, return the 2 predicted missing species.

    Args:
        known_slugs:  list of 4 slug strings
        regulation:   e.g. 'sv_reg_F'
        sauce_level:  0.0 = pure model, 1.0 = full sauce, 2.0+ = hipster mode
        ban_list:     optional set of slugs illegal in this regulation

    Returns:
        (slug1, slug2) predicted for slots 5 and 6
    """
    if ban_list is None:
        ban_list = set()

    model, vocab = load_model(regulation)
    usage, counts = load_usage(regulation)
    idx_to_slug = {v: k for k, v in vocab.items()}

    known_indices = [vocab[slug] for slug in known_slugs]
    x = torch.tensor(one_hot(known_indices, len(vocab))).unsqueeze(0)

    with torch.no_grad():
        logits1, logits2 = model(x)

    logits1 = logits1.squeeze(0)
    logits2 = logits2.squeeze(0)

    # Mask out known slugs and banned species
    blocked = set(known_indices) | {vocab[s] for s in ban_list if s in vocab}
    for idx in blocked:
        logits1[idx] = -float('inf')
        logits2[idx] = -float('inf')

    # Apply sauce meter
    if sauce_level > 0.0:
        logits1 = apply_sauce(logits1, usage, counts, idx_to_slug, sauce_level)
        logits2 = apply_sauce(logits2, usage, counts, idx_to_slug, sauce_level)

    pick1 = int(logits1.argmax())

    # If head 2 picks the same species as head 1, take the next highest logit
    logits2[pick1] = -float('inf')
    pick2 = int(logits2.argmax())

    return idx_to_slug[pick1], idx_to_slug[pick2]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--known', nargs=4, required=True, metavar='SLUG',
                    help='4 known pokemon slugs')
    parser.add_argument('--regulation', '-r', type=str, default='sv_reg_F')
    parser.add_argument('--sauce', type=float, default=0.0,
                        help='Sauce level: 0.0 = meta, 1.0 = creative, 2.0+ = world champ diff')
    args = parser.parse_args()

    slot5, slot6 = predict(args.known, args.regulation, sauce_level=args.sauce)
    print(f"Predicted slot 5: {slot5}")
    print(f"Predicted slot 6: {slot6}")
