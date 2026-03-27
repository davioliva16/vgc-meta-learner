
from preprocessor import load_processed_data, get_teams, encode_teams
from itertools import combinations
import numpy as np



def create_training_data(encoded_teams):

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
            yield known, targets
    
    X = np.zeros((len(encoded_teams) * 15, 4), dtype=np.int32)
    y = np.zeros((len(encoded_teams) * 15, 2), dtype=np.int32)

    for i, team in enumerate(encoded_teams):
        for j, (known, targets) in enumerate(split_combinations(team)):
            X[i * 15 + j] = known
            y[i * 15 + j] = targets

    return X, y
    

def create_dataset(regulation = 'sv_reg_F'):

    teams = get_teams(regulation)

    processed_data = load_processed_data(regulation)
    vocab = processed_data['vocab']

    encoded_teams = encode_teams(teams, vocab)

    X, y = create_training_data(encoded_teams)

    print(f"X shape: {X.shape}, y shape: {y.shape}")


if __name__ == '__main__':
    
    create_dataset()





    