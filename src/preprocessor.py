import json
import os
import pprint
import numpy as np

from numpy import argmax

def get_teams(regulation = 'sv_reg_F'):
    with open(os.path.join('data', regulation, 'raw', 'teams.json'), 'r') as f:
        teams = json.load(f)
    return teams

def make_vocabulary(teams):
    vocab = set()
    for team in teams:
        for pokemon in team['pokemon']:
            vocab.add(pokemon['slug'])

    vocab.add('missingno')

    return {slug: idx for idx, slug in enumerate(sorted(vocab))}

def make_usage_percentage(teams):
    counts = {}
    for team in teams:
        for pokemon in team['pokemon']:
            slug = pokemon['slug']
            counts[slug] = counts.get(slug, 0) + 1
    total_teams = len(teams)
    usage = {slug: count / total_teams for slug, count in counts.items()}
    return usage, counts

def create_normalized_success_rate(teams):
    # player_count in the raw data is scraped unreliably; derive the true
    # tournament size from the max placement actually observed per tournament.
    max_placement_per_tournament = {}
    for team in teams:
        tid = team['tournament_id']
        if tid not in max_placement_per_tournament or team['placement'] > max_placement_per_tournament[tid]:
            max_placement_per_tournament[tid] = team['placement']

    success_rate = {}
    for team in teams:
        placement = team['placement']
        max_placement = max_placement_per_tournament[team['tournament_id']]

        # Normalize placement to [0, 1]: 1.0 = 1st, 0.0 = last
        if max_placement > 1:
            score = 1.0 - (placement - 1) / (max_placement - 1)
        else:
            score = 1.0

        for pokemon in team['pokemon']:
            slug = pokemon['slug']
            if slug not in success_rate:
                success_rate[slug] = {'score_sum': 0.0, 'total': 0}
            success_rate[slug]['score_sum'] += score
            success_rate[slug]['total'] += 1

    for slug in success_rate:
        success_rate[slug] = success_rate[slug]['score_sum'] / success_rate[slug]['total']
    return success_rate

def save_data(regulation, data):
    output_dir = os.path.join('data', regulation, 'processed')
    os.makedirs(output_dir, exist_ok=True)
    for key, value in data.items():
        with open(os.path.join(output_dir, f'{key}.json'), 'w') as f:
            json.dump(value, f, indent=2)

def encode_teams(teams, vocab):

    encoded_teams = np.zeros((len(teams), 6), dtype=np.int32)
    
    for i, team in enumerate(teams):
        for j, pokemon in enumerate(team['pokemon']):
            if pokemon['slug'] not in vocab:
                print(f"Warning: Pokemon slug '{pokemon['slug']}' not found in vocabulary. Encoding as 'missingno'.")
                pokemonIdx = vocab['missingno']
            else:
                pokemonIdx = vocab[pokemon['slug']]

            encoded_teams[i, j] = pokemonIdx

    return encoded_teams

def load_processed_data(regulation):
    input_dir = os.path.join('data', regulation, 'processed')
    if os.listdir(input_dir) == []:
        raise ValueError(f"No processed data found for regulation '{regulation}'. Please run the preprocessor first.")
    data = {}
    for filename in os.listdir(input_dir):
        if filename.endswith('.json'):
            key = filename[:-5]  # Remove .json extension
            with open(os.path.join(input_dir, filename), 'r') as f:
                data[key] = json.load(f)
    return data



if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--regulation', '-r', type=str, default='sv_reg_F')
    args = parser.parse_args()

    regulation = args.regulation

    teams = get_teams(regulation=regulation)
    vocab = make_vocabulary(teams)
    usage, counts = make_usage_percentage(teams)
    success_rate = create_normalized_success_rate(teams)
    data = {'vocab': vocab, 'usage': usage, 'counts': counts, 'success_rate': success_rate}
    save_data(regulation, data)
