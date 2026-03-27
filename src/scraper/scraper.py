"""
VGC Day 2 Team Scraper  –  full build
======================================
Scrapes day-2 (top-cut) teams for every Regulation F tournament on
limitlessvgc.com.  Pure requests + BeautifulSoup, no JS rendering.

Per Pokémon collected
---------------------
  slug      e.g. "urshifu-rapid-strike"
  name      e.g. "Rapid Strike Urshifu"
  item      e.g. "Life Orb"
  ability   e.g. "Unseen Fist"
  tera_type e.g. "Steel"
  moves     ["Surging Strikes", "Close Combat", "Aqua Jet", "Detect"]

Strategy
--------
  /tournaments/{id}        →  results table  (placement, player, 6-slug team)
  /tournaments/{id}/teams  →  teams page     (full build per mon)

Both pages are plain server-rendered HTML.  The teams page is the
canonical source for the full build; the results page gives placement.
We join on player name (unique within a tournament).

Output
------
  data/teams.json        flat list – one entry per player
  data/tournaments.json  tournament metadata

Usage
-----
  pip install requests beautifulsoup4

  python scraper.py               # all svf tournaments
  python scraper.py --limit 3     # first 3 only (good for testing)
  python scraper.py --out mydata  # custom output dir
"""

import argparse
import json
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import requests
from bs4 import BeautifulSoup, Tag

# ── config ────────────────────────────────────────────────────────────────────

BASE     = "https://limitlessvgc.com"
LIST_URL = f"{BASE}/tournaments?time=all&type=all&format=svf&region=all"
HEADERS  = {"User-Agent": "Mozilla/5.0 (VGC research scraper; educational use)"}
DELAY    = 1.2   # seconds between requests

# ── data classes ──────────────────────────────────────────────────────────────

@dataclass
class Pokemon:
    slug:      str         # "urshifu-rapid-strike"
    name:      str         # "Rapid Strike Urshifu"
    item:      str         # "Life Orb"
    ability:   str         # "Unseen Fist"
    tera_type: str         # "Steel"
    moves:     list        # ["Surging Strikes", ...]


@dataclass
class TeamEntry:
    tournament_id:   int
    tournament_name: str
    date:            str
    player_count:    int
    placement:       int
    player_name:     str
    player_id:       int
    pokemon:         list  # list of 6 Pokemon dicts


# ── HTTP helper ───────────────────────────────────────────────────────────────

def get(url: str) -> BeautifulSoup:
    r = requests.get(url, headers=HEADERS, timeout=15)
    r.raise_for_status()
    return BeautifulSoup(r.text, "html.parser")


# ── step 1: tournament list ───────────────────────────────────────────────────

def fetch_tournament_list() -> list:
    print(f"Fetching tournament list ...")
    soup = get(LIST_URL)

    seen = set()
    tournaments = []

    for a in soup.select('a[href^="/tournaments/"]'):
        href = a["href"]
        if not re.fullmatch(r"/tournaments/\d+", href):
            continue
        tid = int(href.split("/")[2])
        if tid in seen:
            continue
        seen.add(tid)

        name     = a.get_text(strip=True)
        row      = a.find_parent("tr") or a.find_parent("li") or a.find_parent("div")
        row_text = row.get_text(" ", strip=True) if row else ""

        date_m = re.search(r"\d{1,2}(?:st|nd|rd|th)?\s+\w+\s+\d{2,4}", row_text)
        date   = date_m.group(0) if date_m else ""

        pc_m         = re.search(r"\b(\d{2,4})\s*(?:Players?)?", row_text)
        player_count = int(pc_m.group(1)) if pc_m else 0

        tournaments.append({"id": tid, "name": name, "date": date, "player_count": player_count})

    print(f"  Found {len(tournaments)} tournaments")
    return tournaments


# ── step 2: results page  →  placement + player id ───────────────────────────

def scrape_results(tournament_id: int) -> dict:
    """
    Returns {player_name: {placement, player_id}} for every day-2 player.
    Used to join placement onto the full build from the teams page.
    """
    soup  = get(f"{BASE}/tournaments/{tournament_id}")
    table = soup.find("table")
    if not table:
        return {}

    lookup = {}
    for tr in table.find_all("tr")[1:]:
        tds = tr.find_all("td")
        if len(tds) < 4:
            continue
        try:
            placement = int(tds[0].get_text(strip=True))
        except ValueError:
            continue

        player_a = tds[1].find("a", href=re.compile(r"/players/\d+"))
        if not player_a:
            continue
        name = player_a.get_text(strip=True)
        pid  = int(re.search(r"/players/(\d+)", player_a["href"]).group(1))

        lookup[name] = {"placement": placement, "player_id": pid}

    return lookup


# ── step 3: teams page  →  full build per player ─────────────────────────────

def _parse_pokemon_block(block: Tag) -> Pokemon | None:
    """
    Parse a single Pokémon card block from the teams page.

    The block's text looks like (after stripping whitespace):
        Iron Crown
        Booster Energy
        Ability: Quark Drive
        Tera Type: Water
        Expanding Force
        Tachyon Cutter
        Calm Mind
        Protect

    The pokemon slug comes from the <a href="/pokemon/{slug}"> link.
    The item comes from the item <img> alt attribute, or from the text
    node that appears between the pokemon name link and "Ability:".
    Moves are the four <li> elements.
    """
    # ── slug + display name ──────────────────────────────────────────────────
    poke_link = block.find("a", href=re.compile(r"/pokemon/"))
    if not poke_link:
        return None
    slug = poke_link["href"].split("/pokemon/")[1]
    name = poke_link.get_text(strip=True)

    # ── item  ────────────────────────────────────────────────────────────────
    # Preferred: <div class="item">Booster Energy</div>
    # Fallback: img alt, then text-line scan
    item = ""
    item_div = block.find("div", class_="item")
    if item_div:
        item = item_div.get_text(strip=True)
    if not item:
        item_img = block.find("img", src=re.compile(r"/sprites/items/"))
        if item_img:
            item = (item_img.get("alt") or "").strip()
    if not item:
        lines = [t.strip() for t in block.get_text("\n").splitlines() if t.strip()]
        for i, line in enumerate(lines):
            if line.startswith("Ability:"):
                if i > 0:
                    item = lines[i - 1]
                break

    # ── ability ──────────────────────────────────────────────────────────────
    # Preferred: <div class="ability">Ability: Quark Drive</div>
    ability = ""
    ability_div = block.find("div", class_="ability")
    if ability_div:
        ability = ability_div.get_text(strip=True).removeprefix("Ability:").strip()
    if not ability:
        ability_text = block.find(string=re.compile(r"^Ability:"))
        if ability_text:
            ability = ability_text.strip().removeprefix("Ability:").strip()
    if not ability:
        for line in block.get_text("\n").splitlines():
            if line.strip().startswith("Ability:"):
                ability = line.strip().removeprefix("Ability:").strip()
                break

    # ── tera type ────────────────────────────────────────────────────────────
    # Preferred: <div class="tera">Tera Type: Water</div>
    tera_type = ""
    tera_div = block.find("div", class_="tera")
    if tera_div:
        tera_type = tera_div.get_text(strip=True).removeprefix("Tera Type:").strip()
    if not tera_type:
        tera_text = block.find(string=re.compile(r"^Tera Type:"))
        if tera_text:
            tera_type = tera_text.strip().removeprefix("Tera Type:").strip()
    if not tera_type:
        for line in block.get_text("\n").splitlines():
            if line.strip().startswith("Tera Type:"):
                tera_type = line.strip().removeprefix("Tera Type:").strip()
                break

    # ── moves ────────────────────────────────────────────────────────────────
    moves = [li.get_text(strip=True) for li in block.find_all("li")]

    return Pokemon(
        slug=slug,
        name=name,
        item=item,
        ability=ability,
        tera_type=tera_type,
        moves=moves,
    )


def _find_player_blocks(soup: BeautifulSoup) -> list[tuple[str, int, list[Tag]]]:
    """
    Returns list of (player_name, placement, [6 pokemon blocks]).

    The teams page uses:
        <div class="teamlist-toggle" data-target="team-N">1st Dylan Matthews</div>
        <div class="hidden" data-name="team-N">
            <div class="teamlist">
                <div class="teamlist-pokemon">
                    <div class="pkmn" data-id="..."> ... </div>
                    ...
    """
    results = []
    ordinal_re = re.compile(r"^(\d+)(?:st|nd|rd|th)\s+(.+)$", re.IGNORECASE)

    for toggle in soup.find_all("div", class_="teamlist-toggle"):
        text = toggle.get_text(strip=True)
        m = ordinal_re.match(text)
        if not m:
            continue
        placement   = int(m.group(1))
        player_name = m.group(2).strip()

        # The team content div is the next sibling div with data-name
        content = toggle.find_next_sibling("div")
        if not content:
            continue

        pokemon_blocks = content.find_all("div", class_="pkmn")
        if pokemon_blocks:
            results.append((player_name, placement, pokemon_blocks))

    return results


def scrape_teams_page(tournament: dict) -> list[TeamEntry]:
    """
    Main entry point per tournament.  Scrapes /tournaments/{id}/teams for
    full builds, cross-references /tournaments/{id} for player IDs.
    """
    tid  = tournament["id"]
    soup = get(f"{BASE}/tournaments/{tid}/teams")

    # Placement + player_id lookup from results page
    placement_lookup = scrape_results(tid)
    time.sleep(DELAY)

    player_blocks = _find_player_blocks(soup)
    if not player_blocks:
        print(f"  !! Could not parse player blocks for tournament {tid}")
        return []

    entries = []
    for player_name, page_placement, poke_blocks in player_blocks:

        # Parse each pokemon block
        mons = []
        for block in poke_blocks:
            mon = _parse_pokemon_block(block)
            if mon:
                mons.append(mon)

        if len(mons) != 6:
            # Skip if we couldn't get a complete 6-mon team
            continue

        # Merge placement/player_id from results page
        meta      = placement_lookup.get(player_name, {})
        placement = meta.get("placement", page_placement)
        player_id = meta.get("player_id", 0)

        entries.append(TeamEntry(
            tournament_id   = tournament["id"],
            tournament_name = tournament["name"],
            date            = tournament["date"],
            player_count    = tournament["player_count"],
            placement       = placement,
            player_name     = player_name,
            player_id       = player_id,
            pokemon         = [asdict(m) for m in mons],
        ))

    return entries


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="Max tournaments to scrape (default: all)")
    ap.add_argument("--out", type=str, default="data",
                    help="Output directory (default: ./data)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tournaments = fetch_tournament_list()
    if args.limit:
        tournaments = tournaments[:args.limit]

    all_entries  = []
    scraped_meta = []

    for t in tournaments:
        print(f"\n[{t['id']}] {t['name']}  ({t['date']}, {t['player_count']} players)")
        try:
            entries = scrape_teams_page(t)
            print(f"  -> {len(entries)} full team builds scraped")
            all_entries.extend(entries)
            scraped_meta.append(t)
        except Exception as e:
            print(f"  !! ERROR: {e}")
        time.sleep(DELAY)

    with open(out / "teams.json", "w") as f:
        json.dump([asdict(e) for e in all_entries], f, indent=2)

    with open(out / "tournaments.json", "w") as f:
        json.dump(scraped_meta, f, indent=2)

    print(f"\n{'─' * 50}")
    print(f"Tournaments : {len(scraped_meta)}")
    print(f"Team entries: {len(all_entries)}")
    print(f"Total mons  : {len(all_entries) * 6}")
    print(f"Saved to    : {out}/")


if __name__ == "__main__":
    main()
