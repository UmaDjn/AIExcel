"""Ask a few multiple-choice questions and recommend songs from songs_data.csv.

Keep this script beside songs_data.csv and artistname.csv, then run:
    python mood_song_recommender.py

Uses only Python's standard library. The UI does not ask for age or personal data.
"""

from __future__ import annotations

import csv
import random
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk


BASE_DIR = Path(__file__).resolve().parent
SONGS_FILE = BASE_DIR / "songs_data.csv"
ARTISTS_FILE = BASE_DIR / "artistname.csv"

# Five quick answers contribute mood signals. The strongest combined signal
# is matched to a mood label present in the user's song collection.
QUESTIONS = [
    (
        "Pick your soundtrack energy:",
        ["Quiet sunrise", "Steady cruise", "Colorful dance scene", "Hero moment"],
    ),
    (
        "What feeling is visiting today?",
        ["Calm", "Thoughtful", "Cheerful", "Confident", "Dreamy", "Intense"],
    ),
    (
        "Choose your adventure pace:",
        ["Slow stroll", "Easygoing", "Full speed", "Surprise me"],
    ),
    (
        "What should the music help you do?",
        ["Unwind", "Feel uplifted", "Focus", "Move around", "Take me somewhere new"],
    ),
    (
        "Pick a scene for your imaginary music video:",
        ["Stars over a quiet lake", "A sunny road trip", "A big team victory", "A mysterious night walk"],
    ),
]

ANSWER_MOODS = {
    "Quiet sunrise": {"Relaxing": 3, "Smooth": 2, "Warm": 1, "Dreamy": 1},
    "Steady cruise": {"Reflective": 3, "Sophisticated": 2, "Soulful": 1, "Storytelling": 1},
    "Colorful dance scene": {"Upbeat": 3, "Happy": 2, "Energetic": 2, "Uplifting": 2},
    "Hero moment": {"Empowering": 3, "Epic": 2, "Dramatic": 2, "Intense": 2},
    "Calm": {"Relaxing": 2, "Smooth": 2, "Warm": 1},
    "Thoughtful": {"Reflective": 2, "Sophisticated": 2, "Soulful": 1, "Storytelling": 1},
    "Cheerful": {"Happy": 2, "Upbeat": 2, "Uplifting": 2},
    "Confident": {"Empowering": 2, "Cool": 1, "Epic": 1},
    "Dreamy": {"Dreamy": 3, "Cinematic": 1, "Relaxing": 1},
    "Intense": {"Intense": 2, "Aggressive": 2, "Rebellious": 1, "Epic": 1},
    "Slow stroll": {"Relaxing": 1, "Smooth": 1, "Bluesy": 1, "Soulful": 1},
    "Easygoing": {"Warm": 1, "Reflective": 1, "Upbeat": 1},
    "Full speed": {"Energetic": 2, "Upbeat": 1, "Rebellious": 1, "Aggressive": 1},
    "Surprise me": {},
    "Unwind": {"Relaxing": 3, "Smooth": 1, "Dreamy": 1},
    "Feel uplifted": {"Uplifting": 3, "Upbeat": 2, "Empowering": 1, "Happy": 1},
    "Focus": {"Sophisticated": 2, "Cinematic": 1, "Smooth": 1, "Reflective": 1},
    "Move around": {"Energetic": 3, "Upbeat": 2, "Rebellious": 1},
    "Take me somewhere new": {},
    "Stars over a quiet lake": {"Dreamy": 2, "Relaxing": 2, "Cinematic": 1},
    "A sunny road trip": {"Uplifting": 2, "Warm": 1, "Upbeat": 1},
    "A big team victory": {"Empowering": 2, "Epic": 2, "Energetic": 1},
    "A mysterious night walk": {"Dreamy": 1, "Dramatic": 2, "Reflective": 1, "Cinematic": 1},
}

MOOD_FAMILIES = {
    "calm": ["relaxing", "smooth", "warm", "bluesy"],
    "reflective": ["reflective", "sophisticated", "storytelling", "soulful"],
    "joyful": ["happy", "upbeat", "uplifting", "energetic"],
    "confident": ["empowering", "cool", "epic"],
    "dreamy": ["dreamy", "cinematic"],
    "intense": ["intense", "aggressive", "rebellious", "dramatic"],
}


def load_artists() -> set[str]:
    """Load the artist allow-list; if unavailable, rely on the song file."""
    if not ARTISTS_FILE.exists():
        return set()
    with ARTISTS_FILE.open("r", encoding="utf-8-sig", newline="") as file:
        return {line.strip().casefold() for line in file if line.strip()}


def load_songs() -> list[dict[str, str]]:
    if not SONGS_FILE.exists():
        raise FileNotFoundError(f"Could not find {SONGS_FILE.name} beside this script.")
    allowed_artists = load_artists()
    with SONGS_FILE.open("r", encoding="utf-8-sig", newline="") as file:
        songs = list(csv.DictReader(file))

    cleaned: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for song in songs:
        song = {key: (value or "").strip() for key, value in song.items()}
        title, artist = song.get("songname", ""), song.get("artistname", "")
        if not title or not artist:
            continue
        if allowed_artists and artist.casefold() not in allowed_artists:
            continue
        key = (title.casefold(), artist.casefold())
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(song)
    if not cleaned:
        raise ValueError("No usable songs found. Check the CSV headers and artist list.")
    return cleaned


def recommend_mood(answers: list[str], songs: list[dict[str, str]]) -> tuple[str, list[dict[str, str]]]:
    scores: dict[str, int] = {}
    for answer in answers:
        for mood, points in ANSWER_MOODS.get(answer, {}).items():
            scores[mood.casefold()] = scores.get(mood.casefold(), 0) + points

    available_moods = {song.get("mood", "").casefold() for song in songs}
    matching = [(score, mood) for mood, score in scores.items() if mood in available_moods]
    if matching:
        best_score = max(score for score, _ in matching)
        top_moods = {mood for score, mood in matching if score == best_score}
        candidates = [song for song in songs if song.get("mood", "").casefold() in top_moods]
        label = ", ".join(sorted(mood.title() for mood in top_moods))
    else:
        # A tie or all-neutral answers can still produce a useful recommendation.
        preferred_family = next(
            (family for answer, family in [
                ("Calm", "calm"), ("Thoughtful", "reflective"), ("Cheerful", "joyful"),
                ("Confident", "confident"), ("Dreamy", "dreamy"), ("Intense", "intense"),
            ] if answer in answers),
            "joyful",
        )
        family_moods = set(MOOD_FAMILIES[preferred_family])
        candidates = [song for song in songs if song.get("mood", "").casefold() in family_moods]
        label = preferred_family.title()
    if not candidates:
        candidates = songs
        label = "A mix of moods"
    return label, candidates


class RecommenderApp(tk.Tk):
    def __init__(self, songs: list[dict[str, str]]) -> None:
        super().__init__()
        self.songs = songs
        self.title("Mood Song Recommender")
        self.geometry("620x700")
        self.minsize(520, 620)

        outer = ttk.Frame(self, padding=22)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="Find a song for your mood", font=("Segoe UI", 18, "bold")).pack(anchor="w")
        ttk.Label(
            outer,
            text="Choose the closest answers. There are no right or wrong choices.",
            wraplength=560,
        ).pack(anchor="w", pady=(5, 18))

        self.choices: list[tk.StringVar] = []
        for prompt, options in QUESTIONS:
            group = ttk.Frame(outer)
            group.pack(fill="x", pady=6)
            ttk.Label(group, text=prompt, font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 4))
            value = tk.StringVar(value="Choose an answer")
            self.choices.append(value)
            ttk.Combobox(
                group,
                textvariable=value,
                values=["Choose an answer", *options],
                state="readonly",
            ).pack(fill="x")

        ttk.Button(outer, text="Recommend a song", command=self.show_recommendation).pack(anchor="w", pady=(16, 12))
        self.result = ttk.Label(outer, text="", wraplength=560, justify="left", font=("Segoe UI", 10))
        self.result.pack(anchor="w", fill="x")

    def show_recommendation(self) -> None:
        answers = [choice.get() for choice in self.choices]
        if "Choose an answer" in answers:
            messagebox.showinfo("A few more choices", "Please choose one option for each question.")
            return
        mood, candidates = recommend_mood(answers, self.songs)
        picks = random.sample(candidates, min(3, len(candidates)))
        lines = [f"Your answers point toward: {mood}", ""]
        for index, song in enumerate(picks, start=1):
            details = [song.get("artistname", ""), song.get("genre", ""), song.get("mood", "")]
            details = [detail for detail in details if detail]
            lines.append(f"{index}. {song.get('songname', 'Unknown title')} — {song.get('artistname', 'Unknown artist')}")
            if details:
                lines.append(f"   {' · '.join(details[1:]) if len(details) > 1 else details[0]}")
        lines.extend(["", "Pick whichever feels right to you."])
        self.result.configure(text="\n".join(lines))


def main() -> None:
    try:
        songs = load_songs()
    except (OSError, ValueError, csv.Error) as error:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Could not load songs", str(error))
        root.destroy()
        return
    app = RecommenderApp(songs)
    app.mainloop()


if __name__ == "__main__":
    main()
