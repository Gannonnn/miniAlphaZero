from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import chess
import tkinter as tk


PIECE_SYMBOLS = {
    chess.PAWN: "P",
    chess.KNIGHT: "N",  # Standard chess notation avoids K/K clash with king.
    chess.BISHOP: "B",
    chess.ROOK: "R",
    chess.QUEEN: "Q",
    chess.KING: "K",
}


def _select_game_payload(payload: Dict, game_index: int) -> Dict:
    games = payload.get("games")
    if isinstance(games, list):
        if not games:
            raise ValueError("No games found in payload.")
        idx = max(0, min(game_index, len(games) - 1))
        return games[idx]
    return payload


def load_states(moves_file: Path, game_index: int) -> tuple[List[chess.Board], List[Dict]]:
    with moves_file.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    game_payload = _select_game_payload(payload, game_index)
    start_fen = game_payload.get("start_fen", chess.STARTING_FEN)
    moves = game_payload.get("moves", [])

    board = chess.Board(start_fen)
    states = [board.copy(stack=False)]
    clean_moves: List[Dict] = []
    for idx, item in enumerate(moves, start=1):
        if isinstance(item, str):
            uci = item
            move_info = {"ply": idx, "uci": uci}
        else:
            uci = item.get("uci", "")
            move_info = dict(item)
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            raise ValueError(f"Illegal move in file: {uci}")
        san = board.san(move)
        if "san" not in move_info:
            move_info["san"] = san
        if "turn" not in move_info:
            move_info["turn"] = "white" if board.turn == chess.WHITE else "black"
        board.push(move)
        states.append(board.copy(stack=False))
        clean_moves.append(move_info)
    return states, clean_moves


class ChessVisualizerGUI:
    def __init__(self, root: tk.Tk, states: List[chess.Board], moves: List[Dict]):
        self.root = root
        self.states = states
        self.moves = moves
        self.index = 0
        self.autoplay_after_id: str | None = None

        self.root.title("miniAlphaZero Move Visualizer")
        self.root.geometry("700x760")
        self.root.configure(bg="#1f2430")

        self.light_square = "#e8d7bc"
        self.dark_square = "#7e8a97"
        # Slightly gray white-piece text for readability on light squares.
        self.white_piece_color = "#877b6b"
        self.black_piece_color = "#1a1a1a"

        self.info_var = tk.StringVar(value="Position 0 (start)")
        self.info_label = tk.Label(
            root,
            textvariable=self.info_var,
            font=("Consolas", 13),
            bg="#1f2430",
            fg="#e6edf3",
        )
        self.info_label.pack(pady=8)

        self.board_frame = tk.Frame(root, bd=2, relief=tk.GROOVE, bg="#1f2430")
        self.board_frame.pack(pady=8)

        self.square_labels: List[List[tk.Label]] = []
        for r in range(8):
            row_labels = []
            for c in range(8):
                bg = self.light_square if (r + c) % 2 == 0 else self.dark_square
                lbl = tk.Label(
                    self.board_frame,
                    text="",
                    width=4,
                    height=2,
                    font=("Consolas", 18, "bold"),
                    bg=bg,
                )
                lbl.grid(row=r, column=c, sticky="nsew")
                row_labels.append(lbl)
            self.square_labels.append(row_labels)

        for i in range(8):
            self.board_frame.grid_rowconfigure(i, weight=1)
            self.board_frame.grid_columnconfigure(i, weight=1)

        controls = tk.Frame(root, bg="#1f2430")
        controls.pack(pady=12)

        tk.Button(controls, text="|< First", width=10, command=self.first).grid(row=0, column=0, padx=4)
        tk.Button(controls, text="< Prev", width=10, command=self.prev).grid(row=0, column=1, padx=4)
        tk.Button(controls, text="Next >", width=10, command=self.next).grid(row=0, column=2, padx=4)
        tk.Button(controls, text="Last >|", width=10, command=self.last).grid(row=0, column=3, padx=4)

        self.auto_button = tk.Button(controls, text="Autoplay", width=10, command=self.toggle_autoplay)
        self.auto_button.grid(row=0, column=4, padx=4)

        speed_frame = tk.Frame(root, bg="#1f2430")
        speed_frame.pack(pady=4)
        tk.Label(speed_frame, text="Autoplay delay (ms): ", bg="#1f2430", fg="#e6edf3").pack(side=tk.LEFT)
        self.delay_var = tk.IntVar(value=700)
        tk.Scale(speed_frame, from_=100, to=2000, orient=tk.HORIZONTAL, variable=self.delay_var, length=280).pack(
            side=tk.LEFT
        )

        self.render()

    def render(self):
        board = self.states[self.index]

        for r in range(8):
            for c in range(8):
                sq = chess.square(c, 7 - r)
                piece = board.piece_at(sq)
                if piece is None:
                    txt = ""
                    fg = "black"
                else:
                    base = PIECE_SYMBOLS[piece.piece_type]
                    txt = base
                    fg = self.white_piece_color if piece.color == chess.WHITE else self.black_piece_color
                self.square_labels[r][c].config(text=txt, fg=fg)

        total = len(self.moves)
        if self.index == 0:
            self.info_var.set(f"Position 0/{total} | Start position")
        else:
            mv = self.moves[self.index - 1]
            self.info_var.set(
                f"Position {self.index}/{total} | ply {mv.get('ply', self.index)} | "
                f"{mv.get('turn', '?')} ({mv.get('player', '?')}) played {mv.get('san', '?')} [{mv.get('uci', '?')}]"
            )

    def first(self):
        self.index = 0
        self.render()

    def last(self):
        self.index = len(self.moves)
        self.render()

    def prev(self):
        self.index = max(0, self.index - 1)
        self.render()

    def next(self):
        self.index = min(len(self.moves), self.index + 1)
        self.render()

    def toggle_autoplay(self):
        if self.autoplay_after_id is None:
            self.auto_button.config(text="Stop")
            self.step_autoplay()
        else:
            self.stop_autoplay()

    def stop_autoplay(self):
        if self.autoplay_after_id is not None:
            self.root.after_cancel(self.autoplay_after_id)
            self.autoplay_after_id = None
        self.auto_button.config(text="Autoplay")

    def step_autoplay(self):
        if self.index >= len(self.moves):
            self.stop_autoplay()
            return
        self.next()
        delay = max(50, int(self.delay_var.get()))
        self.autoplay_after_id = self.root.after(delay, self.step_autoplay)


def main():
    parser = argparse.ArgumentParser(description="GUI visualizer for arena last-game move logs")
    parser.add_argument("--moves_file", type=str, required=True, help="Path to JSON move file generated by arena")
    parser.add_argument("--game_index", type=int, default=0, help="Index into payload['games'] if present")
    args = parser.parse_args()

    states, moves = load_states(Path(args.moves_file), game_index=args.game_index)
    root = tk.Tk()
    app = ChessVisualizerGUI(root, states, moves)
    def _on_close():
        app.stop_autoplay()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", _on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
