from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List

import chess


def _render_board(board: chess.Board) -> str:
    rows = str(board).splitlines()
    rendered = []
    for rank_idx, row in enumerate(rows):
        rendered.append(f"{8 - rank_idx} {row}")
    rendered.append("  a b c d e f g h")
    return "\n".join(rendered)


def _clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


def _select_game_payload(payload: Dict, game_index: int) -> Dict:
    games = payload.get("games")
    if isinstance(games, list):
        if not games:
            raise ValueError("No games found in payload.")
        idx = max(0, min(game_index, len(games) - 1))
        return games[idx]
    return payload


def _load_states(payload: Dict, game_index: int) -> tuple[List[chess.Board], List[Dict]]:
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


def _print_frame(states: List[chess.Board], moves: List[Dict], idx: int):
    _clear_screen()
    board = states[idx]
    total = len(moves)
    print(f"Visualizer | ply {idx}/{total}")
    print("")
    print(_render_board(board))
    print("")

    if idx == 0:
        print("Move: <start position>")
    else:
        mv = moves[idx - 1]
        print(f"Move: {mv.get('ply', idx)} | {mv.get('turn', '?')} ({mv.get('player', '?')}) | {mv.get('san', '?')} [{mv.get('uci', '?')}]")
    print("")
    print("Commands: [Enter/n]=next, p=prev, f=first, l=last, a=autoplay, q=quit")


def main():
    parser = argparse.ArgumentParser(description="Interactive move-by-move viewer for arena move logs")
    parser.add_argument("--moves_file", type=str, required=True, help="Path to JSON move file from arena")
    parser.add_argument("--game_index", type=int, default=0, help="Index into payload['games'] if present")
    parser.add_argument("--delay", type=float, default=0.8, help="Seconds per move during autoplay")
    args = parser.parse_args()

    with open(args.moves_file, "r", encoding="utf-8") as f:
        payload = json.load(f)

    states, moves = _load_states(payload, game_index=args.game_index)
    idx = 0
    last = len(moves)

    while True:
        _print_frame(states, moves, idx)
        cmd = input("> ").strip().lower()

        if cmd in ("", "n", "next"):
            idx = min(last, idx + 1)
        elif cmd in ("p", "prev"):
            idx = max(0, idx - 1)
        elif cmd in ("f", "first"):
            idx = 0
        elif cmd in ("l", "last"):
            idx = last
        elif cmd in ("a", "auto", "autoplay"):
            while idx < last:
                idx += 1
                _print_frame(states, moves, idx)
                time.sleep(max(0.0, args.delay))
            input("Autoplay finished. Press Enter to continue...")
        elif cmd in ("q", "quit", "exit"):
            break


if __name__ == "__main__":
    main()
