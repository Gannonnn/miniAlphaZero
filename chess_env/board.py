from typing import Optional, Tuple
import numpy as np
import python-chess

from config import BOARD_CHANNELS, BOARD_SIZE, NUM_SQUARES, POLICY_SIZE, PROMOTION_PIECES

PIECE_TYPES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]


def encode_board(board: chess.Board) -> np.ndarray:
    """Encodes a chess.Board to planes (13, 8, 8).
    12 planes: white P,N,B,R,Q,K then black P,N,B,R,Q,K; + 1 plane for side to move (all ones if white to move).
    """
    planes = np.zeros((BOARD_CHANNELS, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)

    # White pieces (0..5), Black pieces (6..11)
    for color, color_offset in [(chess.WHITE, 0), (chess.BLACK, 6)]:
        for i, pt in enumerate(PIECE_TYPES):
            bitboard = board.pieces(pt, color)
            for sq in bitboard:
                r = 7 - chess.square_rank(sq)
                c = chess.square_file(sq)
                planes[color_offset + i, r, c] = 1.0

    # Side to move plane
    if board.turn == chess.WHITE:
        planes[12, :, :] = 1.0

    return planes


# Move encoding: index = (from*64 + to) * 5 + promo_index
# promo_index: 0=None, 1=n, 2=b, 3=r, 4=q

PROMO_TO_INDEX = {None: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}
INDEX_TO_PROMO = {v: k for k, v in PROMO_TO_INDEX.items()}


def move_to_index(move: chess.Move) -> int:
    promo_index = 0
    if move.promotion is not None:
        promo_index = PROMO_TO_INDEX.get(move.promotion, 0)
    idx = (move.from_square * NUM_SQUARES + move.to_square) * len(PROMOTION_PIECES) + promo_index
    return idx


def index_to_move(index: int, board: chess.Board) -> Optional[chess.Move]:
    base, promo_index = divmod(index, len(PROMOTION_PIECES))
    from_to, _ = divmod(base, 1)  # no-op, keep style
    from_sq, to_sq = divmod(from_to, NUM_SQUARES)
    promotion = INDEX_TO_PROMO.get(promo_index)
    move = chess.Move(from_sq, to_sq, promotion=promotion)
    if move in board.legal_moves:
        return move
    # Some indices might be illegal (e.g., promotion where not applicable)
    return None


def legal_move_mask(board: chess.Board) -> np.ndarray:
    mask = np.zeros((POLICY_SIZE,), dtype=np.float32)
    for m in board.legal_moves:
        idx = move_to_index(m)
        if 0 <= idx < POLICY_SIZE:
            mask[idx] = 1.0
    return mask
