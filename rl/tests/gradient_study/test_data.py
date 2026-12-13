import json
import random

import chess
import chess.pgn
import pandas as pd
import pytest

from gradient_study.prepare import (convert_training_row, normalize_benchmark_row, parse_context,
                                    position_key, prepare_data)


def puzzle(index, source="existing_rl"):
    rng = random.Random(index)
    game = chess.pgn.Game()
    board, node = game.board(), game
    for _ in range(12):
        move = rng.choice(list(board.legal_moves))
        node = node.add_main_variation(move)
        board.push(move)
    text = game.accept(chess.pgn.StringExporter(headers=False, comments=False, variations=False, columns=None))
    fen, moves = board.fen(), []
    for _ in range(4):
        move = rng.choice(list(board.legal_moves))
        moves.append(move.uci())
        board.push(move)
    return dict(PuzzleId=f"p{index}", FEN=fen, Moves=" ".join(moves), ctx=text,
                Rating=1000, _source=source)


def test_setup_move_opponent_replies_and_benchmark_roundtrip():
    raw = puzzle(55)
    converted, keys = convert_training_row(raw)
    board = chess.Board(raw["FEN"])
    board.push_uci(raw["Moves"].split()[0])
    assert position_key(parse_context(converted["prompt"]).end().board()) == position_key(board)
    assert json.loads(converted["reward_model"]["ground_truth"]) == raw["Moves"].split()[1::2]
    assert len(json.loads(converted["extra_info"]["env_replies"])) == 1
    benchmark, _ = normalize_benchmark_row(converted)
    assert benchmark["reward_model"] == converted["reward_model"]
    assert benchmark["extra_info"]["env_replies"] == converted["extra_info"]["env_replies"]
    assert len(keys) == 5


def test_data_split_excludes_sft_and_test_positions(tmp_path):
    rows = [puzzle(i) for i in range(70)] + [puzzle(100 + i, "others") for i in range(12)]
    sft = [puzzle(0, "existing_sft")]
    test, _ = convert_training_row(puzzle(1), "test_B1")
    train_csv, sft_csv, benchmark = tmp_path / "train.csv", tmp_path / "sft.csv", tmp_path / "test.parquet"
    pd.DataFrame(rows).to_csv(train_csv, index=False)
    pd.DataFrame(sft).to_csv(sft_csv, index=False)
    pd.DataFrame([test]).to_parquet(benchmark, index=False)

    class Tokenizer:
        def encode(self, text, **kwargs):
            return text.split()

    result = prepare_data(train_csv, sft_csv, [benchmark], tmp_path / "data", Tokenizer(), dev_size=4)
    prepared = pd.read_parquet(tmp_path / "data/train.parquet")
    ids = {row["PuzzleId"] for row in prepared.extra_info}
    assert "p0" not in ids and "p1" not in ids
    assert result["splits"]["development"]["rows"] == 4
    assert result["splits"]["fixed_prompts"]["rows"] == 64
    assert result["dropped"]["overlap"] >= 2


def test_context_mismatch_rejected():
    row = puzzle(42)
    row["FEN"] = chess.STARTING_FEN
    with pytest.raises(ValueError, match="Context/FEN mismatch"):
        convert_training_row(row)


def test_sft_benchmark_overlap_is_preserved_and_reported(tmp_path):
    rows = [puzzle(i) for i in range(70)] + [puzzle(100+i, "others") for i in range(12)]
    train, sft, benchmark = tmp_path/"train.csv", tmp_path/"sft.csv", tmp_path/"test.parquet"
    pd.DataFrame(rows).to_csv(train, index=False)
    pd.DataFrame([puzzle(0, "existing_sft")]).to_csv(sft, index=False)
    test_rows = [convert_training_row(puzzle(i), "test_B1")[0] for i in [0, 1]]
    pd.DataFrame(test_rows).to_parquet(benchmark, index=False)

    class Tokenizer:
        def encode(self, text, **kwargs):
            return text.split()

    result = prepare_data(train, sft, [benchmark], tmp_path/"data", Tokenizer(), dev_size=4)
    assert result["splits"]["test"]["rows"] == 2
    assert result["splits"]["test_clean"]["rows"] == 1
    assert result["sft_test_overlap"]["puzzles"] == 1
    with pytest.raises(ValueError, match="SFT and benchmark"):
        prepare_data(train, sft, [benchmark], tmp_path/"strict", Tokenizer(), dev_size=4,
                     sft_overlap_policy="error")


def test_black_castling_reward():
    from verl.reward_function_multiturn import compute_score_batch

    result = compute_score_batch(["test"], ["<T> </T> O-O<call_env>"], ['["e8g8"]'],
                                 [dict(FEN="r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1")])
    assert result[0]["score"] == 1.0
