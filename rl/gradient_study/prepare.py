import argparse
import fnmatch
import hashlib
import io
import json
import os
from pathlib import Path

import chess
import chess.pgn
import pandas as pd

from .diagnostics import atomic_json


MODEL_REPO = "pavelslab-nyu/Chess-SFT-Models"
MODEL_NAME = "model_20m_5.3B"
TRAIN_REPO = "pavelslab-nyu/chess_puzzle_training_datasets"
TEST_REPO = "pavelslab-nyu/chess_puzzle_benchmark"


def position_key(board):
    return " ".join(board.fen(en_passant="legal").split()[:4])


def parse_context(text):
    game = chess.pgn.read_game(io.StringIO(str(text).replace("<T>", "").strip()))
    if game is None or game.errors:
        raise ValueError("Cannot parse puzzle game context")
    return game


def lan(board, move):
    if move not in board.legal_moves:
        raise ValueError(f"Illegal solution move {move.uci()} at {board.fen()}")
    if board.is_castling(move):
        result = "O-O" if chess.square_file(move.to_square) == 6 else "O-O-O"
    else:
        result = (board.piece_at(move.from_square).symbol().upper() + chess.square_name(move.from_square)
                  + ("x" if board.is_capture(move) else "") + chess.square_name(move.to_square))
        if move.promotion:
            result += "=" + chess.piece_symbol(move.promotion).upper()
    board.push(move)
    return result + ("#" if board.is_checkmate() else "+" if board.is_check() else "")


def solution_metadata(board, moves):
    targets, replies = [], []
    positions = {position_key(board)}
    for i, uci in enumerate(moves):
        move = chess.Move.from_uci(uci)
        text = lan(board, move)
        if i % 2 == 0:
            targets.append(uci)
        else:
            replies.append(text)
        positions.add(position_key(board))
    if not targets or len(moves) % 2 != 1:
        raise ValueError("Puzzle must end with a solver move")
    return targets, replies, positions


def convert_training_row(row, source="train"):
    game = parse_context(row["ctx"])
    node = game.end()
    board = node.board()
    if position_key(board) != position_key(chess.Board(row["FEN"])):
        raise ValueError(f"Context/FEN mismatch for puzzle {row['PuzzleId']}")
    original = position_key(board)
    moves = str(row["Moves"]).split()
    if len(moves) < 2:
        raise ValueError("Missing puzzle setup move or solution")
    setup = chess.Move.from_uci(moves[0])
    if setup not in board.legal_moves:
        raise ValueError("Illegal puzzle setup move")
    node.add_main_variation(setup)
    board.push(setup)
    prompt_board = board.copy()
    targets, replies, positions = solution_metadata(board, moves[1:])
    positions.add(original)
    text = game.accept(chess.pgn.StringExporter(headers=False, variations=False, comments=False, columns=None))
    text = text.removesuffix(game.headers.get("Result", "*")).rstrip() + " <T>"
    info = dict(PuzzleId=str(row["PuzzleId"]), FEN=prompt_board.fen(),
                Moves=" ".join(moves), env_replies=json.dumps(replies),
                GameUrl=str(row.get("GameUrl", "")), index=0)
    return dict(data_source=source, prompt=text, ability="chess",
                reward_model=dict(style="rule", ground_truth=json.dumps(targets)),
                extra_info=info, difficulty=int(row.get("Rating", 0))), positions


def normalize_benchmark_row(row):
    game = parse_context(row["prompt"])
    board = game.end().board()
    info = dict(row["extra_info"])
    targets = row["reward_model"]["ground_truth"]
    if isinstance(targets, str):
        import ast

        targets = ast.literal_eval(targets)
    moves = str(info["Moves"]).split()
    if list(targets) == moves[1::2]:
        moves = moves[1:]
    elif list(targets) != moves[::2]:
        raise ValueError("Benchmark targets do not match solution line")
    _, replies, positions = solution_metadata(board.copy(), moves)
    info.update(FEN=board.fen(), env_replies=json.dumps(replies), index=0)
    info.setdefault("PuzzleId", hashlib.sha256(position_key(board).encode()).hexdigest()[:20])
    text = game.accept(chess.pgn.StringExporter(headers=False, variations=False, comments=False, columns=None))
    return dict(data_source=str(row["data_source"]),
                prompt=text.removesuffix(game.headers.get("Result", "*")).rstrip() + " <T>",
                ability="chess", reward_model=dict(style="rule", ground_truth=json.dumps(list(targets))),
                extra_info=info, difficulty=int(row.get("difficulty", 0))), positions


def raw_positions(row):
    board = chess.Board(row["FEN"])
    positions = {position_key(board)}
    for uci in str(row["Moves"]).split():
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            raise ValueError(f"Illegal SFT solution for {row['PuzzleId']}")
        board.push(move)
        positions.add(position_key(board))
    return positions


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_data(train_csv, sft_csv, benchmark_files, output, tokenizer, dev_size=512, seed=1701,
                 sft_overlap_policy="report"):
    import numpy as np

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    blocked, sft_ids = set(), set()
    for row in pd.read_csv(sft_csv).to_dict("records"):
        # Conservatively exclude the whole released SFT candidate CSV. Its source
        # tags do not constitute an exhaustive manifest for this checkpoint.
        sft_ids.add(str(row["PuzzleId"]))
        blocked.update(raw_positions(row))
    test_rows, test_positions, test_ids, overlaps = [], set(), set(), []
    if not benchmark_files:
        raise ValueError("No benchmark Parquet files found")
    for path in benchmark_files:
        for row in pd.read_parquet(path).to_dict("records"):
            converted, keys = normalize_benchmark_row(row)
            pid = converted["extra_info"]["PuzzleId"]
            if pid in test_ids:
                raise ValueError(f"Duplicate benchmark puzzle {pid}")
            shared = keys & blocked
            contaminated = bool(shared or pid in sft_ids)
            converted["extra_info"]["sft_overlap"] = contaminated
            if contaminated:
                overlaps.append(dict(puzzle_id=pid, data_source=converted["data_source"],
                                     same_id=pid in sft_ids, shared_solution_positions=len(shared)))
            test_rows.append(converted)
            test_ids.add(pid)
            test_positions.update(keys)
    if overlaps and sft_overlap_policy == "error":
        raise ValueError("Released SFT and benchmark positions overlap")
    if sft_overlap_policy not in {"report", "error"}:
        raise ValueError("Unknown SFT/benchmark overlap policy")
    test_lengths = [len(tokenizer.encode(r["prompt"], add_special_tokens=False)) for r in test_rows]
    if max(test_lengths) >= 3072:
        raise ValueError("A full benchmark prompt exceeds the released model context")
    atomic_json(output / "sft_test_overlap.json", dict(
        test_puzzles=len(test_rows), affected_puzzles=len(overlaps), affected=overlaps,
        policy=sft_overlap_policy, full_benchmark_preserved=True))
    blocked.update(test_positions)
    candidates = pd.read_csv(train_csv).to_dict("records")
    train_rows, train_ids = [], set()
    dropped = dict(overlap=0, overlong=0)

    def eligible(row, source, excluded):
        converted, keys = convert_training_row(row, source)
        if keys & excluded or str(row["PuzzleId"]) in sft_ids | test_ids:
            dropped["overlap"] += 1
            return None
        if len(tokenizer.encode(converted["prompt"], add_special_tokens=False)) > 512:
            dropped["overlong"] += 1
            return None
        return converted, keys

    for index, row in enumerate(candidates):
        if index and index % 5000 == 0:
            print(f"Audited {index}/{len(candidates)} RL candidates", flush=True)
        if row.get("_source") != "existing_rl":
            continue
        item = eligible(row, "train", blocked)
        if item is None:
            continue
        pid = str(row["PuzzleId"])
        if pid in train_ids:
            raise ValueError(f"Duplicate training puzzle {pid}")
        train_rows.append(item[0])
        train_ids.add(pid)
    # The unused "others" rows mostly lack game context. Hold out development
    # puzzles from the verified, usable RL pool before training instead.
    raw_by_id = {str(row["PuzzleId"]): row for row in candidates if row.get("_source") == "existing_rl"}
    dev_rows, dev_positions, dev_ids = [], set(), set()
    for index in np.random.default_rng(seed).permutation(len(train_rows)):
        row = train_rows[index]
        pid = row["extra_info"]["PuzzleId"]
        keys = raw_positions(raw_by_id[pid])
        if keys & dev_positions:
            continue
        dev_rows.append(dict(row, data_source="development"))
        dev_positions.update(keys)
        dev_ids.add(pid)
        if len(dev_rows) == dev_size:
            break
    remaining = []
    dropped["development_position_overlap"] = 0
    for row in train_rows:
        pid = row["extra_info"]["PuzzleId"]
        if pid in dev_ids:
            continue
        if raw_positions(raw_by_id[pid]) & dev_positions:
            dropped["development_position_overlap"] += 1
            continue
        remaining.append(row)
    train_rows = remaining
    if len(dev_rows) != dev_size or len(train_rows) < 64:
        raise ValueError("Insufficient uncontaminated train/development puzzles")
    paths = {}
    fixed_indices = np.random.default_rng(seed + 1).choice(len(train_rows), size=64, replace=False)
    fixed_rows = [train_rows[int(i)] for i in fixed_indices]
    for name, rows in [("train", train_rows), ("development", dev_rows), ("test", test_rows),
                       ("test_clean", [r for r in test_rows if not r["extra_info"]["sft_overlap"]]),
                       ("fixed_prompts", fixed_rows)]:
        path = output / f"{name}.parquet"
        pd.DataFrame(rows).to_parquet(path, index=False)
        paths[name] = dict(path=str(path.resolve()), rows=len(rows), sha256=file_sha(path))
    report = dict(version=1, splits=paths, dropped=dropped, dev_seed=seed,
                  test_prompt_length=max(512, max(test_lengths)),
                  test_prompts_over_512=sum(length > 512 for length in test_lengths),
                  fixed_prompt_seed=seed + 1,
                  sft_test_overlap=dict(puzzles=len(overlaps), policy=sft_overlap_policy,
                                        report=str((output / "sft_test_overlap.json").resolve())),
                  separation="Puzzle IDs and canonical positions along puzzle solutions; whole released SFT CSV excluded",
                  development_source="Held out from usable existing_rl pool before training",
                  sft_exclusion_puzzles=len(sft_ids),
                  pretraining_separation="Relies on released checkpoint provenance; original pretraining corpus not replayed",
                  input_sha256={str(p): file_sha(p) for p in [train_csv, sft_csv, *benchmark_files]})
    atomic_json(output / "manifest.json", report)
    return report


def download(root, revisions):
    from huggingface_hub import HfApi, hf_hub_url

    from .downloads import download_file

    api = HfApi()
    specs = [(MODEL_REPO, "model", [f"{MODEL_NAME}/*"], root / "models"),
             (TRAIN_REPO, "dataset", ["rl/rl_dataset_easy_skewed.csv", "sft/sft_dataset.csv"], root / "raw/train"),
             (TEST_REPO, "dataset", ["think/*.parquet"], root / "raw/test")]
    pinned = {}
    for repo, kind, patterns, target in specs:
        revision = revisions.get(repo, "main")
        info = api.repo_info(repo, repo_type=kind, revision=revision, files_metadata=True)
        files = [f for f in info.siblings if any(fnmatch.fnmatch(f.rfilename, p) for p in patterns)]
        if not files:
            raise ValueError(f"No requested files found in {repo}")
        for entry in files:
            checksum = entry.lfs.sha256 if entry.lfs else None
            print(f"Fetching {repo}/{entry.rfilename}", flush=True)
            download_file(hf_hub_url(repo, entry.rfilename, repo_type=kind, revision=info.sha),
                          target / entry.rfilename, checksum, entry.size)
        pinned[repo] = info.sha
    atomic_json(root / "revisions.json", pinned)
    return pinned


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--revision-file", type=Path)
    parser.add_argument("--dev-size", type=int, default=512)
    parser.add_argument("--sft-overlap-policy", choices=["report", "error"], default="report")
    args = parser.parse_args()
    root = args.root.resolve()
    os.environ.setdefault("HF_HOME", str(root / "cache/huggingface"))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    if args.download:
        revisions = json.loads(args.revision_file.read_text()) if args.revision_file else {}
        download(root, revisions)
    from transformers import AutoTokenizer

    model = root / "models" / MODEL_NAME
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    report = prepare_data(root / "raw/train/rl/rl_dataset_easy_skewed.csv",
                          root / "raw/train/sft/sft_dataset.csv", sorted((root / "raw/test/think").glob("*.parquet")),
                          root / "data", tokenizer, dev_size=args.dev_size,
                          sft_overlap_policy=args.sft_overlap_policy)
    report["checkpoint_sha256"] = {str(p): file_sha(p) for p in model.glob("*") if p.is_file()}
    atomic_json(root / "data/manifest.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
