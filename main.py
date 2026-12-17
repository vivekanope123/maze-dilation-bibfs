"""Fastest maze shortest-path solver (Python 3.13, stdlib only).

Two lanes, picked per maze by open-cell density:

* Dense mazes: bidirectional BFS over one big-integer bitboard. The whole
  grid is a single int (one bit per character, the newline of each row is a
  zero pad bit that stops horizontal wrap), so a whole frontier expands in
  four shifts. Frontiers dilate 32 levels at a time without a visited mask:
  the cells within k steps of a frontier are exactly the k-th dilation, so
  the first dilation that touches the other side's visited set gives the
  exact meeting distance, and the new frontier is the last dilation minus
  the second-to-last minus everything already visited (the exact level).
  The smaller frontier (by bit_count) always expands next.

* Sparse mazes: bidirectional BFS cell by cell over a wall-padded byte
  grid, expanding the smaller frontier level by level. Corridor mazes have
  tiny frontiers, so per-cell work beats shifting a huge mostly-wall int.

Both lanes return the number of moves from S to E, or -1 if unreachable.
"""

import os

# Translate table for the bitboard lane: walls and row breaks become the
# bit '0', every open cell (., S, E) becomes '1', so int(block, 2) is the
# open-cell mask with the first character as the most significant bit.
_BITS = bytes(48 if byte in (35, 10) else 49 for byte in range(256))

_DILATE = 32  # frontier levels per bitboard dilation batch


def solve_dense(block, width):
    """Bidirectional bitboard BFS. `width` is the column count."""
    stride = width + 1  # characters per row including the newline pad
    open_mask = int(block.translate(_BITS), 2)
    total = len(block)
    front_a = 1 << (total - 1 - block.find(b"S"))
    front_b = 1 << (total - 1 - block.find(b"E"))
    seen_a = front_a
    seen_b = front_b
    dist_a = 0
    dist_b = 0
    while front_a and front_b:
        if front_a.bit_count() > front_b.bit_count():
            front_a, front_b = front_b, front_a
            seen_a, seen_b = seen_b, seen_a
            dist_a, dist_b = dist_b, dist_a
        frontier = front_a
        dilations = []
        for _ in range(_DILATE):
            frontier = (
                (frontier << 1)
                | (frontier >> 1)
                | (frontier << stride)
                | (frontier >> stride)
            ) & open_mask
            if not frontier:
                return -1
            dilations.append(frontier)
        # A meeting within the batch shows in one of the last two
        # dilations (parity: dilation k+2 always contains dilation k).
        if (dilations[-1] | dilations[-2]) & seen_b:
            for step, dilated in enumerate(dilations, 1):
                if dilated & seen_b:
                    return dist_a + step + dist_b
        front_a = dilations[-1] & ~dilations[-2] & ~seen_a
        seen_a |= dilations[-1]
        dist_a += _DILATE
        if not front_a:
            return -1
    return -1


def solve_sparse(block, width):
    """Bidirectional per-cell BFS over a wall-padded byte grid."""
    rows = block.split(b"\n")
    stride = width + 2
    wall_row = b"#" * stride
    grid = bytearray(wall_row)
    for row in rows:
        grid += b"#" + row + b"#"
    grid += wall_row
    start = grid.find(b"S")
    goal = grid.find(b"E")
    seen_a = bytearray(len(grid))
    seen_b = bytearray(len(grid))
    seen_a[start] = 1
    seen_b[goal] = 1
    front_a = [start]
    front_b = [goal]
    dist_a = 0
    dist_b = 0
    while front_a and front_b:
        if len(front_a) > len(front_b):
            front_a, front_b = front_b, front_a
            seen_a, seen_b = seen_b, seen_a
            dist_a, dist_b = dist_b, dist_a
        dist_a += 1
        next_front = []
        append = next_front.append
        for cell in front_a:
            nxt = cell - 1
            if grid[nxt] != 35 and not seen_a[nxt]:
                if seen_b[nxt]:
                    return dist_a + dist_b
                seen_a[nxt] = 1
                append(nxt)
            nxt = cell + 1
            if grid[nxt] != 35 and not seen_a[nxt]:
                if seen_b[nxt]:
                    return dist_a + dist_b
                seen_a[nxt] = 1
                append(nxt)
            nxt = cell - stride
            if grid[nxt] != 35 and not seen_a[nxt]:
                if seen_b[nxt]:
                    return dist_a + dist_b
                seen_a[nxt] = 1
                append(nxt)
            nxt = cell + stride
            if grid[nxt] != 35 and not seen_a[nxt]:
                if seen_b[nxt]:
                    return dist_a + dist_b
                seen_a[nxt] = 1
                append(nxt)
        front_a = next_front
    return -1


def solve(block):
    width = block.find(b"\n")
    if width < 0:
        width = len(block)
    cells = len(block) - block.count(b"\n")
    open_cells = cells - block.count(b"#")
    # Dense grids favour whole-frontier bit shifts; sparse corridor grids
    # favour touching only the cells the search actually reaches.
    if open_cells * 20 >= cells * 13:
        return solve_dense(block, width)
    return solve_sparse(block, width)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = next(entry for entry in os.listdir(in_dir) if entry.endswith(".in"))
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    answers = [str(solve(block)) for block in data.rstrip(b"\n").split(b"\n\n")]
    os.makedirs(out_dir, exist_ok=True)
    out_name = name.rsplit(".", 1)[0] + ".out"
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
