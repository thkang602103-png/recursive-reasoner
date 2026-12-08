"""
스도쿠 퍼즐 생성/검증/증강 모듈.

핵심 원칙:
- 모든 학습 데이터는 프로그램으로 합성한다 (무료, 무제한).
- 정답이 유일한 퍼즐만 사용한다. 정답이 여러 개면 학습 라벨이 노이즈가 되기 때문.
- 증강(augmentation): 숫자 치환, 행/열 셔플, 전치를 이용해
  퍼즐 하나를 수만 가지 변형으로 늘린다. 스도쿠 규칙은 보존된다.
"""

import numpy as np

# ---------------------------------------------------------------------------
# 기본 유틸
# ---------------------------------------------------------------------------

# 셀 인덱스 (r, c) -> 81개의 1차원 인덱스로 펼친 뒤의 위치 관계를 미리 계산
_ROWS = np.arange(81) // 9          # 각 셀의 행 번호
_COLS = np.arange(81) % 9           # 각 셀의 열 번호
_BOX = (_ROWS // 3) * 3 + (_COLS // 3)  # 각 셀의 3x3 박스 번호


def _candidates(grid, pos):
    """빈 칸 pos에 들어갈 수 있는 숫자 집합 (1~9)."""
    r, c = pos // 9, pos % 9
    used = set()
    # 같은 행
    used.update(grid[r * 9:(r + 1) * 9])
    # 같은 열
    used.update(grid[c::9])
    # 같은 3x3 박스
    br, bc = (r // 3) * 3, (c // 3) * 3
    for dr in range(3):
        for dc in range(3):
            used.add(grid[(br + dr) * 9 + (bc + dc)])
    return [n for n in range(1, 10) if n not in used]


def count_solutions(grid, limit=2):
    """
    백트래킹으로 정답 개수를 센다. limit개를 찾으면 즉시 중단.
    퍼즐 생성 시 '정답이 유일한가'를 확인하는 용도.
    """
    grid = list(grid)

    def search():
        # 가장 후보가 적은 빈 칸을 먼저 채운다 (MRV 휴리스틱, 탐색 속도 핵심)
        best_pos, best_cand = -1, None
        for pos in range(81):
            if grid[pos] == 0:
                cand = _candidates(grid, pos)
                if not cand:
                    return  # 막힌 가지
                if best_cand is None or len(cand) < len(best_cand):
                    best_pos, best_cand = pos, cand
                    if len(cand) == 1:
                        break
        if best_pos == -1:
            nonlocal count
            count += 1
            return
        for n in best_cand:
            grid[best_pos] = n
            search()
            grid[best_pos] = 0
            if count >= limit:
                return

    count = 0
    search()
    return count


def generate_solution(rng):
    """무작위 완성 보드를 하나 만든다 (백트래킹 + 숫자 순서 셔플)."""
    grid = [0] * 81

    def fill(pos):
        if pos == 81:
            return True
        nums = list(range(1, 10))
        rng.shuffle(nums)
        for n in nums:
            if n in _candidates(grid, pos):
                grid[pos] = n
                if fill(pos + 1):
                    return True
                grid[pos] = 0
        return False

    fill(0)
    return np.array(grid, dtype=np.int8)


def dig_puzzle(solution, target_blanks, rng, max_tries=200):
    """
    완성 보드에서 숫자를 하나씩 지워 퍼즐을 만든다.
    지울 때마다 정답 유일성을 검사하고, 유일성이 깨지면 되돌린다.
    """
    puzzle = solution.copy()
    order = list(range(81))
    rng.shuffle(order)
    blanks = 0
    tries = 0
    for pos in order:
        if blanks >= target_blanks or tries >= max_tries:
            break
        tries += 1
        backup = puzzle[pos]
        puzzle[pos] = 0
        if count_solutions(puzzle, limit=2) == 1:
            blanks += 1
        else:
            puzzle[pos] = backup
    return puzzle, blanks


def generate_puzzle(target_blanks, seed):
    """퍼즐 하나 생성. (puzzle, solution, 실제 빈칸 수) 반환."""
    rng = np.random.default_rng(seed)
    solution = generate_solution(rng)
    puzzle, blanks = dig_puzzle(solution, target_blanks, rng)
    return puzzle, solution, blanks


# ---------------------------------------------------------------------------
# 증강: 스도쿠 규칙을 보존하는 변형들
# ---------------------------------------------------------------------------

def random_digit_permutation(rng):
    """1~9 숫자 라벨을 뒤섞는 치환표. 0(빈칸)은 0으로 유지."""
    perm = np.arange(10, dtype=np.int8)
    perm[1:] = rng.permutation(9) + 1
    return perm


def random_geometric_permutation(rng):
    """
    행/열을 규칙 보존 방식으로 섞는 81칸 인덱스 치환을 만든다.
    - 3개의 행 밴드(0-2,3-5,6-8)를 서로 교환 가능
    - 각 밴드 안의 3개 행도 서로 교환 가능 (열/스택도 동일)
    - 전치(transpose) 가능
    puzzle[new_i] = 원본의 perm[new_i]번째 칸, 형태로 사용한다.
    """
    perm = np.arange(81)

    def shuffle_lines(indices):
        # indices: (3밴드 x 3줄) 모양의 줄 번호 배열을 규칙대로 섞음
        band_order = rng.permutation(3)
        out = []
        for b in band_order:
            inner = rng.permutation(3)
            for i in inner:
                out.append(indices[b][i])
        return out

    bands = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    rows = shuffle_lines(bands)
    cols = shuffle_lines(bands)

    new_perm = np.zeros(81, dtype=np.int64)
    for new_r, old_r in enumerate(rows):
        for new_c, old_c in enumerate(cols):
            new_perm[new_r * 9 + new_c] = old_r * 9 + old_c

    if rng.random() < 0.5:
        # 전치: (r,c) -> (c,r)
        transposed = np.zeros(81, dtype=np.int64)
        for i in range(81):
            r, c = i // 9, i % 9
            transposed[c * 9 + r] = new_perm[i]
        new_perm = transposed

    return new_perm


def augment_batch(puzzles, solutions, rng):
    """
    배치 단위 증강. 같은 배치에 같은 변형을 적용한다.
    (샘플마다 다른 변형이 이상적이지만, 수만 스텝 반복되므로 다양성은 충분)
    puzzles/solutions: (B, 81) int8 배열. 변형된 복사본 반환.
    """
    digit_perm = random_digit_permutation(rng)
    geo_perm = random_geometric_permutation(rng)

    aug_p = digit_perm[puzzles][:, geo_perm]
    aug_s = digit_perm[solutions][:, geo_perm]
    return aug_p, aug_s
