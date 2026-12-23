// Connect Four engine: bitboards, a perfect (weak) solver and a fast rollout policy.
// Board layout and solver follow Pascal Pons' Connect Four solver tutorial
// (http://blog.gamesolver.org): each column uses H+1 bits, bit (c*(H+1)+r) = cell (row r, column c).
//   cur  = stones of the player to move, mask = all stones, moves = number of stones played.
// Build: gcc -O3 -march=native -shared -fPIC -o libc4.so c4lib.c
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define W 7
#define H 6
#define MIN_SCORE (-(W * H) / 2 + 3)

typedef uint64_t u64;

static inline u64 bottom_mask_col(int c) { return 1ULL << (c * (H + 1)); }
static inline u64 column_mask(int c) { return ((1ULL << H) - 1) << (c * (H + 1)); }
static inline u64 bottom_full(void) { u64 b = 0; for (int c = 0; c < W; c++) b |= bottom_mask_col(c); return b; }
static u64 BOTTOM, BOARD;

static inline u64 winning_cells(u64 pos, u64 mask) {
    // cells that would complete four-in-a-row for the owner of `pos`
    u64 r = (pos << 1) & (pos << 2) & (pos << 3);  // vertical
    u64 p;
    // horizontal
    p = (pos << (H + 1)) & (pos << 2 * (H + 1));
    r |= p & (pos << 3 * (H + 1));
    r |= p & (pos >> (H + 1));
    p = (pos >> (H + 1)) & (pos >> 2 * (H + 1));
    r |= p & (pos << (H + 1));
    r |= p & (pos >> 3 * (H + 1));
    // diagonal 1
    p = (pos << H) & (pos << 2 * H);
    r |= p & (pos << 3 * H);
    r |= p & (pos >> H);
    p = (pos >> H) & (pos >> 2 * H);
    r |= p & (pos << H);
    r |= p & (pos >> 3 * H);
    // diagonal 2
    p = (pos << (H + 2)) & (pos << 2 * (H + 2));
    r |= p & (pos << 3 * (H + 2));
    r |= p & (pos >> (H + 2));
    p = (pos >> (H + 2)) & (pos >> 2 * (H + 2));
    r |= p & (pos << (H + 2));
    r |= p & (pos >> 3 * (H + 2));
    return r & (BOARD ^ mask);
}

static inline u64 possible(u64 mask) { return (mask + BOTTOM) & BOARD; }
static inline u64 can_win_next(u64 cur, u64 mask) { return winning_cells(cur, mask) & possible(mask); }

static inline u64 non_losing_moves(u64 cur, u64 mask) {
    u64 pm = possible(mask);
    u64 opp_win = winning_cells(cur ^ mask, mask);
    u64 forced = pm & opp_win;
    if (forced) {
        if (forced & (forced - 1)) return 0;  // two threats: lost
        pm = forced;
    }
    return pm & ~(opp_win >> 1);  // never play just below an opponent's winning cell
}

static inline int popcount(u64 m) { return __builtin_popcountll(m); }

// ---------------- transposition table ----------------
#define TT_SIZE 8388617u  // prime
static u64 *tt_key = NULL;
static int8_t *tt_val = NULL;
static void tt_init(void) {
    if (!tt_key) {
        tt_key = (u64 *)calloc(TT_SIZE, sizeof(u64));
        tt_val = (int8_t *)calloc(TT_SIZE, sizeof(int8_t));
    }
}
static inline void tt_put(u64 key, int v) { unsigned i = (unsigned)(key % TT_SIZE); tt_key[i] = key; tt_val[i] = (int8_t)v; }
static inline int tt_get(u64 key) { unsigned i = (unsigned)(key % TT_SIZE); return tt_key[i] == key ? tt_val[i] : 0; }

static const int ORDER[W] = {3, 2, 4, 1, 5, 0, 6};
static long long node_count = 0;

static int negamax(u64 cur, u64 mask, int moves, int alpha, int beta) {
    node_count++;
    u64 next = non_losing_moves(cur, mask);
    if (next == 0) return -(W * H - moves) / 2;
    if (moves >= W * H - 2) return 0;
    int mn = -(W * H - 2 - moves) / 2;
    if (alpha < mn) { alpha = mn; if (alpha >= beta) return alpha; }
    int mx = (W * H - 1 - moves) / 2;
    u64 key = cur + mask;
    int v = tt_get(key);
    if (v) mx = v + MIN_SCORE - 1;
    if (beta > mx) { beta = mx; if (alpha >= beta) return beta; }
    // move ordering: more new threats first, centre first on ties (insertion sort)
    u64 mv[W]; int sc[W]; int n = 0;
    for (int i = W - 1; i >= 0; i--) {
        u64 m = next & column_mask(ORDER[i]);
        if (!m) continue;
        int s = popcount(winning_cells(cur | m, mask));
        int j = n++;
        while (j > 0 && sc[j - 1] > s) { mv[j] = mv[j - 1]; sc[j] = sc[j - 1]; j--; }
        mv[j] = m; sc[j] = s;
    }
    for (int k = n - 1; k >= 0; k--) {
        u64 m = mv[k];
        u64 c2 = cur ^ mask, m2 = mask | m;  // opponent to move after our move
        int score = -negamax(c2, m2, moves + 1, -beta, -alpha);
        if (score >= beta) return score;
        if (score > alpha) alpha = score;
    }
    tt_put(key, alpha - MIN_SCORE + 1);
    return alpha;
}

// Weak solve: +1 win, 0 draw, -1 loss for the player to move (perfect play by both sides).
int c4_solve_weak(u64 cur, u64 mask, int moves) {
    BOTTOM = bottom_full(); BOARD = BOTTOM * ((1ULL << H) - 1);
    tt_init();
    if (moves >= W * H) return 0;
    if (can_win_next(cur, mask)) return 1;
    int mn = -1, mx = 1;
    while (mn < mx) {
        int med = mn + (mx - mn) / 2;
        if (med <= 0 && mn / 2 < med) med = mn / 2;
        else if (med >= 0 && mx / 2 > med) med = mx / 2;
        int r = negamax(cur, mask, moves, med, med + 1);
        if (r <= med) mx = r; else mn = r;
    }
    return mn > 0 ? 1 : (mn < 0 ? -1 : 0);
}

// Value of every column for the player to move: +1/0/-1, or -9 if the column is full.
void c4_move_values(u64 cur, u64 mask, int moves, int *out) {
    BOTTOM = bottom_full(); BOARD = BOTTOM * ((1ULL << H) - 1);
    u64 pm = possible(mask), wins = can_win_next(cur, mask);
    for (int c = 0; c < W; c++) {
        u64 m = pm & column_mask(c);
        if (!m) { out[c] = -9; continue; }
        if (wins & column_mask(c)) { out[c] = 1; continue; }
        u64 c2 = cur ^ mask, m2 = mask | m;
        out[c] = -c4_solve_weak(c2, m2, moves + 1);
    }
}

long long c4_nodes(void) { return node_count; }

// Bitmask (bit c) of columns that win immediately for the player to move.
int c4_winning_cols(u64 cur, u64 mask) {
    BOTTOM = bottom_full(); BOARD = BOTTOM * ((1ULL << H) - 1);
    u64 w = can_win_next(cur, mask); int r = 0;
    for (int c = 0; c < W; c++) if (w & column_mask(c)) r |= 1 << c;
    return r;
}

// ---------------- fast rollout policy ----------------
// Plays to the end: win immediately if possible, otherwise pick uniformly (centre-weighted)
// among moves that do not hand the opponent an immediate win; block forced threats.
// Returns +1/0/-1 for the player to move at the start.
static inline u64 xorshift(u64 *s) { u64 x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; *s = x; return x; }
static const int CW[W] = {1, 2, 3, 4, 3, 2, 1};

int c4_rollout(u64 cur, u64 mask, int moves, u64 *seed, int heuristic) {
    BOTTOM = bottom_full(); BOARD = BOTTOM * ((1ULL << H) - 1);
    int sign = 1;
    for (;;) {
        if (moves >= W * H) return 0;
        if (can_win_next(cur, mask)) return sign;
        u64 cand = heuristic ? non_losing_moves(cur, mask) : possible(mask);
        if (cand == 0) return -sign;  // every move loses (or double threat)
        int tot = 0, wts[W];
        for (int c = 0; c < W; c++) { wts[c] = (cand & column_mask(c)) ? (heuristic ? CW[c] : 1) : 0; tot += wts[c]; }
        int r = (int)(xorshift(seed) % (u64)tot), c = 0;
        while (r >= wts[c]) { r -= wts[c]; c++; }
        u64 m = cand & column_mask(c);
        u64 nc = cur ^ mask; mask |= m; cur = nc; moves++;
        sign = -sign;
    }
}

// Many rollouts at once (mean result), to amortise the Python call.
double c4_rollout_mean(u64 cur, u64 mask, int moves, u64 *seed, int n, int heuristic) {
    double s = 0;
    for (int i = 0; i < n; i++) s += c4_rollout(cur, mask, moves, seed, heuristic);
    return s / n;
}

// Rollout policy's single move choice (for measuring its move accuracy).
int c4_rollout_move(u64 cur, u64 mask, u64 *seed) {
    BOTTOM = bottom_full(); BOARD = BOTTOM * ((1ULL << H) - 1);
    u64 w = can_win_next(cur, mask);
    for (int c = 0; c < W; c++) if (w & column_mask(c)) return c;
    u64 cand = non_losing_moves(cur, mask);
    if (!cand) cand = possible(mask);
    int tot = 0, wts[W];
    for (int c = 0; c < W; c++) { wts[c] = (cand & column_mask(c)) ? CW[c] : 0; tot += wts[c]; }
    int r = (int)(xorshift(seed) % (u64)tot), c = 0;
    while (r >= wts[c]) { r -= wts[c]; c++; }
    return c;
}
