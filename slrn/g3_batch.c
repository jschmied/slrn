/* One independent positive/negative probe per unresolved row per round.
   No simulator or private state crosses this interface. */
#include <stdint.h>
static int single(uint32_t x) { return x && !(x & (x - 1)); }
int next_batch(int m, int actions, uint32_t *restrict rows, int8_t *restrict next) {
    int count = 0;
    for (int a=0; a<actions; a++, rows+=m, next+=m) {
        uint32_t fixed = 0;
        int change;
        do {
            change = 0;
            for (int x=0; x<m; x++) {
                if (!single(rows[x])) rows[x] &= ~fixed;
                if (!rows[x]) return -1;
                if (single(rows[x]) && !(fixed & rows[x])) {
                    fixed |= rows[x];
                    change = 1;
                }
            }
        } while (change);
        for (int x=0; x<m; x++) {
            next[x] = single(rows[x]) ? -1 : (int8_t)__builtin_ctz(rows[x]);
            count += (next[x] >= 0);
        }
    }
    return count;
}
