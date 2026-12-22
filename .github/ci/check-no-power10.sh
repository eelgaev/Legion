#!/bin/bash
# Fail if a binary (and the shared objects it was built with) holds POWER10-only code:
# prefixed instructions (ISA 3.1: pld, pstd, plxv, pstxv, paddi, pla, plwz...) or MMA (xv*ger*, pmxv*,
# xxmfacc/xxmtacc/xxsetaccz). The AC922 is POWER9 (ISA 3.0): any of these is SIGILL there.
set -euo pipefail
# binutils >= 2.44 prints MMA with the dense-math names (dmsetaccz, dmxvf32gerpp, dmxxmfacc), so both
# spellings are matched. Not a bare dm*: dmul/dmulq are POWER6 decimal floating point.
bad='(^|\s)(p(l|st)(d|q|w[az]?|h[az]?|b[z]?|xv|xvp|xsd|xssp|fd|fs)|paddi|pla|pli|pnop|(pm)?(dm)?xv[a-z0-9]*ger[a-z0-9]*|(dm)?xx(mfacc|mtacc|setaccz)|dmsetaccz)\s'
rc=0
for f in "$@"; do
    n=$(objdump -d --no-show-raw-insn "$f" | grep -E -c "$bad" || true)
    echo "$f: $n POWER10-only instructions"
    [ "$n" -eq 0 ] || { objdump -d --no-show-raw-insn "$f" | grep -E "$bad" | head -20; rc=1; }
done
exit $rc
